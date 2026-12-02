// Oracle harness: runs a prompt through llama.cpp with logits for every
// position and dumps the named F32 intermediates matching a regex.
//
//   llama_dump MODEL.gguf PROMPT OUT_DIR [REGEX] [KEY=true|false ...]
//
// OUT_DIR/<name>.bin holds the raw tensor as F32 (F16 widened) ([tokens][...]
// row-major as ggml lays it out), OUT_DIR/logits.bin [tokens][n_vocab] and
// OUT_DIR/tokens.txt the prompt ids. A PROMPT of the form @FILE reads the
// token ids from FILE. KEY=bool overrides a GGUF bool (e.g.
// glm5-next.attention.indexer.kpool_select_tail=true). Build against a
// llama.cpp checkout:
//
//   c++ -O2 -std=c++17 tools/oracle/llama_dump.cpp -I$L/include \
//     -I$L/ggml/include -L$L/build-cpu/bin -lllama -lggml -lggml-base \
//     -Wl,-rpath,$L/build-cpu/bin -o llama_dump

#include <algorithm>
#include <cstdio>
#include <cstring>
#include <regex>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"

namespace {

struct DumpState {
  std::regex pattern;
  std::string dir;
};

bool OnTensor(struct ggml_tensor* t, bool ask, void* user) {
  auto* st = static_cast<DumpState*>(user);
  const std::string name = ggml_get_name(t);
  const bool want = (t->type == GGML_TYPE_F32 || t->type == GGML_TYPE_F16) &&
                    ggml_is_contiguous(t) &&
                    std::regex_match(name, st->pattern);
  if (ask)
    return want;
  if (!want)
    return true;
  std::vector<float> data(ggml_nelements(t));
  if (t->type == GGML_TYPE_F16) {
    std::vector<ggml_fp16_t> half(data.size());
    ggml_backend_tensor_get(t, half.data(), 0,
                            half.size() * sizeof(ggml_fp16_t));
    ggml_fp16_to_fp32_row(half.data(), data.data(),
                          static_cast<int64_t>(data.size()));
  } else {
    ggml_backend_tensor_get(t, data.data(), 0, data.size() * sizeof(float));
  }
  const std::string path = st->dir + "/" + name + ".bin";
  if (FILE* f = std::fopen(path.c_str(), "wb")) {
    std::fwrite(data.data(), sizeof(float), data.size(), f);
    std::fclose(f);
  }
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s MODEL PROMPT OUT_DIR [REGEX]\n", argv[0]);
    return 2;
  }
  DumpState st{std::regex(argc > 4 ? argv[4] : "$^"), argv[3]};
  llama_backend_init();
  auto mp = llama_model_default_params();
  std::vector<llama_model_kv_override> overrides;
  for (int i = 5; i < argc; ++i) {
    const std::string kv = argv[i];
    const auto eq = kv.find('=');
    if (eq == std::string::npos || eq >= 127) return 2;
    llama_model_kv_override o{};
    o.tag = LLAMA_KV_OVERRIDE_TYPE_BOOL;
    std::snprintf(o.key, sizeof(o.key), "%s", kv.substr(0, eq).c_str());
    o.val_bool = kv.substr(eq + 1) == "true";
    overrides.push_back(o);
  }
  if (!overrides.empty()) {
    overrides.push_back(llama_model_kv_override{});
    mp.kv_overrides = overrides.data();
  }
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (model == nullptr)
    return 1;
  const llama_vocab* vocab = llama_model_get_vocab(model);
  const std::string prompt = argv[2];
  std::vector<llama_token> tokens;
  if (prompt.size() > 1 && prompt[0] == '@') {
    FILE* f = std::fopen(prompt.c_str() + 1, "r");
    if (f == nullptr) return 1;
    int id = 0;
    while (std::fscanf(f, "%d", &id) == 1) tokens.push_back(id);
    std::fclose(f);
  } else {
    tokens.resize(prompt.size() + 16);
    const int count = llama_tokenize(
        vocab, prompt.c_str(), static_cast<int32_t>(prompt.size()),
        tokens.data(), static_cast<int32_t>(tokens.size()), false, false);
    if (count <= 0) return 1;
    tokens.resize(count);
  }
  const int n = static_cast<int>(tokens.size());
  if (n == 0) return 1;

  auto cp = llama_context_default_params();
  const auto window = static_cast<uint32_t>(std::max(4096, n + 16));
  cp.n_ctx = window;
  cp.n_batch = window;
  cp.n_ubatch = window;
  cp.cb_eval = OnTensor;
  cp.cb_eval_user_data = &st;
  llama_context* ctx = llama_init_from_model(model, cp);
  if (ctx == nullptr)
    return 1;
  llama_batch batch = llama_batch_init(n, 0, 1);
  for (int i = 0; i < n; ++i) {
    batch.token[i] = tokens[i];
    batch.pos[i] = i;
    batch.n_seq_id[i] = 1;
    batch.seq_id[i][0] = 0;
    batch.logits[i] = 1;
  }
  batch.n_tokens = n;
  if (llama_decode(ctx, batch) != 0)
    return 1;

  const int n_vocab = llama_vocab_n_tokens(vocab);
  FILE* f = std::fopen((st.dir + "/logits.bin").c_str(), "wb");
  for (int i = 0; i < n; ++i) {
    std::fwrite(llama_get_logits_ith(ctx, i), sizeof(float), n_vocab, f);
  }
  std::fclose(f);
  f = std::fopen((st.dir + "/tokens.txt").c_str(), "w");
  for (int i = 0; i < n; ++i)
    std::fprintf(f, "%d\n", tokens[i]);
  std::fclose(f);
  std::printf("dumped %d tokens to %s\n", n, st.dir.c_str());
  llama_batch_free(batch);
  llama_free(ctx);
  llama_model_free(model);
  return 0;
}
