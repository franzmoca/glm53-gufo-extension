// Oracle harness for image prompts: encodes each image of a prompt with
// llama.cpp's mtmd and, unless --embd-only, runs the whole prompt with
// logits for every position.
//
//   mtmd_dump MODEL.gguf MMPROJ.gguf PROMPT.txt OUT_DIR IMAGE... [--embd-only]
//             [--tensors REGEX] [--generate N]
//
// PROMPT.txt is the raw prompt text (special tokens parsed) with one
// "<__media__>" marker per image, in order. Writes OUT_DIR/embd-<i>.bin
// [rows][n_embd] per image, OUT_DIR/tokens.txt (one id per position, -1 for
// image rows) and OUT_DIR/logits.bin [positions][n_vocab], all F32. With
// --tensors, the encoder's intermediates whose names match REGEX (e.g.
// "inp_raw|layer_out-.*|vit_out|after_.*") go to OUT_DIR/<name>.bin as F32
// in ggml's layout, from the last image encoded. --generate continues the
// prompt greedily for N tokens into OUT_DIR/generated.txt (one id per line).
// Build
// against a llama.cpp checkout:
//
//   c++ -O2 -std=c++17 tools/oracle/mtmd_dump.cpp -I$L/include \
//     -I$L/ggml/include -I$L/tools/mtmd -L$L/build-cpu/bin -lmtmd -lllama \
//     -lggml -lggml-base -Wl,-rpath,$L/build-cpu/bin -o mtmd_dump

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <regex>
#include <sstream>
#include <string>
#include <vector>

#include "ggml-backend.h"
#include "ggml.h"
#include "llama.h"
#include "mtmd-helper.h"
#include "mtmd.h"

namespace {

bool Write(const std::string& path, const float* data, size_t count) {
  std::FILE* f = std::fopen(path.c_str(), "wb");
  if (f == nullptr) {
    std::fprintf(stderr, "cannot write %s\n", path.c_str());
    return false;
  }
  const bool ok = std::fwrite(data, sizeof(float), count, f) == count;
  std::fclose(f);
  return ok;
}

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
  Write(st->dir + "/" + name + ".bin", data.data(), data.size());
  return true;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 6) {
    std::fprintf(stderr,
                 "usage: %s MODEL MMPROJ PROMPT.txt OUT_DIR IMAGE... "
                 "[--embd-only]\n",
                 argv[0]);
    return 1;
  }
  const std::string dir = argv[4];
  std::vector<std::string> images;
  bool embd_only = false;
  int generate = 0;
  DumpState st{std::regex("$^"), dir};
  for (int i = 5; i < argc; ++i) {
    if (std::strcmp(argv[i], "--embd-only") == 0)
      embd_only = true;
    else if (std::strcmp(argv[i], "--generate") == 0 && i + 1 < argc)
      generate = std::atoi(argv[++i]);
    else if (std::strcmp(argv[i], "--tensors") == 0 && i + 1 < argc)
      st.pattern = std::regex(argv[++i]);
    else
      images.push_back(argv[i]);
  }
  std::ifstream in(argv[3]);
  std::stringstream ss;
  ss << in.rdbuf();
  const std::string prompt = ss.str();

  llama_backend_init();
  llama_model_params mp = llama_model_default_params();
  mp.n_gpu_layers = 0;
  llama_model* model = llama_model_load_from_file(argv[1], mp);
  if (model == nullptr)
    return 1;
  mtmd_context_params cp = mtmd_context_params_default();
  cp.use_gpu = false;
  cp.warmup = false;
  if (std::getenv("MTMD_DUMP_NO_FA") != nullptr)
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
  cp.cb_eval = OnTensor;
  cp.cb_eval_user_data = &st;
  mtmd_context* mctx = mtmd_init_from_file(argv[2], model, cp);
  if (mctx == nullptr)
    return 1;

  std::vector<mtmd_helper_bitmap_wrapper> wrapped;
  std::vector<const mtmd_bitmap*> bitmaps;
  for (const auto& path : images) {
    wrapped.push_back(mtmd_helper_bitmap_init_from_file(
        mctx, path.c_str(), false, mtmd_helper_init_opt_default()));
    if (wrapped.back().bitmap == nullptr) {
      std::fprintf(stderr, "cannot load %s\n", path.c_str());
      return 1;
    }
    bitmaps.push_back(wrapped.back().bitmap);
  }
  mtmd_input_text text{prompt.c_str(), prompt.size(), false, true};
  mtmd_input_chunks* chunks = mtmd_input_chunks_init();
  if (mtmd_tokenize(mctx, chunks, &text, bitmaps.data(), bitmaps.size()) != 0)
    return 1;

  const int n_embd = llama_model_n_embd_inp(model);
  // Every position's input: a token id, or an embedding row.
  std::vector<llama_token> ids;
  std::vector<std::vector<float>> rows;  // per position; empty for tokens
  int image = 0;
  for (size_t c = 0; c < mtmd_input_chunks_size(chunks); ++c) {
    const mtmd_input_chunk* chunk = mtmd_input_chunks_get(chunks, c);
    if (mtmd_input_chunk_get_type(chunk) == MTMD_INPUT_CHUNK_TYPE_TEXT) {
      size_t n = 0;
      const llama_token* t = mtmd_input_chunk_get_tokens_text(chunk, &n);
      for (size_t i = 0; i < n; ++i) {
        ids.push_back(t[i]);
        rows.emplace_back();
      }
      continue;
    }
    if (mtmd_encode_chunk(mctx, chunk) != 0)
      return 1;
    const size_t n = mtmd_input_chunk_get_n_tokens(chunk);
    const float* e = mtmd_get_output_embd(mctx);
    if (!Write(dir + "/embd-" + std::to_string(image++) + ".bin", e,
               n * n_embd))
      return 1;
    std::fprintf(stderr, "image %d: %zu rows\n", image - 1, n);
    for (size_t i = 0; i < n; ++i) {
      ids.push_back(-1);
      rows.emplace_back(e + i * n_embd, e + (i + 1) * n_embd);
    }
  }
  {
    std::FILE* f = std::fopen((dir + "/tokens.txt").c_str(), "w");
    if (f == nullptr)
      return 1;
    for (const llama_token t : ids)
      std::fprintf(f, "%d\n", t);
    std::fclose(f);
  }
  if (embd_only)
    return 0;

  const int n_pos = static_cast<int>(ids.size());
  llama_context_params ctxp = llama_context_default_params();
  ctxp.n_ctx = n_pos + generate + 16;
  ctxp.n_batch = n_pos;
  ctxp.n_ubatch = n_pos;
  llama_context* ctx = llama_init_from_model(model, ctxp);
  if (ctx == nullptr)
    return 1;
  const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
  std::vector<float> logits(static_cast<size_t>(n_pos) * n_vocab);
  // Runs of tokens and of embedding rows go in separate batches.
  for (int begin = 0; begin < n_pos;) {
    const bool embd = ids[begin] < 0;
    int end = begin;
    while (end < n_pos && (ids[end] < 0) == embd)
      ++end;
    const int n = end - begin;
    llama_batch b = llama_batch_init(n, embd ? n_embd : 0, 1);
    b.n_tokens = n;
    for (int i = 0; i < n; ++i) {
      if (embd)
        std::memcpy(b.embd + static_cast<size_t>(i) * n_embd,
                    rows[begin + i].data(), n_embd * sizeof(float));
      else
        b.token[i] = ids[begin + i];
      b.pos[i] = begin + i;
      b.n_seq_id[i] = 1;
      b.seq_id[i][0] = 0;
      b.logits[i] = 1;
    }
    if (llama_decode(ctx, b) != 0)
      return 1;
    for (int i = 0; i < n; ++i)
      std::memcpy(&logits[static_cast<size_t>(begin + i) * n_vocab],
                  llama_get_logits_ith(ctx, i), n_vocab * sizeof(float));
    llama_batch_free(b);
    begin = end;
  }
  if (!Write(dir + "/logits.bin", logits.data(), logits.size()))
    return 1;
  if (generate <= 0)
    return 0;
  std::FILE* out = std::fopen((dir + "/generated.txt").c_str(), "w");
  if (out == nullptr)
    return 1;
  const float* last = &logits[static_cast<size_t>(n_pos - 1) * n_vocab];
  for (int g = 0; g < generate; ++g) {
    llama_token next = 0;
    for (int v = 1; v < n_vocab; ++v) {
      if (last[v] > last[next])
        next = v;
    }
    std::fprintf(out, "%d\n", next);
    llama_batch b = llama_batch_get_one(&next, 1);
    if (llama_decode(ctx, b) != 0)
      return 1;
    last = llama_get_logits_ith(ctx, -1);
  }
  std::fclose(out);
  return 0;
}
