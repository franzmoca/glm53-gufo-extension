// Runs a prompt through the GLM-5.3 Flash decoder, one token at a time or
// in chunks of --chunk tokens, and greedy-decodes a continuation.
//
//   glm53_decode_probe MODEL.gguf "prompt" [--generate N] [--tap]
//                      [--chunk N] [--context N]
//                      [--tokens FILE] [--dump DIR [--dump-regex RE]]
//                      [--logits-only] [--rows POS:FILE]...
//                      [--stream-experts [--expert-cache-bytes N]]
//
// --stream-experts streams the trunk's routed experts through Gufo's expert
// store, its cache sized to the available memory less 4 GiB (or N bytes).
//
// --tokens reads the prompt ids (one per line) instead of encoding PROMPT.
// --dump writes every tap as DIR/<name>-<layer>.bin, the logits of every
// prompt position as DIR/logits.bin in tools/oracle/llama_dump.cpp's form
// (compare with tools/oracle/compare_dump.py) and the greedy continuation
// as DIR/generated.txt. --dump-regex limits the taps written to the keys
// matching RE (the logits are always written).
// --logits-only writes only the logits and installs no tap: a tap switches
// some kernels (2-8 token chunks run the chunked FP16 KDA instead of the
// fused recurrence), so only this measures the path serving runs.
//
// --rows replaces the input embeddings from position POS with FILE's F32
// rows of d_model values (an image's, from glm53_vision_probe or
// tools/oracle/mtmd_dump); a -1 in --tokens stands for `<|image|>`.
//
// --tap prints every named intermediate as "name-layer sum first3 last3"
// over all prompt tokens, in llama-eval-callback's form, for comparison
// with tools/oracle/eval_sums.py.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <numeric>
#include <regex>
#include <string>
#include <utility>
#include <vector>

#include "runtime/glm53_decode.hpp"
#include "runtime/glm53_model.hpp"

namespace {

struct TapStat {
  double sum = 0;
  std::vector<std::vector<float>> heads;  // per token: first 3, last 3
};

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s MODEL.gguf PROMPT [--generate N] [--tap]\n",
                 argv[0]);
    return 2;
  }
  int generate = 16;
  int chunk = 1;
  int slice = 0;  // decoder workspace rows; 0: the chunk
  int context = 4096;
  bool tap = false;
  bool logits_only = false;
  const char* tokens_file = nullptr;
  std::vector<std::pair<std::size_t, std::string>> row_files;
  std::string dump_dir;
  std::regex dump_regex(".*");
  gufo::models::glm53::LoadOptions load_options;
  for (int i = 3; i < argc; ++i) {
    if (std::strcmp(argv[i], "--generate") == 0 && i + 1 < argc) {
      generate = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--chunk") == 0 && i + 1 < argc) {
      chunk = std::max(1, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--slice") == 0 && i + 1 < argc) {
      slice = std::max(0, std::atoi(argv[++i]));
    } else if (std::strcmp(argv[i], "--context") == 0 && i + 1 < argc) {
      context = std::atoi(argv[++i]);
    } else if (std::strcmp(argv[i], "--tap") == 0) {
      tap = true;
    } else if (std::strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
      tokens_file = argv[++i];
    } else if (std::strcmp(argv[i], "--dump") == 0 && i + 1 < argc) {
      dump_dir = argv[++i];
    } else if (std::strcmp(argv[i], "--dump-regex") == 0 && i + 1 < argc) {
      dump_regex = std::regex(argv[++i]);
    } else if (std::strcmp(argv[i], "--rows") == 0 && i + 1 < argc) {
      const std::string spec = argv[++i];
      const auto colon = spec.find(':');
      if (colon == std::string::npos) {
        std::fprintf(stderr, "--rows takes POS:FILE\n");
        return 2;
      }
      row_files.emplace_back(std::stoul(spec.substr(0, colon)),
                             spec.substr(colon + 1));
    } else if (std::strcmp(argv[i], "--logits-only") == 0) {
      logits_only = true;
    } else if (std::strcmp(argv[i], "--stream-experts") == 0) {
      load_options.stream_experts = true;
    } else if (std::strcmp(argv[i], "--expert-cache-bytes") == 0 &&
               i + 1 < argc) {
      load_options.expert_cache_bytes = std::strtoull(argv[++i], nullptr, 10);
    }
  }
  using gufo::models::glm53::Decoder;
  using gufo::models::glm53::Model;
  std::string error;
  load_options.max_batch_tokens = static_cast<std::uint32_t>(chunk);
  auto model = Model::Load(argv[1], &error, load_options);
  if (!model) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  auto dec = Decoder::Create(*model, static_cast<std::uint32_t>(context),
                             &error, static_cast<std::uint32_t>(chunk), nullptr,
                             false, static_cast<std::uint32_t>(slice));
  if (!dec) {
    std::fprintf(stderr, "decoder failed: %s\n", error.c_str());
    return 1;
  }
  // The cache fills once the decoder's buffers exist, as serving does.
  if (!model->FitExpertCache(std::uint64_t{4} << 30)) {
    std::fprintf(stderr, "cannot fill the streamed expert cache\n");
    return 1;
  }
  std::vector<std::int32_t> prompt;
  if (tokens_file != nullptr) {
    if (FILE* f = std::fopen(tokens_file, "r")) {
      int id = 0;
      while (std::fscanf(f, "%d", &id) == 1)
        prompt.push_back(id);
      std::fclose(f);
    }
  } else {
    prompt = model->tokenizer().Encode(argv[2]);
  }
  const std::int32_t image_token = model->tokenizer().Find("<|image|>");
  for (auto& t : prompt) {
    if (t == -1)
      t = image_token;
  }
  std::vector<Decoder::InputRows> input_rows;
  std::vector<void*> row_buffers;
  const std::size_t dm = model->config().d_model;
  for (const auto& [position, path] : row_files) {
    std::vector<float> host;
    if (FILE* f = std::fopen(path.c_str(), "rb")) {
      float v = 0;
      while (std::fread(&v, sizeof(float), 1, f) == 1)
        host.push_back(v);
      std::fclose(f);
    }
    if (host.empty() || host.size() % dm != 0) {
      std::fprintf(stderr, "%s: not rows of %zu floats\n", path.c_str(), dm);
      return 1;
    }
    void* device = nullptr;
    if (hipMalloc(&device, host.size() * sizeof(float)) != hipSuccess ||
        hipMemcpy(device, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      std::fprintf(stderr, "cannot upload %s\n", path.c_str());
      return 1;
    }
    row_buffers.push_back(device);
    input_rows.push_back({static_cast<std::uint32_t>(position),
                          static_cast<std::uint32_t>(host.size() / dm),
                          static_cast<const float*>(device)});
  }
  dec->set_input_rows(input_rows);
  std::printf("prompt tokens:");
  for (auto t : prompt)
    std::printf(" %d", t);
  std::printf("\n");

  std::vector<std::string> order;
  std::map<std::string, TapStat> stats;
  std::map<std::string, FILE*> dumps;
  const auto dump_file = [&](const std::string& key) {
    auto [it, inserted] = dumps.try_emplace(key, nullptr);
    if (inserted)
      it->second = std::fopen((dump_dir + "/" + key + ".bin").c_str(), "wb");
    return it->second;
  };
  if (tap || (!dump_dir.empty() && !logits_only)) {
    dec->set_tap([&](const char* name, int layer, const float* p,
                     std::size_t n) {
      std::string key = name;
      if (layer >= 0)
        key += "-" + std::to_string(layer);
      const bool dump = !dump_dir.empty() && std::regex_match(key, dump_regex);
      if (!tap && !dump)
        return;
      std::vector<float> h(n);
      (void)hipMemcpy(h.data(), p, n * sizeof(float), hipMemcpyDeviceToHost);
      auto [it, inserted] = stats.try_emplace(key);
      if (inserted)
        order.push_back(key);
      it->second.sum += std::accumulate(h.begin(), h.end(), 0.0);
      std::vector<float> head(h.begin(),
                              h.begin() + std::min<std::size_t>(3, n));
      head.insert(head.end(), h.end() - std::min<std::size_t>(3, n), h.end());
      it->second.heads.push_back(head);
      if (dump) {
        if (FILE* f = dump_file(key))
          std::fwrite(h.data(), sizeof(float), n, f);
      }
    });
  }

  std::vector<float> logits;
  const auto argmax = [&]() {
    return static_cast<std::int32_t>(
        std::max_element(logits.begin(), logits.end()) - logits.begin());
  };
  const auto t0 = std::chrono::steady_clock::now();
  dec->set_all_logits(!dump_dir.empty());
  for (std::size_t at = 0; at < prompt.size(); at += chunk) {
    const std::size_t n = std::min<std::size_t>(chunk, prompt.size() - at);
    if (!dec->Prefill(prompt.data() + at, n, &error)) {
      std::fprintf(stderr, "prefill failed: %s\n", error.c_str());
      return 1;
    }
    if (!dump_dir.empty()) {
      if (!dec->Logits(&logits, &error))
        return 1;
      std::fwrite(logits.data(), sizeof(float), logits.size(),
                  dump_file("logits"));
    }
  }
  for (auto& [key, f] : dumps) {
    if (f != nullptr)
      std::fclose(f);
  }
  const double prefill =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  dec->set_tap(nullptr);
  if (!dec->Logits(&logits, &error))
    return 1;
  logits.erase(logits.begin(),
               logits.end() - model->config().n_vocab);  // the last row
  dec->set_all_logits(false);

  if (tap) {
    for (const auto& key : order) {
      const auto& s = stats[key];
      std::printf("TAP %s sum=%.6f", key.c_str(), s.sum);
      for (const auto& head : s.heads) {
        std::printf(" [");
        for (float v : head)
          std::printf(" %.4f", v);
        std::printf(" ]");
      }
      std::printf("\n");
    }
  }

  std::vector<int> top(logits.size());
  std::iota(top.begin(), top.end(), 0);
  std::partial_sort(top.begin(), top.begin() + 5, top.end(),
                    [&](int a, int b) { return logits[a] > logits[b]; });
  std::printf("top5:");
  for (int i = 0; i < 5; ++i) {
    std::printf(" %d(%s)=%.4f", top[i],
                model->tokenizer().Decode(top[i]).c_str(), logits[top[i]]);
  }
  std::printf("\nlogit sum %.4f\n",
              std::accumulate(logits.begin(), logits.end(), 0.0));

  std::vector<std::int32_t> out;
  const auto t1 = std::chrono::steady_clock::now();
  for (int i = 0; i < generate; ++i) {
    const std::int32_t next = argmax();
    out.push_back(next);
    if (!dec->Step(next, &error) || !dec->Logits(&logits, &error)) {
      std::fprintf(stderr, "step failed: %s\n", error.c_str());
      return 1;
    }
  }
  const double gen =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t1)
          .count();
  std::printf("continuation: %s\n", model->tokenizer().Decode(out).c_str());
  if (!dump_dir.empty()) {
    if (FILE* f = std::fopen((dump_dir + "/generated.txt").c_str(), "w")) {
      for (const std::int32_t t : out)
        std::fprintf(f, "%d\n", t);
      std::fclose(f);
    }
  }
  std::printf(
      "prompt %zu tok in %.2f s (%.2f tok/s), %d tok in %.2f s "
      "(%.2f tok/s)\n",
      prompt.size(), prefill, prompt.size() / prefill, generate, gen,
      generate / gen);
  if (auto* store = model->expert_store())
    store->Log();
  return 0;
}
