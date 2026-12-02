// Loads a GLM-5.3 Flash GGUF with every weight resident and reports the
// configuration, the uploaded bytes and the load time.
//
//   glm53_load_probe MODEL-00001-of-0000N.gguf

#include <hip/hip_runtime.h>

#include <chrono>
#include <cstdio>
#include <string>

#include "runtime/glm53_model.hpp"

int main(int argc, char** argv) {
  if (argc < 2) {
    std::fprintf(stderr, "usage: %s MODEL.gguf\n", argv[0]);
    return 2;
  }
  std::size_t free0 = 0, total = 0;
  (void)hipMemGetInfo(&free0, &total);
  const auto t0 = std::chrono::steady_clock::now();
  std::string error;
  auto model = gufo::models::glm53::Model::Load(argv[1], &error);
  if (!model) {
    std::fprintf(stderr, "load failed: %s\n", error.c_str());
    return 1;
  }
  const double secs =
      std::chrono::duration<double>(std::chrono::steady_clock::now() - t0)
          .count();
  std::size_t free1 = 0;
  (void)hipMemGetInfo(&free1, &total);
  const auto& c = model->config();
  std::size_t mla = 0;
  for (const auto& L : model->layers())
    mla += L.is_mla ? 1 : 0;
  std::printf("layers %u (+%u MTP), %zu MLA / %zu KDA, %u experts top-%u\n",
              c.n_layer, c.nextn_layers, mla, c.n_layer - mla, c.n_expert,
              c.n_expert_used);
  std::printf("weights %.2f GiB uploaded in %.1f s (%.2f GiB/s)\n",
              model->weight_bytes() / 1073741824.0, secs,
              model->weight_bytes() / 1073741824.0 / secs);
  std::printf("device free %.2f -> %.2f GiB of %.2f GiB\n",
              free0 / 1073741824.0, free1 / 1073741824.0, total / 1073741824.0);
  std::printf("expert types: gate %d up %d down %d (layer 3), mtp gate %d\n",
              model->layers()[3].ffn_gate_exps.type,
              model->layers()[3].ffn_up_exps.type,
              model->layers()[3].ffn_down_exps.type,
              model->mtp().ffn_gate_exps.type);
  return 0;
}
