// Runs one weight matrix through the vector (mmvq) and batched (MMQ) kernels
// on given activations, for comparing their accuracy on real data.
//
//   glm53_matmul_probe TYPE M K WEIGHT.bin X.bin N OUT_DIR
//
// WEIGHT.bin holds the raw ggml blocks ([M] rows of K values), X.bin N rows
// of K floats. Writes OUT_DIR/vec.bin (mmvq, 8 rows at a time) and
// OUT_DIR/mmq.bin, N rows of M floats each.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

#include "mmq/glm53_mmq.h"

namespace {

std::vector<char> ReadFile(const char* path) {
  std::vector<char> data;
  if (FILE* f = std::fopen(path, "rb")) {
    std::fseek(f, 0, SEEK_END);
    data.resize(static_cast<std::size_t>(std::ftell(f)));
    std::fseek(f, 0, SEEK_SET);
    if (std::fread(data.data(), 1, data.size(), f) != data.size())
      data.clear();
    std::fclose(f);
  }
  return data;
}

void WriteFile(const std::string& path, const std::vector<float>& v) {
  if (FILE* f = std::fopen(path.c_str(), "wb")) {
    std::fwrite(v.data(), sizeof(float), v.size(), f);
    std::fclose(f);
  }
}

}  // namespace

int main(int argc, char** argv) {
  if (argc != 8) {
    std::fprintf(stderr, "usage: %s TYPE M K WEIGHT.bin X.bin N OUT_DIR\n",
                 argv[0]);
    return 2;
  }
  const int type = std::atoi(argv[1]);
  const int M = std::atoi(argv[2]);
  const int K = std::atoi(argv[3]);
  const int N = std::atoi(argv[6]);
  const std::string out_dir = argv[7];
  const std::vector<char> w = ReadFile(argv[4]);
  const std::vector<char> x = ReadFile(argv[5]);
  if (w.empty() || x.size() < static_cast<std::size_t>(N) * K * sizeof(float) ||
      glm53_mmq_init(0) != 0) {
    std::fprintf(stderr, "bad input\n");
    return 1;
  }
  void *dw = nullptr, *dx = nullptr, *dy = nullptr;
  const std::size_t out_bytes = static_cast<std::size_t>(N) * M * sizeof(float);
  if (hipMalloc(&dw, w.size()) != hipSuccess ||
      hipMalloc(&dx, x.size()) != hipSuccess ||
      hipMalloc(&dy, out_bytes) != hipSuccess) {
    return 1;
  }
  (void)hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
  (void)hipMemcpy(dx, x.data(), x.size(), hipMemcpyHostToDevice);
  const auto* xf = static_cast<const float*>(dx);
  auto* yf = static_cast<float*>(dy);
  std::vector<float> host(static_cast<std::size_t>(N) * M);

  int status = 0;
  for (int r = 0; status == 0 && r < N; r += 8) {
    status = glm53_mmq_dense_vec_typed(type, dw,
                                       xf + static_cast<std::size_t>(r) * K,
                                       yf + static_cast<std::size_t>(r) * M, M,
                                       std::min(8, N - r), K, nullptr);
  }
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(host.data(), dy, out_bytes, hipMemcpyDeviceToHost);
  WriteFile(out_dir + "/vec.bin", host);

  status = status != 0
               ? status
               : glm53_mmq_dense_typed(type, dw, xf, yf, M, N, K, nullptr);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(host.data(), dy, out_bytes, hipMemcpyDeviceToHost);
  WriteFile(out_dir + "/mmq.bin", host);
  std::printf("status %d\n", status);
  return status;
}
