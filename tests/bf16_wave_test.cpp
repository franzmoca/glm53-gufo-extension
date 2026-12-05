// The grouped BF16 wave matvec (attn_v_b and other small BF16 projections)
// against a host emulation of its exact arithmetic: per-lane fmaf chains over
// 8-weight chunks and the xor-shuffle reduction. Rows of a verify batch must
// match one-row decode bit for bit (E12), and a faster variant must keep
// every bit (E47).
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "glm53_ops.h"

namespace {

float Bf16(uint16_t b) {
  const uint32_t u = static_cast<uint32_t>(b) << 16;
  float f = 0.0F;
  std::memcpy(&f, &u, sizeof(f));
  return f;
}

// Mirrors MatvecBF16WaveKernel's k % 8 == 0 path for one row and token.
float Emulate(const uint16_t* w, const float* x, uint32_t k) {
  float lanes[32];
  for (uint32_t lane = 0; lane < 32; ++lane) {
    float acc = 0.0F;
    for (uint32_t c = lane; c < k / 8; c += 32) {
      for (uint32_t j = 0; j < 8; ++j)
        acc = std::fmaf(Bf16(w[c * 8 + j]), x[c * 8 + j], acc);
    }
    lanes[lane] = acc;
  }
  for (uint32_t off = 16; off >= 1; off >>= 1) {
    float next[32];
    for (uint32_t lane = 0; lane < 32; ++lane)
      next[lane] = lanes[lane] + lanes[lane ^ off];
    std::memcpy(lanes, next, sizeof(lanes));
  }
  return lanes[0];
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("bf16_wave: no HIP device, skipped");
    return 77;
  }
  std::mt19937 rng(11);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  int failures = 0;
  struct Shape {
    uint32_t m, k, groups;
  };
  // attn_v_b-like (staged up to 8 rows), a wide K (staged up to 4 rows).
  for (const Shape sh : {Shape{256, 512, 4}, Shape{200, 1024, 3}}) {
    std::vector<uint16_t> w(static_cast<size_t>(sh.groups) * sh.m * sh.k);
    for (uint16_t& v : w) {
      const float f = normal(rng) * 0.05F;
      uint32_t u = 0;
      std::memcpy(&u, &f, sizeof(u));
      v = static_cast<uint16_t>(u >> 16);
    }
    for (uint32_t n = 1; n <= 8; ++n) {
      std::vector<float> x(static_cast<size_t>(n) * sh.groups * sh.k);
      for (float& v : x)
        v = normal(rng);
      std::vector<float> y(static_cast<size_t>(n) * sh.groups * sh.m);
      void *dw = nullptr, *dx = nullptr, *dy = nullptr;
      (void)hipMalloc(&dw, w.size() * 2);
      (void)hipMalloc(&dx, x.size() * 4);
      (void)hipMalloc(&dy, y.size() * 4);
      (void)hipMemcpy(dw, w.data(), w.size() * 2, hipMemcpyHostToDevice);
      (void)hipMemcpy(dx, x.data(), x.size() * 4, hipMemcpyHostToDevice);
      if (glm53_matvec_grouped_bf16(dw, static_cast<float*>(dx),
                                    static_cast<float*>(dy), sh.m, sh.k, n,
                                    sh.groups, nullptr) != 0 ||
          hipDeviceSynchronize() != hipSuccess) {
        std::fputs("FAIL: launch\n", stderr);
        return 1;
      }
      (void)hipMemcpy(y.data(), dy, y.size() * 4, hipMemcpyDeviceToHost);
      for (uint32_t t = 0; t < n && failures < 4; ++t) {
        for (uint32_t g = 0; g < sh.groups; ++g) {
          for (uint32_t r = 0; r < sh.m; ++r) {
            const float want = Emulate(
                w.data() + (static_cast<size_t>(g) * sh.m + r) * sh.k,
                x.data() + (static_cast<size_t>(t) * sh.groups + g) * sh.k,
                sh.k);
            const float got =
                y[(static_cast<size_t>(t) * sh.groups + g) * sh.m + r];
            if (std::memcmp(&want, &got, sizeof(float)) != 0) {
              std::fprintf(
                  stderr, "FAIL: m %u k %u n %u t %u g %u r %u: %.9g vs %.9g\n",
                  sh.m, sh.k, n, t, g, r, got, want);
              ++failures;
              r = sh.m;
              g = sh.groups;
            }
          }
        }
      }
      (void)hipFree(dw);
      (void)hipFree(dx);
      (void)hipFree(dy);
    }
  }
  if (failures != 0)
    return 1;
  std::puts("bf16_wave: ok");
  return 0;
}
