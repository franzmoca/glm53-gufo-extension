// The draft screening head (E43): the 2-bit copy of a Q8_0 head scores rows
// as a host emulation does, the selected rows are the top
// glm53_screen_top() of those scores, and their re-scores are the exact Q8_0
// dot products.
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>
#include <vector>

#include "glm53_ops.h"

namespace {

constexpr uint32_t kRows = 5000;
constexpr uint32_t kCols = 1024;

float Half(uint16_t bits) {
  __half h;
  std::memcpy(&h, &bits, sizeof(h));
  return __half2float(h);
}

uint16_t ToHalf(float v) {
  const __half h = __float2half(v);
  uint16_t bits = 0;
  std::memcpy(&bits, &h, sizeof(bits));
  return bits;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("screen_head: no HIP device, skipped");
    return 77;
  }
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  // Q8_0 rows: 34-byte blocks of an FP16 scale and 32 int8 values.
  const uint32_t nb = kCols / 32;
  std::vector<uint8_t> w(static_cast<size_t>(kRows) * nb * 34);
  for (uint32_t r = 0; r < kRows; ++r) {
    for (uint32_t b = 0; b < nb; ++b) {
      uint8_t* p = w.data() + (static_cast<size_t>(r) * nb + b) * 34;
      const uint16_t d = ToHalf(0.01F * (1.0F + 0.5F * std::abs(normal(rng))));
      std::memcpy(p, &d, 2);
      for (int i = 0; i < 32; ++i) {
        p[2 + i] = static_cast<uint8_t>(static_cast<int8_t>(
            std::clamp(std::lround(normal(rng) * 40.0F), -127L, 127L)));
      }
    }
  }
  std::vector<float> x(kCols);
  for (float& v : x)
    v = normal(rng);

  const uint64_t screen_bytes = glm53_screen_bytes(kRows, kCols);
  const uint32_t top = glm53_screen_top();
  void *dw = nullptr, *dscreen = nullptr;
  float *dx = nullptr, *dy = nullptr, *dval = nullptr;
  int32_t* didx = nullptr;
  if (hipMalloc(&dw, w.size()) != hipSuccess ||
      hipMalloc(&dscreen, screen_bytes) != hipSuccess ||
      hipMalloc(&dx, kCols * sizeof(float)) != hipSuccess ||
      hipMalloc(&dy, kRows * sizeof(float)) != hipSuccess ||
      hipMalloc(&dval, top * sizeof(float)) != hipSuccess ||
      hipMalloc(&didx, top * sizeof(int32_t)) != hipSuccess) {
    std::fputs("FAIL: allocation\n", stderr);
    return 1;
  }
  (void)hipMemcpy(dw, w.data(), w.size(), hipMemcpyHostToDevice);
  (void)hipMemcpy(dx, x.data(), kCols * sizeof(float), hipMemcpyHostToDevice);
  if (glm53_screen_quantize_q8_0(dw, dscreen, kRows, kCols, nullptr) != 0 ||
      glm53_screen_head(dscreen, dw, dx, dy, didx, dval, kRows, kCols,
                        nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fputs("FAIL: launch\n", stderr);
    return 1;
  }
  std::vector<uint8_t> screen(screen_bytes);
  std::vector<float> y(kRows), val(top);
  std::vector<int32_t> idx(top);
  (void)hipMemcpy(screen.data(), dscreen, screen_bytes, hipMemcpyDeviceToHost);
  (void)hipMemcpy(y.data(), dy, kRows * sizeof(float), hipMemcpyDeviceToHost);
  (void)hipMemcpy(idx.data(), didx, top * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(val.data(), dval, top * sizeof(float), hipMemcpyDeviceToHost);

  int failures = 0;
  // Screen scores against a host decode of the device's own codes.
  const uint64_t groups = static_cast<uint64_t>(kRows) * (kCols / 64);
  const uint8_t* codes = screen.data();
  const auto* scales = reinterpret_cast<const uint16_t*>(codes + groups * 16);
  double worst = 0.0;
  for (uint32_t r = 0; r < kRows; ++r) {
    double acc = 0.0;
    for (uint32_t g = 0; g < kCols / 64; ++g) {
      const uint64_t gi = static_cast<uint64_t>(r) * (kCols / 64) + g;
      const float s = Half(scales[gi]);
      for (int i = 0; i < 64; ++i) {
        const int c = (codes[gi * 16 + i / 4] >> (2 * (i % 4))) & 3;
        acc += static_cast<double>((2 * c - 3) * s) * x[g * 64 + i];
      }
    }
    worst = std::max(worst, std::abs(acc - y[r]) / (1.0 + std::abs(acc)));
  }
  if (worst > 1e-4) {
    std::fprintf(stderr, "FAIL: screen GEMV error %.3g\n", worst);
    ++failures;
  }
  // The selection is the top `top` screen scores.
  std::vector<float> sorted = y;
  std::nth_element(sorted.begin(), sorted.begin() + (top - 1), sorted.end(),
                   std::greater<>());
  const float threshold = sorted[top - 1];
  std::set<int32_t> chosen(idx.begin(), idx.end());
  if (chosen.size() != top) {
    std::fputs("FAIL: selected rows repeat\n", stderr);
    ++failures;
  }
  for (const int32_t i : idx) {
    if (i < 0 || static_cast<uint32_t>(i) >= kRows || y[i] < threshold) {
      std::fprintf(stderr, "FAIL: row %d is not in the top %u\n", i, top);
      ++failures;
      break;
    }
  }
  // Re-scores are the exact Q8_0 dot products.
  for (uint32_t c = 0; c < top && idx[c] >= 0; ++c) {
    double acc = 0.0;
    for (uint32_t b = 0; b < nb; ++b) {
      const uint8_t* p = w.data() + (static_cast<size_t>(idx[c]) * nb + b) * 34;
      uint16_t d = 0;
      std::memcpy(&d, p, 2);
      for (int i = 0; i < 32; ++i) {
        acc += static_cast<double>(Half(d)) * static_cast<int8_t>(p[2 + i]) *
               x[b * 32 + i];
      }
    }
    if (std::abs(acc - val[c]) > 1e-4 * (1.0 + std::abs(acc))) {
      std::fprintf(stderr, "FAIL: re-score %u: %.6f vs %.6f\n", c, val[c], acc);
      ++failures;
      break;
    }
  }
  // Batched screening head (7 rows, top-16): row 0 matches single-row top-16.
  constexpr uint32_t kBatch = 7;
  constexpr uint32_t kTopK = 16;
  std::vector<float> xb(static_cast<size_t>(kBatch) * kCols);
  std::copy(x.begin(), x.end(), xb.begin());
  for (size_t i = kCols; i < xb.size(); ++i)
    xb[i] = normal(rng);
  float *dxb = nullptr, *dyb = nullptr, *dsval = nullptr, *dkval = nullptr;
  void* dx16 = nullptr;
  int32_t *dsidx = nullptr, *dkidx = nullptr;
  if (hipMalloc(&dxb, xb.size() * sizeof(float)) != hipSuccess ||
      hipMalloc(&dx16, 16ULL * kCols * sizeof(__half)) != hipSuccess ||
      hipMalloc(&dyb, static_cast<size_t>(kBatch) * kRows * sizeof(float)) !=
          hipSuccess ||
      hipMalloc(&dsidx, static_cast<size_t>(kBatch) * top * sizeof(int32_t)) !=
          hipSuccess ||
      hipMalloc(&dsval, static_cast<size_t>(kBatch) * top * sizeof(float)) !=
          hipSuccess ||
      hipMalloc(&dkval, static_cast<size_t>(kBatch) * kTopK * sizeof(float)) !=
          hipSuccess ||
      hipMalloc(&dkidx, static_cast<size_t>(kBatch) * kTopK *
                            sizeof(int32_t)) != hipSuccess) {
    std::fputs("FAIL: batch allocation\n", stderr);
    return 1;
  }
  (void)hipMemcpy(dxb, xb.data(), xb.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  if (glm53_screen_head_topk(dscreen, dw, dxb, kBatch, dx16, dyb, dsidx, dsval,
                             dkval, dkidx, kTopK, kRows, kCols, nullptr) != 0 ||
      hipDeviceSynchronize() != hipSuccess) {
    std::fputs("FAIL: batch launch\n", stderr);
    return 1;
  }
  (void)hipFree(dx16);
  std::vector<float> kval(kBatch * kTopK);
  std::vector<int32_t> kidx(kBatch * kTopK);
  (void)hipMemcpy(kval.data(), dkval, kval.size() * sizeof(float),
                  hipMemcpyDeviceToHost);
  (void)hipMemcpy(kidx.data(), dkidx, kidx.size() * sizeof(int32_t),
                  hipMemcpyDeviceToHost);
  std::vector<std::pair<float, int32_t>> ref0(top);
  for (uint32_t c = 0; c < top; ++c)
    ref0[c] = {val[c], idx[c]};
  std::sort(ref0.begin(), ref0.end(), [](const auto& a, const auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  });
  for (uint32_t j = 0; j < kTopK; ++j) {
    if (kidx[j] != ref0[j].second ||
        std::abs(kval[j] - ref0[j].first) >
            1e-4F * (1.0F + std::abs(ref0[j].first))) {
      std::fprintf(stderr,
                   "FAIL: batch row 0 top %u: (%d, %.5f) vs (%d, %.5f)\n", j,
                   kidx[j], kval[j], ref0[j].second, ref0[j].first);
      ++failures;
      break;
    }
  }
  for (uint32_t r = 1; r < kBatch; ++r) {
    for (uint32_t j = 1; j < kTopK; ++j) {
      if (kval[r * kTopK + j] > kval[r * kTopK + j - 1]) {
        std::fprintf(stderr, "FAIL: batch row %u not sorted at %u\n", r, j);
        ++failures;
        break;
      }
    }
  }
  (void)hipFree(dxb);
  (void)hipFree(dyb);
  (void)hipFree(dsidx);
  (void)hipFree(dsval);
  (void)hipFree(dkval);
  (void)hipFree(dkidx);
  (void)hipFree(dw);
  (void)hipFree(dscreen);
  (void)hipFree(dx);
  (void)hipFree(dy);
  (void)hipFree(dval);
  (void)hipFree(didx);
  if (failures != 0)
    return 1;
  std::printf("screen_head: ok (GEMV error %.2g)\n", worst);
  return 0;
}
