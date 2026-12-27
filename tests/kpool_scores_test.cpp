// The k-pool scorers against a host reference: decode rows (E75) bit for bit
// with the FP32 sums of KpoolScoresKernel, prefill rows (E72) within the
// error of their FP16 inputs and independent of the batch they run in.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <vector>

#include "glm53_ops.h"

namespace {

constexpr uint32_t kHeads = 32;
constexpr uint32_t kDim = 128;
constexpr uint32_t kLanes = 32;
constexpr uint32_t kKpool = 4;
constexpr uint32_t kTop = 512;
constexpr float kScale = 0.0883883F;
constexpr float kUnwritten = -7.0F;

template<typename T>
T* Upload(const std::vector<T>& v) {
  void* p = nullptr;
  if (hipMalloc(&p, v.size() * sizeof(T)) != hipSuccess ||
      hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice) !=
          hipSuccess) {
    std::fputs("FAIL: upload\n", stderr);
    std::exit(1);
  }
  return static_cast<T*>(p);
}

std::vector<float> Download(const float* p, size_t n) {
  std::vector<float> v(n);
  if (hipMemcpy(v.data(), p, n * sizeof(float), hipMemcpyDeviceToHost) !=
      hipSuccess) {
    std::fputs("FAIL: download\n", stderr);
    std::exit(1);
  }
  return v;
}

// One pool's score in the order of the FP32 kernels: a fused sum per lane,
// then a butterfly over the lanes.
float ScoreFp32(const float* q, const float* w, const float* key) {
  float score = 0.0F;
  for (uint32_t h = 0; h < kHeads; ++h) {
    float lane[kLanes] = {};
    for (uint32_t i = 0; i < kDim; ++i)
      lane[i % kLanes] = std::fma(q[h * kDim + i], key[i], lane[i % kLanes]);
    for (uint32_t o = kLanes / 2; o > 0; o >>= 1)
      for (uint32_t l = 0; l < o; ++l)
        lane[l] += lane[l + o];
    score = std::fma(std::max(lane[0], 0.0F), w[h], score);
  }
  return score * kScale;
}

struct Fp64Score {
  double value;
  double magnitude;  // the same sum over absolute products
};

Fp64Score ScoreFp64(const float* q, const float* w, const float* key) {
  Fp64Score s{0.0, 0.0};
  for (uint32_t h = 0; h < kHeads; ++h) {
    double dot = 0.0;
    double magnitude = 0.0;
    for (uint32_t i = 0; i < kDim; ++i) {
      const double p = static_cast<double>(q[h * kDim + i]) * key[i];
      dot += p;
      magnitude += std::abs(p);
    }
    s.value += std::max(dot, 0.0) * w[h];
    s.magnitude += magnitude * std::abs(w[h]);
  }
  return {s.value * kScale, s.magnitude * kScale};
}

uint32_t Bits(float f) {
  uint32_t u = 0;
  std::memcpy(&u, &f, sizeof(u));
  return u;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("kpool_scores: no HIP device, skipped");
    return 77;
  }
  constexpr uint32_t kMaxRows = 130;
  constexpr uint32_t kMaxPools = 1500;
  constexpr uint32_t kStride = kMaxPools + 5;
  std::mt19937 rng(7);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> q(static_cast<size_t>(kMaxRows) * kHeads * kDim);
  std::vector<float> w(static_cast<size_t>(kMaxRows) * kHeads);
  std::vector<float> keys(static_cast<size_t>(kMaxPools) * kDim);
  for (auto* v : {&q, &w, &keys})
    for (float& x : *v)
      x = normal(rng);
  const std::vector<float> unwritten(static_cast<size_t>(kMaxRows) * kStride,
                                     kUnwritten);
  float* dq = Upload(q);
  float* dw = Upload(w);
  float* dkeys = Upload(keys);
  float* dscores = Upload(unwritten);

  int failures = 0;
  const auto fail = [&](const char* what, uint32_t n, uint32_t pools,
                        uint32_t t, uint32_t p, double got, double want) {
    if (++failures <= 10)
      std::fprintf(stderr,
                   "FAIL: %s, %u rows, %u pools, row %u pool %u: %.9g vs "
                   "%.9g\n",
                   what, n, pools, t, p, got, want);
  };
  const auto reset = [&] {
    if (hipMemcpy(dscores, unwritten.data(), unwritten.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess)
      ++failures;
  };
  const auto run = [&](uint32_t n, uint32_t pools) {
    reset();
    if (glm53_kpool_scores(dq, dw, dkeys, pools, kHeads, kDim, kScale, dscores,
                           kStride, n, nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      std::fputs("FAIL: launch\n", stderr);
      std::exit(1);
    }
    return Download(dscores, static_cast<size_t>(n) * kStride);
  };
  const auto query = [&](uint32_t t) {
    return q.data() + static_cast<size_t>(t) * kHeads * kDim;
  };
  const auto weight = [&](uint32_t t) {
    return w.data() + static_cast<size_t>(t) * kHeads;
  };
  const auto key = [&](uint32_t p) {
    return keys.data() + static_cast<size_t>(p) * kDim;
  };

  // Decode and verify rows, and the device-position variant.
  for (const uint32_t pools : {1U, 31U, 32U, 33U, 600U, kMaxPools}) {
    for (const uint32_t n : {1U, 5U, 8U}) {
      const auto got = run(n, pools);
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t p = 0; p < kStride; ++p) {
          const float want =
              p < pools ? ScoreFp32(query(t), weight(t), key(p)) : kUnwritten;
          const float have = got[static_cast<size_t>(t) * kStride + p];
          if (Bits(have) != Bits(want))
            fail("decode", n, pools, t, p, have, want);
        }
    }
    reset();
    uint32_t* dpos = Upload(std::vector<uint32_t>{pools * kKpool - 1});
    if (glm53_kpool_scores_pos(dq, dw, dkeys, dpos, kKpool, kTop, kMaxPools,
                               kHeads, kDim, kScale, dscores, kStride,
                               nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      std::fputs("FAIL: launch\n", stderr);
      return 1;
    }
    const auto got = Download(dscores, kStride);
    for (uint32_t p = 0; p < kStride; ++p) {
      const float want = pools > kTop && p < pools
                             ? ScoreFp32(query(0), weight(0), key(p))
                             : kUnwritten;
      if (Bits(got[p]) != Bits(want))
        fail("device position", 1, pools, 0, p, got[p], want);
    }
    (void)hipFree(dpos);
  }

  // Prefill rows. FP16 inputs round each factor by at most 2^-11, relative.
  double worst = 0.0;
  for (const uint32_t pools : {1U, 255U, 257U, kMaxPools}) {
    const auto all = run(kMaxRows, pools);
    for (uint32_t t = 0; t < kMaxRows; ++t)
      for (uint32_t p = 0; p < kStride; ++p) {
        const float have = all[static_cast<size_t>(t) * kStride + p];
        if (p >= pools) {
          if (have != kUnwritten)
            fail("prefill past the pools", kMaxRows, pools, t, p, have,
                 kUnwritten);
          continue;
        }
        const Fp64Score want = ScoreFp64(query(t), weight(t), key(p));
        const double error = std::abs(have - want.value) / want.magnitude;
        worst = std::max(worst, error);
        if (!(error <= 0x1p-10))
          fail("prefill", kMaxRows, pools, t, p, have, want.value);
      }
    // A row's scores do not depend on the other rows of its tile.
    for (const uint32_t n : {9U, 64U, 65U}) {
      const auto got = run(n, pools);
      for (uint32_t t = 0; t < n; ++t)
        for (uint32_t p = 0; p < pools; ++p) {
          const size_t at = static_cast<size_t>(t) * kStride + p;
          if (Bits(got[at]) != Bits(all[at]))
            fail("prefill batch", n, pools, t, p, got[at], all[at]);
        }
    }
  }
  for (float* p : {dq, dw, dkeys, dscores})
    (void)hipFree(p);
  if (failures != 0) {
    std::fprintf(stderr, "kpool_scores: %d failures\n", failures);
    return 1;
  }
  std::printf("kpool_scores: ok (prefill error %.2g)\n", worst);
  return 0;
}
