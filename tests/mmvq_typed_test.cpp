// The vendored mmvq matvecs and batched MMQ matmuls (dense and routed)
// against a CPU reference that
// dequantizes with Gufo's ggml routines, for every weight type the GLM-5.3
// Flash UD-Q2_K_XL and UD-Q3_K_XL builds use.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <random>
#include <vector>

#include "glm53_dense_f16.h"
#include "glm53_mmq.h"
#include "glm53_routed_f16.h"

namespace {

using Dequant = void (*)(const void*, float*, std::size_t);

struct TypeCase {
  const char* name;
  int type;
  int block_bytes;
  int block_values;
  Dequant dequant;
  int d_offset;     // FP16 super-block scale
  int dmin_offset;  // FP16 minimum scale, -1 when absent
};

const TypeCase kTypes[] = {
    {"Q8_0", 8, 34, 32, gufo::quant::DequantizeQ8_0, 0, -1},
    {"Q2_K", 10, 84, 256, gufo::quant::DequantizeQ2_K, 80, 82},
    {"Q3_K", 11, 110, 256, gufo::quant::DequantizeQ3_K, 108, -1},
    {"Q4_K", 12, 144, 256, gufo::quant::DequantizeQ4_K, 0, 2},
    {"Q5_K", 13, 176, 256, gufo::quant::DequantizeQ5_K, 0, 2},
    {"Q6_K", 14, 210, 256, gufo::quant::DequantizeQ6_K, 208, -1},
    {"IQ2_XS", 17, 74, 256, gufo::quant::DequantizeIQ2_XS, 0, -1},
    {"IQ3_XXS", 18, 98, 256, gufo::quant::DequantizeIQ3_XXS, 0, -1},
    {"IQ3_S", 21, 110, 256, gufo::quant::DequantizeIQ3_S, 0, -1},
    {"IQ4_XS", 23, 136, 256, gufo::quant::DequantizeIQ4_XS, 0, -1},
};

int g_failures = 0;

uint16_t RandomHalf(std::mt19937& rng) {
  // Normal FP16 scales in [2^-8, 2^-5) with a random sign.
  const auto exponent = static_cast<uint16_t>(7 + rng() % 3);
  return static_cast<uint16_t>((rng() & 1) << 15 | exponent << 10 |
                               (rng() & 0x3ff));
}

std::vector<uint8_t> RandomBlocks(const TypeCase& t, std::size_t blocks,
                                  std::mt19937& rng) {
  std::vector<uint8_t> data(blocks * t.block_bytes);
  for (auto& byte : data)
    byte = static_cast<uint8_t>(rng());
  for (std::size_t b = 0; b < blocks; ++b) {
    uint8_t* block = data.data() + b * t.block_bytes;
    const uint16_t d = RandomHalf(rng);
    std::memcpy(block + t.d_offset, &d, 2);
    if (t.dmin_offset >= 0) {
      const uint16_t dmin = RandomHalf(rng);
      std::memcpy(block + t.dmin_offset, &dmin, 2);
    }
  }
  return data;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, host.size() * sizeof(T)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

std::vector<float> Host(const float* device, std::size_t n) {
  std::vector<float> out(n);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(out.data(), device, n * sizeof(float), hipMemcpyDeviceToHost);
  return out;
}

double RelativeError(const std::vector<float>& got,
                     const std::vector<double>& want) {
  double num = 0;
  double den = 0;
  for (std::size_t i = 0; i < want.size(); ++i) {
    const double diff = static_cast<double>(got[i]) - want[i];
    num += diff * diff;
    den += want[i] * want[i];
  }
  return std::isfinite(num) ? std::sqrt(num / std::max(den, 1e-30)) : INFINITY;
}

// Row r of weight matrix `w` ([rows][k] blocks) dotted with x, in double.
double RowDot(const TypeCase& t, const uint8_t* w, int r, int k,
              const float* x) {
  std::vector<float> row(k);
  const std::size_t row_bytes =
      static_cast<std::size_t>(k / t.block_values) * t.block_bytes;
  t.dequant(w + r * row_bytes, row.data(), k);
  double sum = 0;
  for (int i = 0; i < k; ++i)
    sum += static_cast<double>(row[i]) * x[i];
  return sum;
}

// Activations like a transformer's: a common offset and a few outlier
// channels on top of the noise, when `skewed`.
std::vector<float> Activations(std::mt19937& rng, int n, int k, bool skewed) {
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x(static_cast<std::size_t>(n) * k);
  for (int i = 0; i < n * k; ++i) {
    const int c = i % k;
    x[i] = dist(rng);
    if (skewed)
      x[i] += 0.75F + (c % 97 == 5 ? 30.0F * dist(rng) : 0.0F);
  }
  return x;
}

void CheckDense(const TypeCase& t, std::mt19937& rng, int N,
                bool skewed = false) {
  constexpr int M = 96, K = 1024;
  const auto w =
      RandomBlocks(t, static_cast<std::size_t>(M) * K / t.block_values, rng);
  const std::vector<float> x = Activations(rng, N, K, skewed);
  std::vector<double> want(N * M);
  for (int n = 0; n < N; ++n) {
    for (int r = 0; r < M; ++r) {
      want[n * M + r] = RowDot(t, w.data(), r, K, x.data() + n * K);
    }
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  float* dy = nullptr;
  (void)hipMalloc(&dy, want.size() * sizeof(float));
  const int status =
      N <= 8 ? glm53_mmq_dense_vec_typed(t.type, dw, dx, dy, M, N, K, nullptr)
             : glm53_mmq_dense_typed(t.type, dw, dx, dy, M, N, K, nullptr);
  const double error =
      status == 0 ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  const bool ok = error < 2e-2;
  std::printf("%s %-8s dense  N=%-3d%s rel_err=%.2e\n", ok ? "PASS" : "FAIL",
              t.name, N, skewed ? " skewed" : "", error);
  if (!ok)
    ++g_failures;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
}

// glm53_dense_f16 (FP16 matrix cores) for Q8_0, Q5_K and Q6_K: one full
// 128-token tile plus a remainder, and two groups.
void CheckDenseF16(const TypeCase& t, std::mt19937& rng, int N, int groups) {
  constexpr int M = 256, K = 512;
  const auto w = RandomBlocks(
      t, static_cast<std::size_t>(groups) * M * K / t.block_values, rng);
  const std::vector<float> x = Activations(rng, N, groups * K, true);
  const std::size_t matrix_bytes =
      static_cast<std::size_t>(M) * K / t.block_values * t.block_bytes;
  std::vector<double> want(static_cast<std::size_t>(N) * groups * M);
  for (int n = 0; n < N; ++n) {
    for (int z = 0; z < groups; ++z) {
      for (int r = 0; r < M; ++r) {
        want[(static_cast<std::size_t>(n) * groups + z) * M + r] =
            RowDot(t, w.data() + z * matrix_bytes, r, K,
                   x.data() + (static_cast<std::size_t>(n) * groups + z) * K);
      }
    }
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  float* dy = nullptr;
  (void)hipMalloc(&dy, want.size() * sizeof(float));
  const int status =
      glm53_dense_f16(t.type, dw, dx, dy, M, N, K, groups, 0, nullptr);
  const double error =
      status == 0 ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  const bool ok = error < 2e-2;
  std::printf("%s %-8s f16    N=%-3d groups=%d rel_err=%.2e\n",
              ok ? "PASS" : "FAIL", t.name, N, groups, error);
  if (!ok)
    ++g_failures;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dy);
}

// glm53_routed_f16 through the device plan: the gate/up pair (clamped
// SwiGLU times the route weight) when `pair`, else one projection.
void CheckRoutedF16(const TypeCase& t, std::mt19937& rng, bool pair) {
  constexpr int kExperts = 7, kUsed = 3, M = 256, K = 512, kTokens = 40;
  constexpr float kLimit = 10.0F;
  const std::size_t expert_blocks =
      static_cast<std::size_t>(M) * K / t.block_values;
  const std::size_t expert_bytes = expert_blocks * t.block_bytes;
  const auto wg = RandomBlocks(t, kExperts * expert_blocks, rng);
  const auto wu = RandomBlocks(t, kExperts * expert_blocks, rng);
  const std::vector<float> x = Activations(rng, kTokens, K, true);
  std::vector<int32_t> ids(kTokens * kUsed);
  std::vector<float> route(kTokens * kUsed);
  std::uniform_real_distribution<float> unit(0.1F, 1.0F);
  for (int tok = 0; tok < kTokens; ++tok) {
    for (int s = 0; s < kUsed; ++s) {
      ids[tok * kUsed + s] = (tok * 5 + 2 * s) % kExperts;
      route[tok * kUsed + s] = unit(rng);
    }
  }
  std::vector<double> want(static_cast<std::size_t>(kTokens) * kUsed * M);
  for (int slot = 0; slot < kTokens * kUsed; ++slot) {
    const float* xt = x.data() + (slot / kUsed) * K;
    const std::size_t off = ids[slot] * expert_bytes;
    for (int r = 0; r < M; ++r) {
      const double g = RowDot(t, wg.data() + off, r, K, xt);
      double v = g;
      if (pair) {
        const double u = RowDot(t, wu.data() + off, r, K, xt);
        const double gc = std::min(g, static_cast<double>(kLimit));
        const double uc = std::clamp(u, -static_cast<double>(kLimit),
                                     static_cast<double>(kLimit));
        v = route[slot] * gc / (1.0 + std::exp(-gc)) * uc;
      }
      want[static_cast<std::size_t>(slot) * M + r] = v;
    }
  }
  const uint32_t slots = kTokens * kUsed;
  const uint32_t cap = slots / 64 + kExperts;
  auto* dwg = Device(wg);
  auto* dwu = Device(wu);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  auto* droute = Device(route);
  uint16_t* xh = nullptr;
  int32_t *rows = nullptr, *bounds = nullptr, *tiles = nullptr;
  float* dy = nullptr;
  (void)hipMalloc(&xh, x.size() * sizeof(uint16_t));
  (void)hipMalloc(&rows, slots * sizeof(int32_t));
  (void)hipMalloc(&bounds, (kExperts + 1) * sizeof(int32_t));
  (void)hipMalloc(&tiles, cap * sizeof(int32_t));
  (void)hipMalloc(&dy, want.size() * sizeof(float));
  int status = glm53_to_half(dx, xh, x.size(), nullptr);
  status = status != 0 ? status
                       : glm53_routed_plan_device(dids, slots, kExperts, rows,
                                                  bounds, tiles, nullptr);
  status = status != 0 ? status
                       : glm53_routed_f16(t.type, dwg, pair ? dwu : nullptr,
                                          expert_bytes, xh, kUsed, rows, bounds,
                                          tiles, cap, droute, kLimit, dy, 0, M,
                                          K, nullptr, nullptr, nullptr);
  const double error =
      status == 0 ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  const bool ok = error < 2e-2;
  std::printf("%s %-8s routed f16 %s rel_err=%.2e\n", ok ? "PASS" : "FAIL",
              t.name, pair ? "pair  " : "single", error);
  if (!ok)
    ++g_failures;
  for (void* p : {static_cast<void*>(dwg), static_cast<void*>(dwu),
                  static_cast<void*>(dx), static_cast<void*>(dids),
                  static_cast<void*>(droute), static_cast<void*>(xh),
                  static_cast<void*>(rows), static_cast<void*>(bounds),
                  static_cast<void*>(tiles), static_cast<void*>(dy)}) {
    (void)hipFree(p);
  }
}

void CheckRouted(const TypeCase& t, std::mt19937& rng, int kTokens) {
  constexpr int kExperts = 7, kUsed = 3, M = 64, K = 512;
  const std::size_t expert_blocks =
      static_cast<std::size_t>(M) * K / t.block_values;
  const auto w = RandomBlocks(t, kExperts * expert_blocks, rng);
  std::uniform_real_distribution<float> dist(-1.0F, 1.0F);
  std::vector<float> x(kTokens * K);
  for (auto& v : x)
    v = dist(rng);
  std::vector<int32_t> ids(kTokens * kUsed);
  for (int tok = 0; tok < kTokens; ++tok) {  // distinct experts per token
    for (int s = 0; s < kUsed; ++s)
      ids[tok * kUsed + s] = (tok + 2 * s) % kExperts;
  }
  std::vector<double> want(kTokens * kUsed * M);
  for (int tok = 0; tok < kTokens; ++tok) {
    for (int s = 0; s < kUsed; ++s) {
      const uint8_t* we =
          w.data() + ids[tok * kUsed + s] * expert_blocks * t.block_bytes;
      for (int r = 0; r < M; ++r) {
        want[(tok * kUsed + s) * M + r] =
            RowDot(t, we, r, K, x.data() + tok * K);
      }
    }
  }
  auto* dw = Device(w);
  auto* dx = Device(x);
  auto* dids = Device(ids);
  float* dy = nullptr;
  (void)hipMalloc(&dy, want.size() * sizeof(float));
  const int status =
      kTokens <= 2 ? glm53_mmq_moe_vec_typed(t.type, dw, dx, dids, dy, M, K,
                                             kTokens, kExperts, kUsed, nullptr)
                   : glm53_mmq_moe_typed(t.type, dw, dx, dids, dy, M, K,
                                         kTokens, kExperts, kUsed, nullptr);
  const double error =
      status == 0 ? RelativeError(Host(dy, want.size()), want) : INFINITY;
  const bool ok = error < 2e-2;
  std::printf("%s %-8s routed T=%-3d rel_err=%.2e\n", ok ? "PASS" : "FAIL",
              t.name, kTokens, error);
  if (!ok)
    ++g_failures;
  (void)hipFree(dw);
  (void)hipFree(dx);
  (void)hipFree(dids);
  (void)hipFree(dy);
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device: skipped\n");
    return 77;
  }
  if (glm53_mmq_init(0) != 0) {
    std::printf("glm53_mmq_init failed\n");
    return 1;
  }
  std::mt19937 rng(53);
  for (const auto& t : kTypes) {
    CheckDense(t, rng, 3);
    CheckDense(t, rng, 40);
    CheckDense(t, rng, 3, true);
    CheckDense(t, rng, 40, true);
    CheckRouted(t, rng, 2);
    CheckRouted(t, rng, 12);
    if (glm53_routed_f16_pair_type(t.type))
      CheckRoutedF16(t, rng, true);
    if (glm53_routed_f16_single_type(t.type))
      CheckRoutedF16(t, rng, false);
    if (t.type == 8 || t.type == 13 || t.type == 14) {
      CheckDenseF16(t, rng, 130, 1);
      CheckDenseF16(t, rng, 40, 2);
    }
  }
  if (g_failures != 0) {
    std::printf("%d failures\n", g_failures);
    return 1;
  }
  std::printf("glm53flash mmvq: all types passed\n");
  return 0;
}
