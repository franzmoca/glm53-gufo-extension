// Tests glm53_mla_attn_wmma against the FP32 reference glm53_mla_attn across
// dense, sparse, and partial-tile shapes, and optionally benchmarks it when
// GLM53_MLA_BENCH=1 is set.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "glm53_dense_f16.h"
#include "glm53_mla_wmma.h"
#include "glm53_ops.h"
#include "glm53_routed_f16.h"

namespace {

constexpr uint32_t kHeads = 64;
constexpr uint32_t kLatent = 512;

bool CheckCase(uint32_t n, uint32_t cache_rows, uint32_t max_cells,
               const std::vector<uint32_t>& h_ncells,
               const std::vector<int32_t>& h_cells, float scale,
               float max_rel_tol, uint32_t splits = 0) {
  std::mt19937 rng(42 + n * 13 + max_cells);
  std::normal_distribution<float> dist(0.0F, 0.25F);

  std::vector<float> h_q(static_cast<size_t>(n) * kHeads * kLatent);
  std::vector<float> h_cache(static_cast<size_t>(cache_rows) * kLatent);
  for (float& v : h_q)
    v = dist(rng);
  for (float& v : h_cache)
    v = dist(rng);

  float *d_q = nullptr, *d_cache = nullptr, *d_scores = nullptr;
  float *d_out_ref = nullptr, *d_out_wmma = nullptr;
  uint16_t* d_cache_f16 = nullptr;
  int32_t* d_cells = nullptr;
  uint32_t* d_ncells = nullptr;

  hipStream_t stream = nullptr;
  if (hipStreamCreate(&stream) != hipSuccess)
    return false;

  const size_t q_bytes = h_q.size() * sizeof(float);
  const size_t c_bytes = h_cache.size() * sizeof(float);
  const size_t o_bytes = q_bytes;
  (void)hipMalloc(&d_q, q_bytes);
  (void)hipMalloc(&d_cache, c_bytes);
  (void)hipMalloc(&d_cache_f16, h_cache.size() * sizeof(uint16_t));
  (void)hipMalloc(&d_cells, h_cells.size() * sizeof(int32_t));
  (void)hipMalloc(&d_ncells, h_ncells.size() * sizeof(uint32_t));
  const size_t scores_floats = std::max<size_t>(
      static_cast<size_t>(n) * kHeads * max_cells,
      splits > 0 ? static_cast<size_t>(
                       glm53_mla_attn_wmma_splitk_scratch_floats(n, splits))
                 : 0);
  (void)hipMalloc(&d_scores, scores_floats * sizeof(float));
  (void)hipMalloc(&d_out_ref, o_bytes);
  (void)hipMalloc(&d_out_wmma, o_bytes);

  (void)hipMemcpy(d_q, h_q.data(), q_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_cache, h_cache.data(), c_bytes, hipMemcpyHostToDevice);
  (void)hipMemcpy(d_cells, h_cells.data(), h_cells.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_ncells, h_ncells.data(), h_ncells.size() * sizeof(uint32_t),
                  hipMemcpyHostToDevice);
  (void)glm53_to_half(d_cache, d_cache_f16, h_cache.size(), stream);

  // Reference: n == 1 path per query or tiled FP32 path.
  int rc = glm53_mla_attn(d_q, d_cache, d_cells, d_ncells, max_cells, scale,
                          d_scores, d_out_ref, kHeads, n, stream);
  int rc2 =
      splits > 0
          ? glm53_mla_attn_wmma_splitk(d_q, d_cache_f16, d_cells, d_ncells,
                                       max_cells, scale, d_out_wmma, d_scores,
                                       kHeads, n, splits, stream)
          : glm53_mla_attn_wmma(d_q, d_cache_f16, d_cells, d_ncells, max_cells,
                                scale, d_out_wmma, kHeads, n, stream);
  (void)hipStreamSynchronize(stream);

  std::vector<float> ref(h_q.size()), got(h_q.size());
  (void)hipMemcpy(ref.data(), d_out_ref, o_bytes, hipMemcpyDeviceToHost);
  (void)hipMemcpy(got.data(), d_out_wmma, o_bytes, hipMemcpyDeviceToHost);

  double diff_sq = 0.0, ref_sq = 0.0;
  float max_abs = 0.0F;
  for (size_t i = 0; i < ref.size(); ++i) {
    const float d = std::fabs(ref[i] - got[i]);
    max_abs = std::max(max_abs, d);
    diff_sq += static_cast<double>(d) * d;
    ref_sq += static_cast<double>(ref[i]) * ref[i];
  }
  const float rel =
      ref_sq > 0.0 ? static_cast<float>(std::sqrt(diff_sq / ref_sq)) : 0.0F;
  std::printf("n=%u cache=%u max_cells=%u: rel=%.3e max_abs=%.3e\n", n,
              cache_rows, max_cells, rel, max_abs);

  (void)hipFree(d_q);
  (void)hipFree(d_cache);
  (void)hipFree(d_cache_f16);
  (void)hipFree(d_cells);
  (void)hipFree(d_ncells);
  (void)hipFree(d_scores);
  (void)hipFree(d_out_ref);
  (void)hipFree(d_out_wmma);
  (void)hipStreamDestroy(stream);

  return rc == 0 && rc2 == 0 && std::isfinite(rel) && rel <= max_rel_tol;
}

void Bench() {
  const uint32_t n = 2048;
  const uint32_t cache_rows = 16384;
  const uint32_t max_cells = 2052;
  std::mt19937 rng(7);
  std::normal_distribution<float> dist(0.0F, 0.25F);
  std::vector<float> h_q(static_cast<size_t>(n) * kHeads * kLatent);
  std::vector<float> h_cache(static_cast<size_t>(cache_rows) * kLatent);
  for (float& v : h_q)
    v = dist(rng);
  for (float& v : h_cache)
    v = dist(rng);

  std::vector<uint32_t> h_ncells(n, 2048);
  std::vector<int32_t> h_cells(static_cast<size_t>(n) * max_cells, 0);
  for (uint32_t t = 0; t < n; ++t) {
    for (uint32_t c = 0; c < 2048; ++c) {
      h_cells[static_cast<size_t>(t) * max_cells + c] =
          static_cast<int32_t>((t * 7 + c * 5) % cache_rows);
    }
  }

  float *d_q = nullptr, *d_cache = nullptr, *d_out = nullptr;
  uint16_t* d_cache_f16 = nullptr;
  int32_t* d_cells = nullptr;
  uint32_t* d_ncells = nullptr;
  hipStream_t stream = nullptr;
  (void)hipStreamCreate(&stream);
  (void)hipMalloc(&d_q, h_q.size() * sizeof(float));
  (void)hipMalloc(&d_cache, h_cache.size() * sizeof(float));
  (void)hipMalloc(&d_cache_f16, h_cache.size() * sizeof(uint16_t));
  (void)hipMalloc(&d_cells, h_cells.size() * sizeof(int32_t));
  (void)hipMalloc(&d_ncells, h_ncells.size() * sizeof(uint32_t));
  (void)hipMalloc(&d_out, h_q.size() * sizeof(float));
  (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_cache, h_cache.data(), h_cache.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_cells, h_cells.data(), h_cells.size() * sizeof(int32_t),
                  hipMemcpyHostToDevice);
  (void)hipMemcpy(d_ncells, h_ncells.data(), h_ncells.size() * sizeof(uint32_t),
                  hipMemcpyHostToDevice);
  (void)glm53_to_half(d_cache, d_cache_f16, h_cache.size(), stream);
  (void)hipStreamSynchronize(stream);

  const float scale = 1.0F / std::sqrt(256.0F);
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);

  auto time_fn = [&](const char* name, auto fn) {
    fn();
    (void)hipStreamSynchronize(stream);
    (void)hipEventRecord(e0, stream);
    for (int i = 0; i < 5; ++i)
      fn();
    (void)hipEventRecord(e1, stream);
    (void)hipEventSynchronize(e1);
    float ms = 0.0F;
    (void)hipEventElapsedTime(&ms, e0, e1);
    std::printf("BENCH %s (n=%u, cells=2048): %.3f ms\n", name, n, ms / 5.0F);
  };

  time_fn("MlaAttnTiled (FP32 SIMD)", [&]() {
    (void)glm53_mla_attn(d_q, d_cache, d_cells, d_ncells, max_cells, scale,
                         nullptr, d_out, kHeads, n, stream);
  });
  time_fn("MlaAttnWmma (FP16 WMMA)", [&]() {
    (void)glm53_mla_attn_wmma(d_q, d_cache_f16, d_cells, d_ncells, max_cells,
                              scale, d_out, kHeads, n, stream);
  });

  (void)hipEventDestroy(e0);
  (void)hipEventDestroy(e1);
  (void)hipFree(d_q);
  (void)hipFree(d_cache);
  (void)hipFree(d_cache_f16);
  (void)hipFree(d_cells);
  (void)hipFree(d_ncells);
  (void)hipFree(d_out);
  (void)hipStreamDestroy(stream);
}

}  // namespace

int main() {
  const float scale = 1.0F / std::sqrt(256.0F);
  bool ok = true;

  // Case 1: n=1, small partial tile (nv = 7).
  ok = ok && CheckCase(1, 16, 16, {7},
                       {0, 2, 4, 6, 8, 10, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                       scale, 2e-3F);

  // Case 2: mixed partial and exact tiles (nv = 1, 16, 17, 33, 64, 100).
  {
    const std::vector<uint32_t> ncells = {1, 16, 17, 33, 64, 100};
    const uint32_t max_c = 128;
    std::vector<int32_t> cells(ncells.size() * max_c, 0);
    for (size_t t = 0; t < ncells.size(); ++t) {
      for (uint32_t c = 0; c < ncells[t]; ++c)
        cells[t * max_c + c] = static_cast<int32_t>((c * 3 + t) % 200);
    }
    ok = ok && CheckCase(static_cast<uint32_t>(ncells.size()), 200, max_c,
                         ncells, cells, scale, 2e-3F);
  }

  // Case 3: sparse 2051 cells (512 pools * 4 + 3 tail).
  {
    const uint32_t n = 32;
    const uint32_t max_c = 2052;
    std::vector<uint32_t> ncells(n);
    std::vector<int32_t> cells(static_cast<size_t>(n) * max_c, 0);
    for (uint32_t t = 0; t < n; ++t) {
      ncells[t] = 2048 + (t % 4);
      for (uint32_t c = 0; c < ncells[t]; ++c)
        cells[static_cast<size_t>(t) * max_c + c] =
            static_cast<int32_t>((t * 17 + c * 3) % 4096);
    }
    ok = ok && CheckCase(n, 4096, max_c, ncells, cells, scale, 2e-3F);
  }

  // Case 4: split-K decode (n=1, nv=7 and nv=2051) and verify (n=3, nv=2051).
  ok = ok && CheckCase(1, 16, 16, {7},
                       {0, 2, 4, 6, 8, 10, 12, 0, 0, 0, 0, 0, 0, 0, 0, 0},
                       scale, 2e-3F, 16);
  {
    const uint32_t max_c = 2052;
    std::vector<int32_t> cells(3 * max_c, 0);
    for (uint32_t t = 0; t < 3; ++t) {
      for (uint32_t c = 0; c < 2051; ++c)
        cells[static_cast<size_t>(t) * max_c + c] =
            static_cast<int32_t>((t * 17 + c * 3) % 4096);
    }
    ok = ok &&
         CheckCase(1, 4096, max_c, {2051},
                   std::vector<int32_t>(cells.begin(), cells.begin() + max_c),
                   scale, 2e-3F, 16);
    ok = ok &&
         CheckCase(3, 4096, max_c, {2048, 2050, 2051}, cells, scale, 2e-3F, 16);
  }

  // Case 5: 2-query-per-WG dense causal prefill (odd n=19, includes nv=0 and
  // boundary tiles) matched against 1-query glm53_mla_attn_wmma.
  {
    const uint32_t n = 19;
    const uint32_t cache_rows = 64;
    const uint32_t max_c = 64;
    std::vector<uint32_t> ncells(n);
    std::vector<int32_t> cells(static_cast<size_t>(n) * max_c, 0);
    for (uint32_t t = 0; t < n; ++t) {
      ncells[t] = t < 2 ? 0U : (t * 3U) % cache_rows + 1U;
      for (uint32_t c = 0; c < ncells[t]; ++c)
        cells[static_cast<size_t>(t) * max_c + c] = static_cast<int32_t>(c);
    }
    std::mt19937 rng(99);
    std::normal_distribution<float> dist(0.0F, 0.25F);
    std::vector<float> h_q(static_cast<size_t>(n) * kHeads * kLatent);
    std::vector<float> h_cache(static_cast<size_t>(cache_rows) * kLatent);
    for (float& v : h_q)
      v = dist(rng);
    for (float& v : h_cache)
      v = dist(rng);
    float *d_q = nullptr, *d_cache = nullptr, *d_out1 = nullptr,
          *d_out2 = nullptr;
    uint16_t* d_cache_f16 = nullptr;
    int32_t* d_cells = nullptr;
    uint32_t* d_ncells = nullptr;
    hipStream_t stream = nullptr;
    (void)hipStreamCreate(&stream);
    (void)hipMalloc(&d_q, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_cache, h_cache.size() * sizeof(float));
    (void)hipMalloc(&d_cache_f16, h_cache.size() * sizeof(uint16_t));
    (void)hipMalloc(&d_cells, cells.size() * sizeof(int32_t));
    (void)hipMalloc(&d_ncells, ncells.size() * sizeof(uint32_t));
    (void)hipMalloc(&d_out1, h_q.size() * sizeof(float));
    (void)hipMalloc(&d_out2, h_q.size() * sizeof(float));
    (void)hipMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cache, h_cache.data(), h_cache.size() * sizeof(float),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(d_cells, cells.data(), cells.size() * sizeof(int32_t),
                    hipMemcpyHostToDevice);
    (void)hipMemcpy(d_ncells, ncells.data(), ncells.size() * sizeof(uint32_t),
                    hipMemcpyHostToDevice);
    (void)glm53_to_half(d_cache, d_cache_f16, h_cache.size(), stream);
    const int rc1 =
        glm53_mla_attn_wmma(d_q, d_cache_f16, d_cells, d_ncells, max_c, scale,
                            d_out1, kHeads, n, stream);
    const int rc2 = glm53_mla_attn_wmma_causal(
        d_q, d_cache_f16, d_ncells, scale, d_out2, kHeads, n, stream);
    (void)hipStreamSynchronize(stream);
    std::vector<float> o1(h_q.size()), o2(h_q.size());
    (void)hipMemcpy(o1.data(), d_out1, o1.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    (void)hipMemcpy(o2.data(), d_out2, o2.size() * sizeof(float),
                    hipMemcpyDeviceToHost);
    float max_abs = 0.0F;
    for (size_t i = 0; i < o1.size(); ++i)
      max_abs = std::max(max_abs, std::fabs(o1[i] - o2[i]));
    std::fprintf(stderr, "mla_wmma causal2q n=%u: rc=(%d,%d) max_abs=%.6g\n", n,
                 rc1, rc2, max_abs);
    ok = ok && rc1 == 0 && rc2 == 0 && max_abs <= 1e-5F;
    (void)hipFree(d_q);
    (void)hipFree(d_cache);
    (void)hipFree(d_cache_f16);
    (void)hipFree(d_cells);
    (void)hipFree(d_ncells);
    (void)hipFree(d_out1);
    (void)hipFree(d_out2);
    (void)hipStreamDestroy(stream);
  }

  if (std::getenv("GLM53_MLA_BENCH") != nullptr)
    Bench();

  return ok ? 0 : 1;
}
