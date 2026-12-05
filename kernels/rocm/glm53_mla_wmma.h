#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_MLA_WMMA_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_MLA_WMMA_H_

// Absorbed-MLA prefill attention on gfx1151 FP16 matrix cores (WMMA wave32).
// Handles both dense (all causal cells) and sparse (indexer-selected cells)
// regimes through the same cells / n_cells table.

#include <hip/hip_runtime_api.h>

#include <cstdint>

extern "C" {

// Absorbed-MLA attention over `n` queries (64 heads x 512 latent):
//   q         [n][64][512] FP32
//   cache_f16 [*][512]     FP16 (uint16_t)
//   cells     [n][max_cells] int32
//   n_cells   [n]          uint32
//   out       [n][64][512] FP32
// Returns 0 on success, nonzero on unsupported shape or launch error.
int glm53_mla_attn_wmma(const float* q, const uint16_t* cache_f16,
                        const int32_t* cells, const uint32_t* n_cells,
                        uint32_t max_cells, float scale, float* out,
                        uint32_t heads, uint32_t n, hipStream_t stream);

// 2-query-per-workgroup dense causal absorbed-MLA prefill attention:
// valid when every query attends to contiguous cells [0, n_cells[t]).
int glm53_mla_attn_wmma_causal(const float* q, const uint16_t* cache_f16,
                               const uint32_t* n_cells, float scale, float* out,
                               uint32_t heads, uint32_t n, hipStream_t stream);

// Split-K WMMA MLA attention for small batches (decode and verify, n <= 8):
// splits each query's attended cells across `splits` workgroups so all CUs stay
// busy while reading the FP16 latent cache once across all 64 heads.
// `scratch` must hold at least glm53_mla_attn_wmma_splitk_scratch_floats(n,
// splits) floats.
uint64_t glm53_mla_attn_wmma_splitk_scratch_floats(uint32_t n, uint32_t splits);

int glm53_mla_attn_wmma_splitk(const float* q, const uint16_t* cache_f16,
                               const int32_t* cells, const uint32_t* n_cells,
                               uint32_t max_cells, float scale, float* out,
                               float* scratch, uint32_t heads, uint32_t n,
                               uint32_t splits, hipStream_t stream);

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_MLA_WMMA_H_
