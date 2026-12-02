#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_KDA_WMMA_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_KDA_WMMA_H_

// 64-token chunked KDA recurrence on gfx1151 FP16 matrix cores (WMMA wave32).
// Two-stage launch:
//   1. KdaIntraWmmaKernel: per-(chunk, head) chunk-local log2 cumsum of g,
//      64x64 Aqk (scaled) and Akk = (I + strict_tril(beta * K_g K_g^T))^-1.
//   2. KdaFusedHWmmaKernel: per-head fused state recurrence + output, keeping
//      the 128x128 FP32 state in registers across all chunks.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>

extern "C" {

// Scratch bytes required for glm53_kda_wmma(heads, n).
size_t glm53_kda_wmma_scratch_bytes(uint32_t heads, uint32_t n);

// Runs the KDA recurrence over `n` tokens in 64-token chunks:
//   state   [heads][128][128] FP32 (state[h][j][i] = S[i][j]), updated in place
//   q, k, v [n][heads][128]   FP32
//   g       [n][heads][128]   FP32 (per-token natural-log decay <= 0)
//   beta    [n][heads]        FP32
//   out     [n][heads][128]   FP32 (scaled by 1/sqrt(128))
//   scratch at least glm53_kda_wmma_scratch_bytes(heads, n) bytes
// Returns 0 on success, nonzero on error.
int glm53_kda_wmma(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out, void* scratch,
                   uint32_t heads, uint32_t n, hipStream_t stream);

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_KDA_WMMA_H_
