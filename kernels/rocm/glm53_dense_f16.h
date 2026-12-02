#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_DENSE_F16_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_DENSE_F16_H_

// Batched dense projections (Q5_K, Q6_K, Q8_0) on the FP16 matrix cores,
// ported from ds41-gufo-extension: for each group z < groups,
// out[t, z m + r] = W_z[r] . x[t, z k : z k + k] over n tokens, W_z the
// z-th [m][k] matrix stored back to back; x rows hold groups * k floats,
// rounded to FP16 as they are staged, and out rows groups * m floats;
// non-finite outputs read as 0. With GLM53_DENSE_X_HALF in io the x rows are
// already FP16, with GLM53_DENSE_OUT_HALF out rows are FP16. Returns 1 for
// other types, m not a multiple of 256 or k not a multiple of 256.

#include <hip/hip_runtime_api.h>

#include <cstdint>

#define GLM53_DENSE_X_HALF 1u
#define GLM53_DENSE_OUT_HALF 2u

extern "C" {

int glm53_dense_f16(int type, const void* w, const void* x, void* out,
                    uint32_t m, uint32_t n, uint32_t k, uint32_t groups,
                    uint32_t io, hipStream_t stream);

// out1 = W1 x and out2 = W2 x in one launch (the same results as two calls):
// W1 [m1][k] and W2 [m2][k] of one type share the x rows.
int glm53_dense_f16_pair(int type, const void* w1, void* out1, uint32_t m1,
                         const void* w2, void* out2, uint32_t m2, const void* x,
                         uint32_t n, uint32_t k, uint32_t io,
                         hipStream_t stream);

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_DENSE_F16_H_
