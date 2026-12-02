#ifndef GLM53_GEMV_H_
#define GLM53_GEMV_H_

#include <hip/hip_runtime.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

// Small-batch (n <= 16) quantized GEMVs with FP32 activations, ported from
// ds41-gufo-extension (`ds41_gemv.hip.cpp` and `ds41_expert_gemv.hip.cpp`).
// Every token sees the arithmetic of a single-token launch.

#define GLM53_GEMV_MAX_TOKENS 16

// Dense Q8_0 (8), Q4_K (12), Q5_K (13), Q6_K (14). Returns 1 for other types
// or k % 256 != 0.
int glm53_gemv(int type, const void* w, const float* x, float* y, uint32_t m,
               uint32_t k, uint32_t rows_per_x, int slices, uint32_t n,
               uint64_t x_stride, uint32_t y_stride, hipStream_t stream);

// Two dense matrices of the same type and width k over one x in one launch.
int glm53_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                    const void* w2, float* y2, uint32_t m2, const float* x,
                    uint32_t k, int slices, uint32_t n, hipStream_t stream);

// Gate and up dense matrices of the same type and shape over one x, fused with
// clamped SwiGLU: y = silu(min(gate x, limit)) * clamp(up x, +-limit).
int glm53_gemv_swiglu(int type, const void* gate, const void* up,
                      const float* x, float* y, uint32_t m, uint32_t k,
                      float limit, int slices, uint32_t n, hipStream_t stream);

// Routed-expert GEMV for Q2_K (10), Q4_K (12), IQ2_XXS (16), IQ2_XS (17),
// IQ3_XXS (18), IQ1_S (19), IQ2_S (22), IQ1_M (29). Returns 1 for other types.
int glm53_gemv_experts(int type, const void* w, uint64_t expert_bytes,
                       const int32_t* ids, uint32_t slots, const float* x,
                       uint32_t x_slot, uint32_t slots_per_x, float* y,
                       uint32_t m, uint32_t k, const void* const* w_table,
                       int zero_dropped, hipStream_t stream);

// Routed-expert fused gate + up + clamped SwiGLU (optionally scaled by
// route_w[s]).
int glm53_gemv_experts_swiglu(int type, const void* gate, const void* up,
                              uint64_t expert_bytes, const int32_t* ids,
                              uint32_t slots, const float* x, uint32_t x_slot,
                              uint32_t slots_per_x, const float* route_w,
                              float limit, float* y, uint32_t m, uint32_t k,
                              const void* const* w_table,
                              const void* const* w_up_table, int zero_dropped,
                              hipStream_t stream);

#define GLM53_EXPERT_PLAN_SLOTS 128
#define GLM53_EXPERT_PLAN_COLS 16
#define GLM53_EXPERT_PLAN_INTS(slots) \
  (1 + (slots) * (3 + GLM53_EXPERT_PLAN_COLS))

int glm53_expert_plan(const int32_t* ids, uint32_t slots, int32_t* plan,
                      hipStream_t stream);

int glm53_gemv_experts_grouped(
    int type, const void* w, const void* w_up, const float* route_w,
    float limit, uint64_t expert_bytes, const int32_t* plan, uint32_t slots,
    uint32_t cols, const float* x, uint32_t x_slot, uint32_t slots_per_x,
    float* y, uint32_t m, uint32_t k, const void* const* w_table,
    const void* const* w_up_table, int zero_dropped, hipStream_t stream);

#ifdef __cplusplus
}
#endif

#endif  // GLM53_GEMV_H_
