#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_ROUTED_F16_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_ROUTED_F16_H_

// Batched routed experts on the FP16 matrix cores, ported from
// ds41-gufo-extension. Every entry point launches on `stream`.

#include <hip/hip_runtime_api.h>

#include <cstdint>

extern "C" {

// Routed projections (IQ1_S, IQ1_M, IQ2_XXS, IQ2_XS, IQ2_S, IQ3_XXS, IQ4_XS;
// Q2_K and Q6_K without w_up) with FP16 activations x. rows lists the slots
// grouped by expert, expert e owning rows[bounds[e] .. bounds[e + 1]), and
// tiles[0:n_tiles] names 64 of them each as expert | index << 16 (negative
// entries are skipped). A slot s reads x row s / x_div. With w_up,
// y[s, r] = route_w[s] * silu(min(gate, limit)) * clamp(up, +-limit), FP16 if
// y_half, else FP32; without it, y (FP32) [s, r] = (W x)[r]. Non-finite
// products read as 0. Returns 1 for other types or k not a multiple of 256.
int glm53_routed_f16(int type, const void* w, const void* w_up,
                     uint64_t expert_bytes, const uint16_t* x, uint32_t x_div,
                     const int32_t* rows, const int32_t* bounds,
                     const int32_t* tiles, uint32_t n_tiles,
                     const float* route_w, float limit, void* y, int y_half,
                     uint32_t m, uint32_t k, const void* const* w_table,
                     const void* const* w_up_table, hipStream_t stream);

// y[0:n] = x[0:n] rounded to FP16 (bits).
int glm53_to_half(const float* x, uint16_t* y, uint64_t n, hipStream_t stream);

// Host side: rows[slots], bounds[n_experts + 1] and tiles (at most
// slots / 64 + n_experts entries) from the slot experts ids[slots]; negative
// ids are skipped. Returns the tile count.
uint32_t glm53_routed_plan(const int32_t* ids, uint32_t slots,
                           uint32_t n_experts, int32_t* rows, int32_t* bounds,
                           int32_t* tiles);

// The same plan on the device (1..512 experts): tiles has
// slots / 64 + n_experts entries, unused ones set to -1.
int glm53_routed_plan_device(const int32_t* ids, uint32_t slots,
                             uint32_t n_experts, int32_t* rows, int32_t* bounds,
                             int32_t* tiles, hipStream_t stream);

// Whether glm53_routed_f16 takes `type` as a gate/up pair, and as a single
// (down) projection.
inline bool glm53_routed_f16_pair_type(int type) {
  return type == 16 || type == 17 || type == 18 || type == 19 || type == 21 ||
         type == 22 || type == 23 || type == 29;
}
inline bool glm53_routed_f16_single_type(int type) {
  return glm53_routed_f16_pair_type(type) || type == 10 || type == 14;
}

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_ROUTED_F16_H_
