#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_

// Decode kernels for GLM-5.3 Flash. Every entry point launches on `stream`
// and returns 0, or nonzero for an unsupported shape or a launch error.
// Activations are FP32; `rows` counts tokens.

#include <hip/hip_runtime_api.h>

#include <cstdint>

extern "C" {

// out = x / sqrt(mean(x^2) + eps) * w (w may be null), per row of `dim`.
int glm53_rmsnorm(const float* x, const float* w, float* out, uint32_t dim,
                  uint32_t rows, float eps, hipStream_t stream);

// out = (x - mean) / sqrt(var + eps) * w + b, per row of `dim`.
int glm53_layernorm(const float* x, const float* w, const float* b, float* out,
                    uint32_t dim, uint32_t rows, float eps, hipStream_t stream);

// out[M] = W[M, K] x[K] for F32 (type 0) or Q8_0 (type 8) weights with K a
// multiple of 32. For the small projections the mmvq path does not take.
int glm53_matvec_small(int type, const void* W, const float* x, float* out,
                       uint32_t M, uint32_t K, hipStream_t stream);

// mHC coefficients from mixes[24]: pre[4], post[4] and the Sinkhorn
// normalized comb[16] (comb[dst + 4 * src]).
int glm53_hc_coeffs(const float* mixes, const float* scale, const float* base,
                    float* pre, float* post, float* comb, float eps,
                    uint32_t iters, hipStream_t stream);

// out[dim] = sum_s pre[s] * h[s, dim].
int glm53_hc_pre(const float* h, const float* pre, float* out, uint32_t dim,
                 hipStream_t stream);

// out[d, dim] = post[d] * x + sum_s comb[d + 4 s] * residual[s, dim].
// out may alias residual.
int glm53_hc_post(const float* x, const float* residual, const float* post,
                  const float* comb, float* out, uint32_t dim,
                  hipStream_t stream);

// out[dim] = mean over the 4 streams of h.
int glm53_hc_mean(const float* h, float* out, uint32_t dim, hipStream_t stream);

// h[s, dim] = x for every stream s.
int glm53_hc_init(const float* x, float* h, uint32_t dim, hipStream_t stream);

// Causal depthwise conv (kernel 4) over [state(3), x] then SiLU; the state
// shifts by one token. state [3][channels] oldest first, w [channels][4].
int glm53_conv_step(const float* x, float* state, const float* w, float* out,
                    uint32_t channels, hipStream_t stream);

// KDA inputs per head: L2-normalize q and k (eps 1e-6), the decay
// g = lower_bound * sigmoid(-(f + dt_b) * a[h]) and beta = sigmoid(beta).
int glm53_kda_prep(float* q, float* k, const float* f, const float* dt_b,
                   const float* a, float* g, float* beta, uint32_t heads,
                   float lower_bound, hipStream_t stream);

// One KDA recurrence step: state [heads][128][128] (state[j][i] = S[i][j]),
// out[heads][128] scaled by 1/sqrt(128).
int glm53_kda_step(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out,
                   uint32_t heads, hipStream_t stream);

// out = rmsnorm(o per head, w[128]) * sigmoid(gate).
int glm53_kda_out(const float* o, const float* gate, const float* w, float* out,
                  uint32_t heads, float eps, hipStream_t stream);

// Absorbed-MLA attention over the cache rows listed in cells[*n_cells]
// (device count): q [heads][512], cache [*][512], out [heads][512] =
// softmax(scale q . c) c. scores is a [heads][max_cells] scratch.
int glm53_mla_attn(const float* q, const float* cache, const int32_t* cells,
                   const uint32_t* n_cells, uint32_t max_cells, float scale,
                   float* scores, float* out, uint32_t heads,
                   hipStream_t stream);

// k-pool indexer. Pools pool `pool` (cells kpool*pool ...) of the per-token
// keys [*][dim] and gate logits [*][dim]: pooled[pool][c] = sum_j
// softmax_j(gate[j][c] + ape[j][c]) key[j][c].
int glm53_kpool_pool(const float* keys, const float* gates, const float* ape,
                     float* pooled, uint32_t pool, uint32_t kpool, uint32_t dim,
                     hipStream_t stream);

// scores[p] = scale * sum_h relu(q[h] . pooled[p]) * w[h] for p < n_pool.
int glm53_kpool_scores(const float* q, const float* w, const float* pooled,
                       uint32_t n_pool, uint32_t heads, uint32_t dim,
                       float scale, float* scores, hipStream_t stream);

// Writes the attended cells: every cell of the top `top` pools by score
// (all n_pool pools when n_pool <= top, scores then unread), then cells
// [tail_begin, tail_end). *n_cells receives the count.
int glm53_kpool_select(const float* scores, uint32_t n_pool, uint32_t top,
                       uint32_t kpool, uint32_t tail_begin, uint32_t tail_end,
                       int32_t* cells, uint32_t* n_cells, hipStream_t stream);

// Sigmoid router: top-k of sigmoid(logits) + bias, weights the unbiased
// sigmoids, normalized to sum 1 if `norm`, times `scale`.
int glm53_moe_route(const float* logits, const float* bias, int32_t* ids,
                    float* weights, uint32_t n_expert, uint32_t k, int norm,
                    float scale, hipStream_t stream);

// out = silu(min(gate, limit)) * clamp(up, -limit, limit); limit <= 0 means
// no clamp.
int glm53_swiglu(const float* gate, const float* up, float* out, uint32_t n,
                 float limit, hipStream_t stream);

// out[dim] = shared[dim] + sum_s weights[s] * y[s, dim].
int glm53_moe_combine(const float* y, const float* weights, const float* shared,
                      float* out, uint32_t k, uint32_t dim, hipStream_t stream);

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_
