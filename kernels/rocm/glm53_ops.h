#ifndef GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_
#define GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_

// Kernels for GLM-5.3 Flash over `n` consecutive tokens (n = 1 in decode).
// Every entry point launches on `stream` and returns 0, or nonzero for an
// unsupported shape or a launch error. Activations are FP32 and token-major:
// a tensor described as [n][...] holds token i's values at row i.

#include <hip/hip_runtime_api.h>

#include <cstdint>

extern "C" {

// Pre-initializes hipBLAS handle so the first prefill does not pay creation
// overhead. Safe to call multiple times.
int glm53_ops_init(void);

// out = x / sqrt(mean(x^2) + eps) * w (w may be null), per row of `dim`.
int glm53_rmsnorm(const float* x, const float* w, float* out, uint32_t dim,
                  uint32_t rows, float eps, hipStream_t stream);

// out = (x - mean) / sqrt(var + eps) * w + b, per row of `dim`.
int glm53_layernorm(const float* x, const float* w, const float* b, float* out,
                    uint32_t dim, uint32_t rows, float eps, hipStream_t stream);

// out [n][M] = x [n][K] W[M, K]^T for F32 (type 0), Q8_0 (type 8), or BF16
// (type 30) weights: the small projections mmvq/MMQ do not take.
// n > 1 takes a tiled kernel (a different summation order than n == 1).
int glm53_matvec_small(int type, const void* W, const float* x, float* out,
                       uint32_t M, uint32_t K, uint32_t n, hipStream_t stream);

// Grouped BF16 matvec/GEMM: `groups` independent [M, K] BF16 weights over
// x [n][groups][K] -> out [n][groups][M].
int glm53_matvec_grouped_bf16(const void* W, const float* x, float* out,
                              uint32_t M, uint32_t K, uint32_t n,
                              uint32_t groups, hipStream_t stream);

// Fused 3-matrix BF16 matvec sharing input x (e.g. KDA ssm_f_a, ssm_g_a,
// ssm_beta in decode/verify). Bit-identical to three glm53_matvec_grouped_bf16
// calls.
int glm53_matvec_bf16_triple(const void* W0, float* out0, uint32_t M0,
                             const void* W1, float* out1, uint32_t M1,
                             const void* W2, float* out2, uint32_t M2,
                             const float* x, uint32_t K, uint32_t n,
                             hipStream_t stream);

// Fused 2-matrix BF16 matvec with separate inputs x0, x1 of the same (M, K)
// (e.g. KDA ssm_f_b and ssm_g_b in decode/verify).
int glm53_matvec_bf16_dual(const void* W0, const float* x0, float* out0,
                           const void* W1, const float* x1, float* out1,
                           uint32_t M, uint32_t K, uint32_t n,
                           hipStream_t stream);

// Narrow-M (M <= 32, K % 16 == 0) exact FP32 GEMM (32x32x16 double-buffered
// tile) for F32 weights (e.g. hc_*_fn, indexer.proj). When x_half != 0, x is
// FP16 (uint16_t*) unpacked to FP32 on load.
int glm53_gemm_f32_narrow(const float* W, const void* x, float* out, uint32_t M,
                          uint32_t K, uint32_t n, int x_half,
                          hipStream_t stream);

// Fused hc_pre + RMSNorm (and optional FP16 copy x_half when non-null):
// computes cur = sum_s pre[s] * h[s], then xn = rmsnorm(cur, norm_w, eps),
// and if x_half != nullptr also writes FP16(xn) to x_half.
// glm53_hc_coeffs then glm53_hc_pre_norm_half in one launch (E48).
int glm53_hc_coeffs_pre_norm_half(const float* mixes, const float* scale,
                                  const float* base, float* pre, float* post,
                                  float* comb, float hc_eps, uint32_t iters,
                                  const float* h, const float* norm_w,
                                  float* xn, uint16_t* x_half, uint32_t dim,
                                  uint32_t n, float eps, hipStream_t stream);
int glm53_hc_pre_norm_half(const float* h, const float* pre,
                           const float* norm_w, float* xn, uint16_t* x_half,
                           uint32_t dim, uint32_t n, float eps,
                           hipStream_t stream);

// Same as glm53_kda_out, writing FP16 directly into out_half.
int glm53_kda_out_half(const float* o, const float* gate, const float* w,
                       uint16_t* out_half, uint32_t rows, float eps,
                       hipStream_t stream);

// Same as glm53_swiglu, writing FP16 directly into out_half.
int glm53_swiglu_half(const float* gate, const float* up, uint16_t* out_half,
                      uint32_t count, float limit, hipStream_t stream);

// mHC coefficients from mixes [n][24]: pre [n][4], post [n][4] and the
// Sinkhorn-normalized comb [n][16] (comb[dst + 4 * src]).
int glm53_hc_coeffs(const float* mixes, const float* scale, const float* base,
                    float* pre, float* post, float* comb, float eps,
                    uint32_t iters, uint32_t n, hipStream_t stream);

// out [n][dim] = sum_s pre[s] * h[s] for h [n][4][dim].
int glm53_hc_pre(const float* h, const float* pre, float* out, uint32_t dim,
                 uint32_t n, hipStream_t stream);

// out [n][d][dim] = post[d] * x + sum_s comb[d + 4 s] * residual[s]; out may
// alias residual.
int glm53_hc_post(const float* x, const float* residual, const float* post,
                  const float* comb, float* out, uint32_t dim, uint32_t n,
                  hipStream_t stream);

// Fused hc_post + RMSNorm(out -> flat) for prefill/decode: writes both `out`
// [n][4][dim] and its unit-weight RMSNorm `flat` [n][4][dim]. When `flat_half`
// is non-null, writes FP16 into `flat_half` instead of FP32 `flat`.
int glm53_hc_post_norm(const float* x, const float* residual, const float* post,
                       const float* comb, float* out, float* flat, uint32_t dim,
                       uint32_t n, float eps, hipStream_t stream);
int glm53_hc_post_norm_half(const float* x, const float* residual,
                            const float* post, const float* comb, float* out,
                            uint16_t* flat_half, uint32_t dim, uint32_t n,
                            float eps, hipStream_t stream);

// out [n][dim] = mean over the 4 streams of h [n][4][dim].
int glm53_hc_mean(const float* h, float* out, uint32_t dim, uint32_t n,
                  hipStream_t stream);

// h [n][4][dim] = x [n][dim] for every stream.
int glm53_hc_init(const float* x, float* h, uint32_t dim, uint32_t n,
                  hipStream_t stream);

// Causal depthwise conv (kernel 4) then SiLU over x [n][channels], continuing
// from state [3][channels] (oldest first), which ends holding the last three
// inputs. w [channels][4].
int glm53_conv(const float* x, float* state, const float* w, float* out,
               uint32_t channels, uint32_t n, hipStream_t stream);

// Same as glm53_conv, saving the post-token state for tokens 0 .. n-2 into
// snaps [n - 1][3][channels] (used for speculative verify rollback).
int glm53_conv_snap(const float* x, float* state, float* snaps, const float* w,
                    float* out, uint32_t channels, uint32_t n,
                    hipStream_t stream);

// Fused Q/K/V causal depthwise conv (kernel 4) + SiLU in one launch, with
// optional snapshot saving into snaps [3][n - 1][3][channels] (stride
// `snap_stride` floats between Q, K, V snapshot regions) when `snaps !=
// nullptr`.
int glm53_conv_qkv(const float* q_in, const float* k_in, const float* v_in,
                   float* state, float* snaps, uint64_t snap_stride,
                   const float* wq, const float* wk, const float* wv,
                   float* q_out, float* k_out, float* v_out, uint32_t channels,
                   uint32_t n, hipStream_t stream);

// Fused KDA prep + recurrence (128x128 register-resident state with coalesced
// float4 stores) + per-head RMSNorm * sigmoid(g2) in one launch for decode and
// verify (n >= 1). When `snaps != nullptr`, saves post-token states for tokens
// 0 .. n-2 into snaps [n - 1][heads][128][128].
int glm53_kda_fused_decode(float* state, float* snaps, const float* q,
                           const float* k, const float* v, const float* f,
                           const float* dt_b, const float* a,
                           const float* beta_in, const float* g2,
                           const float* ssm_norm, float* out, uint32_t heads,
                           uint32_t n, float lower_bound, float rms_eps,
                           hipStream_t stream);

// Same as glm53_kda_fused_decode, saving post-token states 0 .. n-2 into
// independent per-slot snapshot buffers `snap_slots[0 .. n_snaps-1]` so
// rollback can pointer-swap without copying 136 MiB.
int glm53_kda_fused_decode_snaps(float* state, float* const* snap_slots,
                                 uint32_t n_snaps, const float* q,
                                 const float* k, const float* v, const float* f,
                                 const float* dt_b, const float* a,
                                 const float* beta_in, const float* g2,
                                 const float* ssm_norm, float* out,
                                 uint32_t heads, uint32_t n, float lower_bound,
                                 float rms_eps, hipStream_t stream);

// Single-launch rollback of all KDA state and conv buffers from snapshot
// `snap_idx`.
int glm53_kda_rollback(float* const* kda_dst, const float* const* kda_src,
                       uint64_t kda_floats, float* const* conv_dst,
                       const float* const* conv_src, uint64_t conv_1_floats,
                       uint64_t conv_snap_stride, uint32_t n_layers,
                       uint32_t snap_idx, hipStream_t stream);

// Device-side argmax (and optional top-1 softmax probability when
// `compute_prob` is nonzero) over `n` floats. Writes best index into `*out_idx`
// and top-1 probability into `*out_prob` (when non-null). `scratch` holds at
// least 256 floats + 256 int32_ts (512 uint32_ts).
// Draft screening head (E43): a 2-bit copy of a Q8_0 or Q6_K (GGML `type` 8 or
// 14) [M, K] output head w (glm53_screen_bytes bytes), its top
// glm53_screen_top() rows for x and their exact scores. scratch_y holds M
// floats.
uint32_t glm53_screen_top();
uint64_t glm53_screen_bytes(uint32_t M, uint32_t K);
int glm53_screen_quantize(int type, const void* w, void* screen, uint32_t M,
                          uint32_t K, hipStream_t stream);
int glm53_screen_head(int type, const void* screen, const void* w,
                      const float* x, float* scratch_y, int32_t* out_idx,
                      float* out_val, uint32_t M, uint32_t K,
                      hipStream_t stream);
// Batched draft screening head for `rows` (1..7) inputs [rows, K] and a Q8_0
// head: screens all rows in one pass over the 2-bit copy, reranks each row's
// top glm53_screen_top() with exact Q8_0 dots, and writes each row's top
// `topk` (<= glm53_screen_top()) largest (val, id), largest first (ties: lower
// id). scratch_x16: 16 * K FP16 values (32 * K bytes); scratch_y: rows * M
// floats; scratch_idx / scratch_val: rows * glm53_screen_top().
int glm53_screen_head_topk(const void* screen, const void* w_q8, const float* x,
                           uint32_t rows, void* scratch_x16, float* scratch_y,
                           int32_t* scratch_idx, float* scratch_val,
                           float* out_vals, int32_t* out_ids, uint32_t topk,
                           uint32_t M, uint32_t K, hipStream_t stream);
int glm53_draft_argmax(const float* logits, uint32_t n, int compute_prob,
                       void* scratch, int32_t* out_idx, float* out_prob,
                       hipStream_t stream);

// KDA inputs per token and head: L2-normalize q and k [n][heads][128]
// (eps 1e-6), the decay g = lower_bound * sigmoid(-(f + dt_b) * a[h]) and
// beta [n][heads] = sigmoid(beta).
int glm53_kda_prep(float* q, float* k, const float* f, const float* dt_b,
                   const float* a, float* g, float* beta, uint32_t heads,
                   uint32_t n, float lower_bound, hipStream_t stream);

// The KDA recurrence over n tokens in order: state [heads][128][128]
// (state[j][i] = S[i][j]), out [n][heads][128] scaled by 1/sqrt(128).
int glm53_kda_scan(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out,
                   uint32_t heads, uint32_t n, hipStream_t stream);

// Same as glm53_kda_scan, saving the post-token state for tokens 0 .. n-2 into
// snaps [n - 1][heads][128][128] (used for speculative verify rollback).
int glm53_kda_scan_snap(float* state, float* snaps, const float* q,
                        const float* k, const float* v, const float* g,
                        const float* beta, float* out, uint32_t heads,
                        uint32_t n, hipStream_t stream);

// glm53_kda_scan's recurrence in the chunked (WY) form, 16 tokens at a
// time: the same state and outputs up to rounding (tests/kda_chunk_test).
// Not used yet: on SIMD lanes it is slower than the scan (24.7 against
// 19.1 ms for 64 heads x 2048 tokens); the base for a matrix-core version.
int glm53_kda_chunk(float* state, const float* q, const float* k,
                    const float* v, const float* g, const float* beta,
                    float* out, uint32_t heads, uint32_t n, hipStream_t stream);

// out = rmsnorm(o, w[128]) * sigmoid(gate) per row of 128 (rows = n * heads).
int glm53_kda_out(const float* o, const float* gate, const float* w, float* out,
                  uint32_t rows, float eps, hipStream_t stream);

// Absorbed-MLA attention: query i (q [n][heads][512]) attends the cache rows
// cells[i][0 .. n_cells[i]) of cache [*][512]: out [n][heads][512] =
// softmax(scale q . c) c. scores is an [n][heads][max_cells] scratch, used
// for n == 1 only: chunks of 64 heads take a tiled online-softmax kernel.
int glm53_mla_attn(const float* q, const float* cache, const int32_t* cells,
                   const uint32_t* n_cells, uint32_t max_cells, float scale,
                   float* scores, float* out, uint32_t heads, uint32_t n,
                   hipStream_t stream);

// k-pool indexer. Pools pools [first, first + count) (pool p holds cells
// kpool*p ...) of the per-token keys [*][dim] and gate logits [*][dim]:
// pooled[p][c] = sum_j softmax_j(gate[j][c] + ape[j][c]) key[j][c].
int glm53_kpool_pool(const uint16_t* keys, const uint16_t* gates,
                     const float* ape, float* pooled, uint32_t first,
                     uint32_t count, uint32_t kpool, uint32_t dim,
                     hipStream_t stream);

// scores[i][p] = scale * sum_h relu(q[i][h] . pooled[p]) * w[i][h] for
// p < n_pool; q [n][heads][dim], w [n][heads], scores rows `stride` apart.
int glm53_kpool_scores(const float* q, const float* w, const float* pooled,
                       uint32_t n_pool, uint32_t heads, uint32_t dim,
                       float scale, float* scores, uint32_t stride, uint32_t n,
                       hipStream_t stream);

// The cells query i (at position pos0 + i) attends: every cell of its top
// `top` complete pools by scores[i] (all of them while they number <= top,
// scores then unread), then, if `tail`, the cells of its incomplete pool up
// to itself. cells [n][max_cells], n_cells [n].
int glm53_kpool_select(const float* scores, uint32_t stride, uint32_t pos0,
                       uint32_t top, uint32_t kpool, int tail, int32_t* cells,
                       uint32_t max_cells, uint32_t* n_cells, uint32_t n,
                       hipStream_t stream);

// Device-position (HIP-graph-safe) single-token MLA/indexer helpers:
// Writes normalized kv -> cache[*d_pos] (and cache_f16[*d_pos]),
// ik_norm -> idx_keys[*d_pos], ig -> idx_gates[*d_pos], and if (*d_pos + 1) %
// kpool == 0 pools the completed pool into idx_pooled.
int glm53_mla_cache_write_pos(const float* kv_norm, float* cache,
                              uint16_t* cache_f16, const float* ik_norm,
                              uint16_t* idx_keys, const float* ig,
                              uint16_t* idx_gates, const float* ape,
                              float* idx_pooled, const uint32_t* d_pos,
                              uint32_t lat, uint32_t ih, uint32_t kpool,
                              hipStream_t stream);

// Single-token k-pool scorer reading n_pool = (*d_pos + 1) / kpool on device.
// No-op when n_pool <= top.
int glm53_kpool_scores_pos(const float* q, const float* w, const float* pooled,
                           const uint32_t* d_pos, uint32_t kpool, uint32_t top,
                           uint32_t max_pools, uint32_t heads, uint32_t dim,
                           float scale, float* scores, uint32_t stride,
                           hipStream_t stream);

// Single-token k-pool selector reading pos = *d_pos on device.
int glm53_kpool_select_pos(const float* scores, uint32_t stride,
                           const uint32_t* d_pos, uint32_t top, uint32_t kpool,
                           int tail, int32_t* cells, uint32_t max_cells,
                           uint32_t* n_cells, hipStream_t stream);

// Sigmoid router per token: top-k of sigmoid(logits) + bias, weights the
// unbiased sigmoids, normalized to sum 1 if `norm`, times `scale`.
// logits [n][n_expert], ids and weights [n][k].
int glm53_moe_route(const float* logits, const float* bias, int32_t* ids,
                    float* weights, uint32_t n_expert, uint32_t k, int norm,
                    float scale, uint32_t n, hipStream_t stream);

// out = silu(min(gate, limit)) * clamp(up, -limit, limit) over `count`
// values; limit <= 1e-6 means no clamp.
int glm53_swiglu(const float* gate, const float* up, float* out, uint32_t count,
                 float limit, hipStream_t stream);

// out [n][dim] = shared + sum_s weights[s] * y[s] for y [n][k][dim],
// weights [n][k]; shared [n][dim] may be null.
int glm53_moe_combine(const float* y, const float* weights, const float* shared,
                      float* out, uint32_t k, uint32_t dim, uint32_t n,
                      hipStream_t stream);

// out[i] = a[i] + b[i] over `count` floats (out may alias a or b).
int glm53_add(const float* a, const float* b, float* out, uint32_t count,
              hipStream_t stream);

// MTP input prep: out [n][2 * dim] = [rmsnorm(e, enorm), rmsnorm(h, hnorm)].
int glm53_concat_norm(const float* e, const float* enorm, const float* h,
                      const float* hnorm, float* out, uint32_t dim, uint32_t n,
                      float eps, hipStream_t stream);

// DFly2 block cells: query q of n at positions a + q attends the frontier's
// selection (sel, *sel_n entries) then positions a .. a + q. cells
// [n][stride], n_cells [n].
int glm53_dfly_cells(const int32_t* sel, const uint32_t* sel_n, uint32_t a,
                     uint32_t n, int32_t* cells, uint32_t* n_cells,
                     uint32_t stride, hipStream_t stream);

// DFly2 attentive correction block read for one query of `heads` x `dim`
// absorbed latents q: ctx[h] += tanh(gates[h] + gate_bias[h][slot]) *
// softmax_with_sink(q[h].blocks[k] * scale + rel_bias[h][slot - k]) . blocks
// over k = 0 .. slot (slot < 16). Biases are [heads][bias_stride].
int glm53_dfly_block_attn(float* ctx, const float* q, const float* blocks,
                          const float* gates, const float* gate_bias,
                          const float* rel_bias, const float* sink,
                          uint32_t heads, uint32_t dim, uint32_t slot,
                          uint32_t bias_stride, float scale,
                          hipStream_t stream);

}  // extern "C"

#endif  // GLM53FLASH_KERNELS_ROCM_GLM53_OPS_H_
