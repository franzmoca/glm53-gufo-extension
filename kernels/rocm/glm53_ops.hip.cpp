// Correctness-first decode kernels for GLM-5.3 Flash; see glm53_ops.h.

#include "glm53_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlock = 256;
constexpr int kHc = 4;
constexpr int kKdaDim = 128;
constexpr int kLatent = 512;

int Status(hipError_t e) { return e == hipSuccess ? 0 : 1; }
int LaunchStatus() { return Status(hipGetLastError()); }

// Block-wide sum over blockDim.x threads (a multiple of the wave size).
__device__ float BlockSum(float v, float* shared) {
  for (int o = warpSize / 2; o > 0; o >>= 1) v += __shfl_xor(v, o);
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) shared[wave] = v;
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  float total = 0.0F;
  for (int w = 0; w < waves; ++w) total += shared[w];
  return total;
}

__device__ float BlockMax(float v, float* shared) {
  for (int o = warpSize / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor(v, o));
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0) shared[wave] = v;
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  float m = -INFINITY;
  for (int w = 0; w < waves; ++w) m = fmaxf(m, shared[w]);
  return m;
}

__device__ float Sigmoid(float x) { return 1.0F / (1.0F + expf(-x)); }

__global__ void RmsNormKernel(const float* x, const float* w, float* out,
                              uint32_t dim, float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<size_t>(blockIdx.x) * dim;
  float ss = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) ss += xr[i] * xr[i];
  ss = BlockSum(ss, red);
  const float inv = 1.0F / sqrtf(ss / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = xr[i] * inv * (w != nullptr ? w[i] : 1.0F);
  }
}

__global__ void LayerNormKernel(const float* x, const float* w,
                                const float* b, float* out, uint32_t dim,
                                float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<size_t>(blockIdx.x) * dim;
  float s = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) s += xr[i];
  const float mean = BlockSum(s, red) / static_cast<float>(dim);
  float v = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  const float inv = 1.0F / sqrtf(BlockSum(v, red) / static_cast<float>(dim) +
                                 eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

// One wave per output row.
template <bool kQ8>
__global__ void MatvecSmallKernel(const void* W, const float* x, float* out,
                                  uint32_t M, uint32_t K) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  if (row >= M) return;
  float sum = 0.0F;
  if constexpr (kQ8) {
    const uint32_t blocks = K / 32;
    const auto* base = static_cast<const uint8_t*>(W) +
                       static_cast<size_t>(row) * blocks * 34;
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint8_t* blk = base + b * 34;
      const float d = __half2float(*reinterpret_cast<const __half*>(blk));
      const auto q = static_cast<int8_t>(blk[2 + lane]);
      sum += d * static_cast<float>(q) * x[b * 32 + lane];
    }
  } else {
    const float* wr = static_cast<const float*>(W) + static_cast<size_t>(row) * K;
    for (uint32_t i = lane; i < K; i += warpSize) sum += wr[i] * x[i];
  }
  for (int o = warpSize / 2; o > 0; o >>= 1) sum += __shfl_xor(sum, o);
  if (lane == 0) out[row] = sum;
}

__device__ void CombNormCols(float* comb, float eps) {
  for (int d = 0; d < kHc; ++d) {
    float sum = eps;
    for (int s = 0; s < kHc; ++s) sum += comb[d + kHc * s];
    const float inv = 1.0F / sum;
    for (int s = 0; s < kHc; ++s) comb[d + kHc * s] *= inv;
  }
}

__device__ void CombNormRows(float* comb, float eps) {
  for (int s = 0; s < kHc; ++s) {
    float sum = eps;
    for (int d = 0; d < kHc; ++d) sum += comb[d + kHc * s];
    const float inv = 1.0F / sum;
    for (int d = 0; d < kHc; ++d) comb[d + kHc * s] *= inv;
  }
}

__global__ void HcCoeffsKernel(const float* mixes, const float* scale,
                               const float* base, float* pre, float* post,
                               float* comb_out, float eps, uint32_t iters) {
  if (threadIdx.x != 0) return;
  for (int i = 0; i < kHc; ++i) {
    pre[i] = Sigmoid(mixes[i] * scale[0] + base[i]) + eps;
    post[i] = 2.0F * Sigmoid(mixes[kHc + i] * scale[1] + base[kHc + i]);
  }
  float comb[kHc * kHc];
  for (int s = 0; s < kHc; ++s) {
    float m = -INFINITY;
    for (int d = 0; d < kHc; ++d) {
      const int idx = d + kHc * s;
      comb[idx] = mixes[2 * kHc + idx] * scale[2] + base[2 * kHc + idx];
      m = fmaxf(m, comb[idx]);
    }
    float sum = 0.0F;
    for (int d = 0; d < kHc; ++d) {
      const int idx = d + kHc * s;
      comb[idx] = expf(comb[idx] - m);
      sum += comb[idx];
    }
    const float inv = 1.0F / sum;
    for (int d = 0; d < kHc; ++d) {
      const int idx = d + kHc * s;
      comb[idx] = comb[idx] * inv + eps;
    }
  }
  CombNormCols(comb, eps);
  for (uint32_t i = 1; i < iters; ++i) {
    CombNormRows(comb, eps);
    CombNormCols(comb, eps);
  }
  for (int i = 0; i < kHc * kHc; ++i) comb_out[i] = comb[i];
}

__global__ void HcPreKernel(const float* h, const float* pre, float* out,
                            uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float sum = 0.0F;
  for (int s = 0; s < kHc; ++s) sum += h[s * dim + i] * pre[s];
  out[i] = sum;
}

__global__ void HcPostKernel(const float* x, const float* residual,
                             const float* post, const float* comb, float* out,
                             uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float r[kHc];
  for (int s = 0; s < kHc; ++s) r[s] = residual[s * dim + i];
  const float xv = x[i];
  for (int d = 0; d < kHc; ++d) {
    float sum = xv * post[d];
    for (int s = 0; s < kHc; ++s) sum += r[s] * comb[d + kHc * s];
    out[d * dim + i] = sum;
  }
}

__global__ void HcMeanKernel(const float* h, float* out, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float sum = h[i];
  for (int s = 1; s < kHc; ++s) sum += h[s * dim + i];
  out[i] = sum * (1.0F / kHc);
}

__global__ void HcInitKernel(const float* x, float* h, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  for (int s = 0; s < kHc; ++s) h[s * dim + i] = x[i];
}

__global__ void ConvStepKernel(const float* x, float* state, const float* w,
                               float* out, uint32_t channels) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels) return;
  const float s0 = state[c];
  const float s1 = state[channels + c];
  const float s2 = state[2 * channels + c];
  const float xv = x[c];
  const float* wc = w + static_cast<size_t>(c) * 4;
  const float y = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xv;
  out[c] = y / (1.0F + expf(-y));
  state[c] = s1;
  state[channels + c] = s2;
  state[2 * channels + c] = xv;
}

// One block of 128 threads per head.
__global__ void KdaPrepKernel(float* q, float* k, const float* f,
                              const float* dt_b, const float* a, float* g,
                              float* beta, float lower_bound) {
  __shared__ float red[32];
  const uint32_t h = blockIdx.x;
  const uint32_t i = h * kKdaDim + threadIdx.x;
  const float qv = q[i];
  const float kv = k[i];
  const float qs = BlockSum(qv * qv, red);
  const float ks = BlockSum(kv * kv, red);
  // ggml: rms_norm(x, eps / n) / sqrt(n) == x / sqrt(sum x^2 + eps)
  constexpr float kL2Eps = 1e-6F;
  constexpr float n = static_cast<float>(kKdaDim);
  q[i] = qv / sqrtf(qs / n + kL2Eps / n) * (1.0F / sqrtf(n));
  k[i] = kv / sqrtf(ks / n + kL2Eps / n) * (1.0F / sqrtf(n));
  g[i] = lower_bound * Sigmoid(-((f[i] + dt_b[i]) * a[h]));
  if (threadIdx.x == 0) beta[h] = Sigmoid(beta[h]);
}

// One block of 128 threads per head; thread j owns state row j (column j
// of S).
__global__ void KdaStepKernel(float* state, const float* q, const float* k,
                              const float* v, const float* g,
                              const float* beta, float* out) {
  __shared__ float sk[kKdaDim];
  __shared__ float sq[kKdaDim];
  __shared__ float sg[kKdaDim];
  const uint32_t h = blockIdx.x;
  const uint32_t j = threadIdx.x;
  sk[j] = k[h * kKdaDim + j];
  sq[j] = q[h * kKdaDim + j];
  sg[j] = expf(g[h * kKdaDim + j]);
  __syncthreads();
  float* row = state + (static_cast<size_t>(h) * kKdaDim + j) * kKdaDim;
  float r[kKdaDim];
  float dot = 0.0F;
  for (int i = 0; i < kKdaDim; ++i) {
    r[i] = row[i] * sg[i];
    dot += r[i] * sk[i];
  }
  const float delta = (v[h * kKdaDim + j] - dot) * beta[h];
  float o = 0.0F;
  for (int i = 0; i < kKdaDim; ++i) {
    r[i] += delta * sk[i];
    row[i] = r[i];
    o += r[i] * sq[i];
  }
  out[h * kKdaDim + j] = o * (1.0F / sqrtf(static_cast<float>(kKdaDim)));
}

__global__ void KdaOutKernel(const float* o, const float* gate,
                             const float* w, float* out, float eps) {
  __shared__ float red[32];
  const uint32_t i = blockIdx.x * kKdaDim + threadIdx.x;
  const float v = o[i];
  const float ss = BlockSum(v * v, red);
  const float inv = 1.0F / sqrtf(ss / kKdaDim + eps);
  out[i] = v * inv * w[threadIdx.x] * Sigmoid(gate[i]);
}

// One block per head.
__global__ void MlaAttnKernel(const float* q, const float* cache, uint32_t n,
                              float scale, float* scores, float* out) {
  __shared__ float red[32];
  __shared__ float sq[kLatent];
  const uint32_t h = blockIdx.x;
  for (uint32_t i = threadIdx.x; i < kLatent; i += blockDim.x) {
    sq[i] = q[h * kLatent + i];
  }
  __syncthreads();
  float* sc = scores + static_cast<size_t>(h) * n;
  // One wave per cached token.
  const int lane = threadIdx.x % warpSize;
  const uint32_t waves = blockDim.x / warpSize;
  for (uint32_t t = threadIdx.x / warpSize; t < n; t += waves) {
    const float* c = cache + static_cast<size_t>(t) * kLatent;
    float dot = 0.0F;
    for (int i = lane; i < kLatent; i += warpSize) dot += sq[i] * c[i];
    for (int o = warpSize / 2; o > 0; o >>= 1) dot += __shfl_xor(dot, o);
    if (lane == 0) sc[t] = dot * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t t = threadIdx.x; t < n; t += blockDim.x) m = fmaxf(m, sc[t]);
  m = BlockMax(m, red);
  float s = 0.0F;
  for (uint32_t t = threadIdx.x; t < n; t += blockDim.x) {
    const float e = expf(sc[t] - m);
    sc[t] = e;
    s += e;
  }
  const float inv = 1.0F / BlockSum(s, red);
  __syncthreads();
  for (uint32_t i = threadIdx.x; i < kLatent; i += blockDim.x) {
    float acc = 0.0F;
    for (uint32_t t = 0; t < n; ++t) {
      acc += sc[t] * cache[static_cast<size_t>(t) * kLatent + i];
    }
    out[h * kLatent + i] = acc * inv;
  }
}

// Single block: n_expert <= blockDim.x.
__global__ void MoeRouteKernel(const float* logits, const float* bias,
                               int32_t* ids, float* weights, uint32_t n_expert,
                               uint32_t k, int norm, float scale) {
  __shared__ float prob[1024];
  __shared__ float sel[1024];
  const uint32_t e = threadIdx.x;
  if (e < n_expert) {
    prob[e] = Sigmoid(logits[e]);
    sel[e] = prob[e] + bias[e];
  }
  __syncthreads();
  if (threadIdx.x != 0) return;
  float sum = 0.0F;
  for (uint32_t s = 0; s < k; ++s) {
    uint32_t best = 0;
    float best_v = -INFINITY;
    for (uint32_t i = 0; i < n_expert; ++i) {
      if (sel[i] > best_v) {
        best_v = sel[i];
        best = i;
      }
    }
    sel[best] = -INFINITY;
    ids[s] = static_cast<int32_t>(best);
    weights[s] = prob[best];
    sum += prob[best];
  }
  const float inv = norm != 0 ? 1.0F / fmaxf(sum, 6.103515625e-5F) : 1.0F;
  for (uint32_t s = 0; s < k; ++s) weights[s] *= inv * scale;
}

__global__ void SwigluKernel(const float* gate, const float* up, float* out,
                             uint32_t n, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float g = gate[i];
  float u = up[i];
  if (limit > 1e-6F) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  out[i] = g / (1.0F + expf(-g)) * u;
}

__global__ void MoeCombineKernel(const float* y, const float* weights,
                                 const float* shared, float* out, uint32_t k,
                                 uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim) return;
  float sum = 0.0F;
  for (uint32_t s = 0; s < k; ++s) sum += weights[s] * y[s * dim + i];
  out[i] = sum + (shared != nullptr ? shared[i] : 0.0F);
}

unsigned Blocks(uint32_t n) { return (n + kBlock - 1) / kBlock; }

}  // namespace

extern "C" {

int glm53_rmsnorm(const float* x, const float* w, float* out, uint32_t dim,
                  uint32_t rows, float eps, hipStream_t stream) {
  if (rows == 0) return 0;
  RmsNormKernel<<<rows, kBlock, 0, stream>>>(x, w, out, dim, eps);
  return LaunchStatus();
}

int glm53_layernorm(const float* x, const float* w, const float* b, float* out,
                    uint32_t dim, uint32_t rows, float eps,
                    hipStream_t stream) {
  if (rows == 0) return 0;
  LayerNormKernel<<<rows, kBlock, 0, stream>>>(x, w, b, out, dim, eps);
  return LaunchStatus();
}

int glm53_matvec_small(int type, const void* W, const float* x, float* out,
                       uint32_t M, uint32_t K, hipStream_t stream) {
  int wave = 32;
  (void)hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0);
  const unsigned rows_per_block = kBlock / wave;
  const unsigned grid = (M + rows_per_block - 1) / rows_per_block;
  if (type == 8) {
    if (K % 32 != 0 || wave != 32) return 1;
    MatvecSmallKernel<true><<<grid, kBlock, 0, stream>>>(W, x, out, M, K);
  } else if (type == 0) {
    MatvecSmallKernel<false><<<grid, kBlock, 0, stream>>>(W, x, out, M, K);
  } else {
    return 1;
  }
  return LaunchStatus();
}

int glm53_hc_coeffs(const float* mixes, const float* scale, const float* base,
                    float* pre, float* post, float* comb, float eps,
                    uint32_t iters, hipStream_t stream) {
  HcCoeffsKernel<<<1, 32, 0, stream>>>(mixes, scale, base, pre, post, comb,
                                       eps, iters);
  return LaunchStatus();
}

int glm53_hc_pre(const float* h, const float* pre, float* out, uint32_t dim,
                 hipStream_t stream) {
  HcPreKernel<<<Blocks(dim), kBlock, 0, stream>>>(h, pre, out, dim);
  return LaunchStatus();
}

int glm53_hc_post(const float* x, const float* residual, const float* post,
                  const float* comb, float* out, uint32_t dim,
                  hipStream_t stream) {
  HcPostKernel<<<Blocks(dim), kBlock, 0, stream>>>(x, residual, post, comb,
                                                   out, dim);
  return LaunchStatus();
}

int glm53_hc_mean(const float* h, float* out, uint32_t dim,
                  hipStream_t stream) {
  HcMeanKernel<<<Blocks(dim), kBlock, 0, stream>>>(h, out, dim);
  return LaunchStatus();
}

int glm53_hc_init(const float* x, float* h, uint32_t dim,
                  hipStream_t stream) {
  HcInitKernel<<<Blocks(dim), kBlock, 0, stream>>>(x, h, dim);
  return LaunchStatus();
}

int glm53_conv_step(const float* x, float* state, const float* w, float* out,
                    uint32_t channels, hipStream_t stream) {
  ConvStepKernel<<<Blocks(channels), kBlock, 0, stream>>>(x, state, w, out,
                                                          channels);
  return LaunchStatus();
}

int glm53_kda_prep(float* q, float* k, const float* f, const float* dt_b,
                   const float* a, float* g, float* beta, uint32_t heads,
                   float lower_bound, hipStream_t stream) {
  KdaPrepKernel<<<heads, kKdaDim, 0, stream>>>(q, k, f, dt_b, a, g, beta,
                                               lower_bound);
  return LaunchStatus();
}

int glm53_kda_step(float* state, const float* q, const float* k,
                   const float* v, const float* g, const float* beta,
                   float* out, uint32_t heads, hipStream_t stream) {
  KdaStepKernel<<<heads, kKdaDim, 0, stream>>>(state, q, k, v, g, beta, out);
  return LaunchStatus();
}

int glm53_kda_out(const float* o, const float* gate, const float* w,
                  float* out, uint32_t heads, float eps, hipStream_t stream) {
  KdaOutKernel<<<heads, kKdaDim, 0, stream>>>(o, gate, w, out, eps);
  return LaunchStatus();
}

int glm53_mla_attn(const float* q, const float* cache, uint32_t n,
                   float scale, float* scores, float* out, uint32_t heads,
                   hipStream_t stream) {
  if (n == 0) return 1;
  MlaAttnKernel<<<heads, kBlock, 0, stream>>>(q, cache, n, scale, scores, out);
  return LaunchStatus();
}

int glm53_moe_route(const float* logits, const float* bias, int32_t* ids,
                    float* weights, uint32_t n_expert, uint32_t k, int norm,
                    float scale, hipStream_t stream) {
  if (n_expert > 1024 || k > n_expert) return 1;
  const unsigned threads = (n_expert + 31) / 32 * 32;
  MoeRouteKernel<<<1, threads, 0, stream>>>(logits, bias, ids, weights,
                                            n_expert, k, norm, scale);
  return LaunchStatus();
}

int glm53_swiglu(const float* gate, const float* up, float* out, uint32_t n,
                 float limit, hipStream_t stream) {
  SwigluKernel<<<Blocks(n), kBlock, 0, stream>>>(gate, up, out, n, limit);
  return LaunchStatus();
}

int glm53_moe_combine(const float* y, const float* weights,
                      const float* shared, float* out, uint32_t k,
                      uint32_t dim, hipStream_t stream) {
  MoeCombineKernel<<<Blocks(dim), kBlock, 0, stream>>>(y, weights, shared, out,
                                                       k, dim);
  return LaunchStatus();
}

}  // extern "C"
