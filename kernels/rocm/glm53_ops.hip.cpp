// Correctness-first kernels for GLM-5.3 Flash over n tokens; see glm53_ops.h.

#include "glm53_ops.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <cmath>
#include <cstdint>
#include <mutex>

namespace {

constexpr int kBlock = 256;
constexpr int kHc = 4;
constexpr int kMixes = (2 + kHc) * kHc;
constexpr int kKdaDim = 128;
constexpr int kLatent = 512;

std::mutex g_blas_mu;
hipblasHandle_t g_blas_handle = nullptr;

hipblasHandle_t GetBlasHandle() {
  if (g_blas_handle == nullptr) {
    if (hipblasCreate(&g_blas_handle) != HIPBLAS_STATUS_SUCCESS)
      g_blas_handle = nullptr;
  }
  return g_blas_handle;
}

struct KdaSnapPtrs {
  float* p[7];
};

int Status(hipError_t e) {
  return e == hipSuccess ? 0 : 1;
}
int LaunchStatus() {
  return Status(hipGetLastError());
}

int WaveSize() {
  int wave = 32;
  (void)hipDeviceGetAttribute(&wave, hipDeviceAttributeWarpSize, 0);
  return wave;
}

// Block-wide sum over blockDim.x threads (a multiple of the wave size).
__device__ float BlockSum(float v, float* shared) {
  for (int o = warpSize / 2; o > 0; o >>= 1)
    v += __shfl_xor(v, o);
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0)
    shared[wave] = v;
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  float total = 0.0F;
  for (int w = 0; w < waves; ++w)
    total += shared[w];
  return total;
}

__device__ float BlockMax(float v, float* shared) {
  for (int o = warpSize / 2; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o));
  const int lane = threadIdx.x % warpSize;
  const int wave = threadIdx.x / warpSize;
  __syncthreads();
  if (lane == 0)
    shared[wave] = v;
  __syncthreads();
  const int waves = blockDim.x / warpSize;
  float m = -INFINITY;
  for (int w = 0; w < waves; ++w)
    m = fmaxf(m, shared[w]);
  return m;
}

__device__ float Sigmoid(float x) {
  return 1.0F / (1.0F + expf(-x));
}

__global__ void RmsNormKernel(const float* x, const float* w, float* out,
                              uint32_t dim, float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<size_t>(blockIdx.x) * dim;
  float ss = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    ss += xr[i] * xr[i];
  ss = BlockSum(ss, red);
  const float inv = 1.0F / sqrtf(ss / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = xr[i] * inv * (w != nullptr ? w[i] : 1.0F);
  }
}

__global__ void LayerNormKernel(const float* x, const float* w, const float* b,
                                float* out, uint32_t dim, float eps) {
  __shared__ float red[32];
  const float* xr = x + static_cast<size_t>(blockIdx.x) * dim;
  float* yr = out + static_cast<size_t>(blockIdx.x) * dim;
  float s = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x)
    s += xr[i];
  const float mean = BlockSum(s, red) / static_cast<float>(dim);
  float v = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float d = xr[i] - mean;
    v += d * d;
  }
  const float inv =
      1.0F / sqrtf(BlockSum(v, red) / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = (xr[i] - mean) * inv * w[i] + b[i];
  }
}

// Vectorized 1-block-per-row FP32 matvec for small batches (n <= kN) when K is
// large (e.g. mHC mixers [24, 16384] and router [288, 4096]). Reads each weight
// float4 once and reuses it across all n tokens.
template<int kN>
__global__ void MatvecF32WideBatchKernel(const float* __restrict__ W,
                                         const float* __restrict__ x,
                                         float* __restrict__ out, uint32_t M,
                                         uint32_t K, uint32_t n) {
  __shared__ float red[32];
  const uint32_t row = blockIdx.x;
  const float* wr = W + static_cast<size_t>(row) * K;
  const uint32_t k4 = K / 4;
  const auto* w4 = reinterpret_cast<const float4*>(wr);
  float sum[kN];
#pragma unroll
  for (int t = 0; t < kN; ++t)
    sum[t] = 0.0F;
  for (uint32_t i = threadIdx.x; i < k4; i += blockDim.x) {
    const float4 a = w4[i];
#pragma unroll
    for (int t = 0; t < kN; ++t) {
      if (t < static_cast<int>(n)) {
        const float4 b =
            reinterpret_cast<const float4*>(x + static_cast<size_t>(t) * K)[i];
        sum[t] += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t < static_cast<int>(n)) {
      const float s = BlockSum(sum[t], red);
      if (threadIdx.x == 0)
        out[static_cast<size_t>(t) * M + row] = s;
      __syncthreads();
    }
  }
}

// Vectorized Q8_0 K=128 matvec for decode/verify (4 lanes/row = 64 rows/block):
// loads 9 aligned 32-bit words per 34-byte Q8_0 block instead of 32 scalar
// bytes.
template<int kN>
__global__ void MatvecQ8K128BatchKernel(const void* __restrict__ W,
                                        const float* __restrict__ x,
                                        float* __restrict__ out, uint32_t M,
                                        uint32_t n) {
  const uint32_t tid = blockIdx.x * blockDim.x + threadIdx.x;
  const uint32_t row = tid >> 2;
  const uint32_t b = tid & 3U;
  if (row >= M)
    return;
  const auto* base = static_cast<const uint8_t*>(W) +
                     static_cast<size_t>(row) * 136U + 34U * b;
  const bool odd = (b & 1U) != 0;
  const auto* words = reinterpret_cast<const uint32_t*>(base - (odd ? 2U : 0U));
  uint32_t r[9];
#pragma unroll
  for (int i = 0; i < 9; ++i)
    r[i] = words[i];
  const uint16_t d_bits = static_cast<uint16_t>(odd ? (r[0] >> 16) : r[0]);
  const float d = __half2float(__ushort_as_half(d_bits));
  uint32_t qs[8];
#pragma unroll
  for (int i = 0; i < 8; ++i) {
    qs[i] = odd ? r[i + 1] : __builtin_amdgcn_alignbyte(r[i + 1], r[i], 2);
  }
  const auto* q = reinterpret_cast<const int8_t*>(qs);
  float wv[32];
#pragma unroll
  for (int i = 0; i < 32; ++i)
    wv[i] = d * static_cast<float>(q[i]);
  float sum[kN];
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    float acc = 0.0F;
    if (t < static_cast<int>(n)) {
      const float* xt = x + static_cast<size_t>(t) * 128U + b * 32U;
#pragma unroll
      for (int i = 0; i < 32; ++i)
        acc = fmaf(wv[i], xt[i], acc);
    }
    sum[t] = acc;
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t < static_cast<int>(n)) {
      float s = sum[t];
      s += __shfl_xor(s, 2);
      s += __shfl_xor(s, 1);
      if (b == 0)
        out[static_cast<size_t>(t) * M + row] = s;
    }
  }
}

// One wave per output row; reads each weight once and accumulates across all
// n <= kN tokens in registers.
template<bool kQ8, int kN>
__global__ void MatvecSmallBatchKernel(const void* W, const float* x,
                                       float* out, uint32_t M, uint32_t K,
                                       uint32_t n) {
  const uint32_t row =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  const int lane = threadIdx.x % warpSize;
  if (row >= M)
    return;
  float sum[kN];
#pragma unroll
  for (int t = 0; t < kN; ++t)
    sum[t] = 0.0F;
  if constexpr (kQ8) {
    const uint32_t blocks = K / 32;
    const auto* base =
        static_cast<const uint8_t*>(W) + static_cast<size_t>(row) * blocks * 34;
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint8_t* blk = base + b * 34;
      const float d = __half2float(*reinterpret_cast<const __half*>(blk));
      const float wv =
          d * static_cast<float>(static_cast<int8_t>(blk[2 + lane]));
      const uint32_t col = b * 32 + lane;
#pragma unroll
      for (int t = 0; t < kN; ++t) {
        if (t < static_cast<int>(n))
          sum[t] += wv * x[static_cast<size_t>(t) * K + col];
      }
    }
  } else {
    const float* wr =
        static_cast<const float*>(W) + static_cast<size_t>(row) * K;
    for (uint32_t i = lane; i < K; i += warpSize) {
      const float wv = wr[i];
#pragma unroll
      for (int t = 0; t < kN; ++t) {
        if (t < static_cast<int>(n))
          sum[t] += wv * x[static_cast<size_t>(t) * K + i];
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t < static_cast<int>(n)) {
      float s = sum[t];
      for (int o = warpSize / 2; o > 0; o >>= 1)
        s += __shfl_xor(s, o);
      if (lane == 0)
        out[static_cast<size_t>(t) * M + row] = s;
    }
  }
}

// Tiled out [n][M] = x [n][K] W^T for chunks: a 256-thread block computes 64
// rows by 64 tokens, 4 x 4 per thread, staging 32 K values of each in
// shared memory (one Q8_0 block per weight row).
constexpr int kGemmTile = 64;
constexpr int kGemmK = 32;

template<bool kQ8>
__global__ void __launch_bounds__(256)
    GemmSmallKernel(const void* W, const float* x, float* out, uint32_t M,
                    uint32_t K, uint32_t n) {
  __shared__ float ws[kGemmK][kGemmTile + 1];
  __shared__ float xs[kGemmK][kGemmTile + 1];
  const uint32_t row0 = blockIdx.x * kGemmTile;
  const uint32_t tok0 = blockIdx.y * kGemmTile;
  const int tr = static_cast<int>(threadIdx.x) % 16;  // rows tr + 16 i
  const int tt = static_cast<int>(threadIdx.x) / 16;  // tokens tt + 16 j
  float acc[4][4] = {};
  for (uint32_t k0 = 0; k0 < K; k0 += kGemmK) {
    for (int e = static_cast<int>(threadIdx.x); e < kGemmTile * kGemmK;
         e += 256) {
      const int r = e / kGemmK;
      const int k = e % kGemmK;
      const uint32_t row = row0 + r;
      float wv = 0.0F;
      if (row < M) {
        if constexpr (kQ8) {
          const auto* blk =
              static_cast<const uint8_t*>(W) +
              (static_cast<size_t>(row) * (K / 32) + k0 / 32) * 34;
          const float d = __half2float(*reinterpret_cast<const __half*>(blk));
          wv = d * static_cast<float>(static_cast<int8_t>(blk[2 + k]));
        } else {
          wv = static_cast<const float*>(
              W)[static_cast<size_t>(row) * K + k0 + k];
        }
      }
      ws[k][r] = wv;
      const uint32_t tok = tok0 + r;
      xs[k][r] = tok < n ? x[static_cast<size_t>(tok) * K + k0 + k] : 0.0F;
    }
    __syncthreads();
    for (int k = 0; k < kGemmK; ++k) {
      float wr[4];
      float xr[4];
      for (int i = 0; i < 4; ++i)
        wr[i] = ws[k][tr + 16 * i];
      for (int j = 0; j < 4; ++j)
        xr[j] = xs[k][tt + 16 * j];
      for (int i = 0; i < 4; ++i) {
        for (int j = 0; j < 4; ++j)
          acc[i][j] += wr[i] * xr[j];
      }
    }
    __syncthreads();
  }
  for (int j = 0; j < 4; ++j) {
    const uint32_t tok = tok0 + tt + 16 * j;
    if (tok >= n)
      continue;
    for (int i = 0; i < 4; ++i) {
      const uint32_t row = row0 + tr + 16 * i;
      if (row < M)
        out[static_cast<size_t>(tok) * M + row] = acc[i][j];
    }
  }
}

__device__ void CombNormCols(float* comb, float eps) {
  for (int d = 0; d < kHc; ++d) {
    float sum = eps;
    for (int s = 0; s < kHc; ++s)
      sum += comb[d + kHc * s];
    const float inv = 1.0F / sum;
    for (int s = 0; s < kHc; ++s)
      comb[d + kHc * s] *= inv;
  }
}

__device__ void CombNormRows(float* comb, float eps) {
  for (int s = 0; s < kHc; ++s) {
    float sum = eps;
    for (int d = 0; d < kHc; ++d)
      sum += comb[d + kHc * s];
    const float inv = 1.0F / sum;
    for (int d = 0; d < kHc; ++d)
      comb[d + kHc * s] *= inv;
  }
}

// One thread per token.
// Token t's mHC coefficients (shared by HcCoeffsKernel and the fused
// HcPreNormHalfKernel, so both produce the same bits).
__device__ void HcCoeffsToken(uint32_t t, const float* mixes_all,
                              const float* scale, const float* base,
                              float* pre_all, float* post_all, float* comb_all,
                              float eps, uint32_t iters) {
  const float* mixes = mixes_all + static_cast<size_t>(t) * kMixes;
  float* pre = pre_all + static_cast<size_t>(t) * kHc;
  float* post = post_all + static_cast<size_t>(t) * kHc;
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
  float* comb_out = comb_all + static_cast<size_t>(t) * kHc * kHc;
  for (int i = 0; i < kHc * kHc; ++i)
    comb_out[i] = comb[i];
}

__global__ void HcCoeffsKernel(const float* mixes_all, const float* scale,
                               const float* base, float* pre_all,
                               float* post_all, float* comb_all, float eps,
                               uint32_t iters, uint32_t n) {
  const uint32_t t = blockIdx.x * blockDim.x + threadIdx.x;
  if (t >= n)
    return;
  HcCoeffsToken(t, mixes_all, scale, base, pre_all, post_all, comb_all, eps,
                iters);
}

// blockIdx.y is the token.
__global__ void HcPreKernel(const float* h, const float* pre, float* out,
                            uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  const float* ht = h + t * kHc * dim;
  float sum = 0.0F;
  for (int s = 0; s < kHc; ++s)
    sum += ht[s * dim + i] * pre[t * kHc + s];
  out[t * dim + i] = sum;
}

__global__ void HcPostKernel(const float* x, const float* residual,
                             const float* post, const float* comb, float* out,
                             uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  const float* rt = residual + t * kHc * dim;
  const float* pt = post + t * kHc;
  const float* ct = comb + t * kHc * kHc;
  float r[kHc];
  for (int s = 0; s < kHc; ++s)
    r[s] = rt[s * dim + i];
  const float xv = x[t * dim + i];
  for (int d = 0; d < kHc; ++d) {
    float sum = xv * pt[d];
    for (int s = 0; s < kHc; ++s)
      sum += r[s] * ct[d + kHc * s];
    out[t * kHc * dim + d * dim + i] = sum;
  }
}

template<bool kFlatHalf>
__global__ void HcPostNormKernel(
    const float* __restrict__ x, const float* __restrict__ residual,
    const float* __restrict__ post, const float* __restrict__ comb,
    float* __restrict__ out, void* __restrict__ flat, uint32_t dim, float eps) {
  __shared__ float red[32];
  const size_t t = blockIdx.x;
  const float* rt = residual + t * kHc * dim;
  float* ot = out + t * kHc * dim;
  const float* xt = x + t * dim;
  float pt[kHc];
  float ct[kHc * kHc];
  for (int i = 0; i < kHc; ++i)
    pt[i] = post[t * kHc + i];
  for (int i = 0; i < kHc * kHc; ++i)
    ct[i] = comb[t * kHc * kHc + i];
  float ss = 0.0F;
  constexpr int kMaxUnroll = 4;
  if (dim <= kMaxUnroll * blockDim.x) {
    float reg[kMaxUnroll][kHc];
    for (int k = 0; k < kMaxUnroll; ++k) {
      const uint32_t i = threadIdx.x + k * blockDim.x;
      if (i >= dim)
        break;
      float r[kHc];
      for (int s = 0; s < kHc; ++s)
        r[s] = rt[s * dim + i];
      const float xv = xt[i];
      for (int d = 0; d < kHc; ++d) {
        float sum = xv * pt[d];
        for (int s = 0; s < kHc; ++s)
          sum += r[s] * ct[d + kHc * s];
        ot[d * dim + i] = sum;
        reg[k][d] = sum;
        ss += sum * sum;
      }
    }
    ss = BlockSum(ss, red);
    const float inv = 1.0F / sqrtf(ss / static_cast<float>(kHc * dim) + eps);
    if constexpr (kFlatHalf) {
      auto* fth = reinterpret_cast<_Float16*>(flat) + t * kHc * dim;
      for (int k = 0; k < kMaxUnroll; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i >= dim)
          break;
        for (int d = 0; d < kHc; ++d)
          fth[d * dim + i] = static_cast<_Float16>(reg[k][d] * inv);
      }
    } else {
      auto* ft = static_cast<float*>(flat) + t * kHc * dim;
      for (int k = 0; k < kMaxUnroll; ++k) {
        const uint32_t i = threadIdx.x + k * blockDim.x;
        if (i >= dim)
          break;
        for (int d = 0; d < kHc; ++d)
          ft[d * dim + i] = reg[k][d] * inv;
      }
    }
    return;
  }
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    float r[kHc];
    for (int s = 0; s < kHc; ++s)
      r[s] = rt[s * dim + i];
    const float xv = xt[i];
    for (int d = 0; d < kHc; ++d) {
      float sum = xv * pt[d];
      for (int s = 0; s < kHc; ++s)
        sum += r[s] * ct[d + kHc * s];
      ot[d * dim + i] = sum;
      ss += sum * sum;
    }
  }
  ss = BlockSum(ss, red);
  const float inv = 1.0F / sqrtf(ss / static_cast<float>(kHc * dim) + eps);
  if constexpr (kFlatHalf) {
    auto* fth = reinterpret_cast<_Float16*>(flat) + t * kHc * dim;
    for (uint32_t i = threadIdx.x; i < kHc * dim; i += blockDim.x)
      fth[i] = static_cast<_Float16>(ot[i] * inv);
  } else {
    auto* ft = static_cast<float*>(flat) + t * kHc * dim;
    for (uint32_t i = threadIdx.x; i < kHc * dim; i += blockDim.x)
      ft[i] = ot[i] * inv;
  }
}

__global__ void HcMeanKernel(const float* h, float* out, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  const float* ht = h + t * kHc * dim;
  float sum = ht[i];
  for (int s = 1; s < kHc; ++s)
    sum += ht[s * dim + i];
  out[t * dim + i] = sum * (1.0F / kHc);
}

__global__ void HcInitKernel(const float* x, float* h, uint32_t dim) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  for (int s = 0; s < kHc; ++s)
    h[t * kHc * dim + s * dim + i] = x[t * dim + i];
}

// One thread per channel, walking the tokens in order.
__global__ void ConvKernel(const float* x, float* state, const float* w,
                           float* out, uint32_t channels, uint32_t n) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  float s0 = state[c];
  float s1 = state[channels + c];
  float s2 = state[2 * channels + c];
  const float* wc = w + static_cast<size_t>(c) * 4;
  for (uint32_t t = 0; t < n; ++t) {
    const float xv = x[static_cast<size_t>(t) * channels + c];
    const float y = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xv;
    out[static_cast<size_t>(t) * channels + c] = y / (1.0F + expf(-y));
    s0 = s1;
    s1 = s2;
    s2 = xv;
  }
  state[c] = s0;
  state[channels + c] = s1;
  state[2 * channels + c] = s2;
}

// Fused Q/K/V depthwise conv (kernel 4) + SiLU + optional verify snapshots.
__global__ void ConvQkvKernel(
    const float* __restrict__ q_in, const float* __restrict__ k_in,
    const float* __restrict__ v_in, float* __restrict__ state_base,
    float* __restrict__ snap_base, uint64_t snap_stride,
    const float* __restrict__ wq, const float* __restrict__ wk,
    const float* __restrict__ wv, float* __restrict__ q_out,
    float* __restrict__ k_out, float* __restrict__ v_out, uint32_t channels,
    uint32_t n) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  const uint32_t which = blockIdx.y;
  const float* x = which == 0 ? q_in : (which == 1 ? k_in : v_in);
  const float* w = which == 0 ? wq : (which == 1 ? wk : wv);
  float* out = which == 0 ? q_out : (which == 1 ? k_out : v_out);
  float* state = state_base + static_cast<size_t>(which) * 3 * channels;
  float* snaps = snap_base != nullptr
                     ? snap_base + static_cast<size_t>(which) * snap_stride
                     : nullptr;
  float s0 = state[c];
  float s1 = state[channels + c];
  float s2 = state[2 * channels + c];
  const float4 w4 =
      *reinterpret_cast<const float4*>(w + static_cast<size_t>(c) * 4);
  for (uint32_t t = 0; t < n; ++t) {
    const float xv = x[static_cast<size_t>(t) * channels + c];
    const float y = w4.x * s0 + w4.y * s1 + w4.z * s2 + w4.w * xv;
    out[static_cast<size_t>(t) * channels + c] = y / (1.0F + expf(-y));
    s0 = s1;
    s1 = s2;
    s2 = xv;
    if (snaps != nullptr && t + 1 < n) {
      float* dst = snaps + static_cast<size_t>(t) * 3 * channels;
      dst[c] = s0;
      dst[channels + c] = s1;
      dst[2 * channels + c] = s2;
    }
  }
  state[c] = s0;
  state[channels + c] = s1;
  state[2 * channels + c] = s2;
}

__device__ __forceinline__ float XorLaneOps(float v, int offset) {
#if defined(__gfx1150__) || defined(__gfx1151__)
  int iv = __builtin_bit_cast(int, v);
  switch (offset) {
    case 1:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, iv, 0x161, 0xF, 0xF, false));
    case 2:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, iv, 0x162, 0xF, 0xF, false));
    case 4:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, iv, 0x164, 0xF, 0xF, false));
    case 8:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_update_dpp(0, iv, 0x168, 0xF, 0xF, false));
    case 16:
      return __builtin_bit_cast(
          float, __builtin_amdgcn_permlanex16(iv, iv, 0x76543210, 0xfedcba98,
                                              false, false));
  }
#endif
  return __shfl_xor(v, offset);
}

__device__ __forceinline__ void ReadKdaStateCoalesced(const float* s_matrix,
                                                      uint32_t tid,
                                                      float4 (&resident)[32]) {
  const uint32_t peer = tid & 3U;
  const uint64_t group_row = static_cast<uint64_t>(tid & ~3U) * kKdaDim;
  const auto* src4 = reinterpret_cast<const float4*>(s_matrix + group_row);
#pragma unroll
  for (int vi = 0; vi < 32; vi += 4) {
    const float4 r0 = src4[vi + peer];
    const float4 r1 = src4[32 + vi + peer];
    const float4 r2 = src4[64 + vi + peer];
    const float4 r3 = src4[96 + vi + peer];
    float ax = r0.x, ay = r0.y, az = r0.z, aw = r0.w;
    float bx = r1.x, by = r1.y, bz = r1.z, bw = r1.w;
    float cx = r2.x, cy = r2.y, cz = r2.z, cw = r2.w;
    float dx = r3.x, dy = r3.y, dz = r3.z, dw = r3.w;
    asm volatile(""
                 : "+v"(ax), "+v"(ay), "+v"(az), "+v"(aw), "+v"(bx), "+v"(by),
                   "+v"(bz), "+v"(bw), "+v"(cx), "+v"(cy), "+v"(cz), "+v"(cw),
                   "+v"(dx), "+v"(dy), "+v"(dz), "+v"(dw)
                 :
                 : "memory");
    const auto xchg = [&](float& l, float& r, unsigned bit) {
      const bool other = (tid & bit) != 0;
      const float got = XorLaneOps(other ? l : r, static_cast<int>(bit));
      l = other ? got : l;
      r = other ? r : got;
    };
    xchg(ax, bx, 1);
    xchg(ay, by, 1);
    xchg(az, bz, 1);
    xchg(aw, bw, 1);
    xchg(cx, dx, 1);
    xchg(cy, dy, 1);
    xchg(cz, dz, 1);
    xchg(cw, dw, 1);
    xchg(ax, cx, 2);
    xchg(ay, cy, 2);
    xchg(az, cz, 2);
    xchg(aw, cw, 2);
    xchg(bx, dx, 2);
    xchg(by, dy, 2);
    xchg(bz, dz, 2);
    xchg(bw, dw, 2);
    resident[vi] = float4{ax, ay, az, aw};
    resident[vi + 1] = float4{bx, by, bz, bw};
    resident[vi + 2] = float4{cx, cy, cz, cw};
    resident[vi + 3] = float4{dx, dy, dz, dw};
    asm volatile("" ::: "memory");
  }
}

__device__ __forceinline__ void StoreFloat4NT(float4* dst, float4 v) {
  __builtin_nontemporal_store(v.x, &dst->x);
  __builtin_nontemporal_store(v.y, &dst->y);
  __builtin_nontemporal_store(v.z, &dst->z);
  __builtin_nontemporal_store(v.w, &dst->w);
}

__device__ __forceinline__ void WriteKdaStateCoalesced(
    float* s_matrix, uint32_t tid, const float4 (&resident)[32]) {
  const uint32_t peer = tid & 3U;
  const uint64_t group_row = static_cast<uint64_t>(tid & ~3U) * kKdaDim;
  auto* dst4 = reinterpret_cast<float4*>(s_matrix + group_row);
#pragma unroll
  for (int vi = 0; vi < 32; vi += 4) {
    float ax = resident[vi].x, ay = resident[vi].y, az = resident[vi].z,
          aw = resident[vi].w;
    float bx = resident[vi + 1].x, by = resident[vi + 1].y,
          bz = resident[vi + 1].z, bw = resident[vi + 1].w;
    float cx = resident[vi + 2].x, cy = resident[vi + 2].y,
          cz = resident[vi + 2].z, cw = resident[vi + 2].w;
    float dx = resident[vi + 3].x, dy = resident[vi + 3].y,
          dz = resident[vi + 3].z, dw = resident[vi + 3].w;
    asm volatile(""
                 : "+v"(ax), "+v"(ay), "+v"(az), "+v"(aw), "+v"(bx), "+v"(by),
                   "+v"(bz), "+v"(bw), "+v"(cx), "+v"(cy), "+v"(cz), "+v"(cw),
                   "+v"(dx), "+v"(dy), "+v"(dz), "+v"(dw)
                 :
                 : "memory");
    const auto xchg = [&](float& l, float& r, unsigned bit) {
      const bool other = (tid & bit) != 0;
      const float got = XorLaneOps(other ? l : r, static_cast<int>(bit));
      l = other ? got : l;
      r = other ? r : got;
    };
    xchg(ax, bx, 1);
    xchg(ay, by, 1);
    xchg(az, bz, 1);
    xchg(aw, bw, 1);
    xchg(cx, dx, 1);
    xchg(cy, dy, 1);
    xchg(cz, dz, 1);
    xchg(cw, dw, 1);
    xchg(ax, cx, 2);
    xchg(ay, cy, 2);
    xchg(az, cz, 2);
    xchg(aw, cw, 2);
    xchg(bx, dx, 2);
    xchg(by, dy, 2);
    xchg(bz, dz, 2);
    xchg(bw, dw, 2);
    StoreFloat4NT(&dst4[vi + peer], float4{ax, ay, az, aw});
    StoreFloat4NT(&dst4[32 + vi + peer], float4{bx, by, bz, bw});
    StoreFloat4NT(&dst4[64 + vi + peer], float4{cx, cy, cz, cw});
    StoreFloat4NT(&dst4[96 + vi + peer], float4{dx, dy, dz, dw});
    asm volatile("" ::: "memory");
  }
}

// Fused KDA prep + register-resident recurrence + RMSNorm*sigmoid(g2) for
// decode and speculative verify (one 128-thread block per head).
__launch_bounds__(128, 1) __global__ void KdaFusedDecodeKernel(
    float* __restrict__ state, KdaSnapPtrs snaps, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ f, const float* __restrict__ dt_b,
    const float* __restrict__ a, const float* __restrict__ beta_in,
    const float* __restrict__ g2, const float* __restrict__ ssm_norm,
    float* __restrict__ out, uint32_t heads, uint32_t n, float lower_bound,
    float rms_eps) {
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t lane = tid & 31U;
  const uint32_t warp = tid >> 5U;

  __shared__ float sq[kKdaDim];
  __shared__ float sk[kKdaDim];
  __shared__ float sg[kKdaDim];
  __shared__ float w_q[4];
  __shared__ float w_k[4];
  __shared__ float w_o[4];

  const uint64_t head_off = static_cast<uint64_t>(h) * kKdaDim * kKdaDim;
  float* s_matrix = state + head_off;
  float4 resident[32];
  ReadKdaStateCoalesced(s_matrix, tid, resident);

  const float a_h = a[h];
  const float dt_bi = dt_b[h * kKdaDim + tid];
  const float norm_w = ssm_norm[tid];
  const uint64_t d_inner = static_cast<uint64_t>(heads) * kKdaDim;
  constexpr float kInvSqrtD = 0.08838834764831845F;  // 1 / sqrt(128)
  constexpr float kL2Eps = 1e-6F;

  for (uint32_t t = 0; t < n; ++t) {
    const uint64_t base = static_cast<uint64_t>(t) * d_inner + h * kKdaDim;

    // 1. Decay alpha = exp(lower_bound * sigmoid(-((f + dt_b) * a_h)))
    const float gv = lower_bound * Sigmoid(-((f[base + tid] + dt_bi) * a_h));
    sg[tid] = expf(gv);

    // 2. L2 norm of q and k
    const float qv = q[base + tid];
    const float kv = k[base + tid];
    float qs = qv * qv;
    float ks = kv * kv;
    for (int off = 16; off > 0; off >>= 1) {
      qs += __shfl_xor(qs, off);
      ks += __shfl_xor(ks, off);
    }
    if (lane == 0) {
      w_q[warp] = qs;
      w_k[warp] = ks;
    }
    __syncthreads();
    const float tot_q = w_q[0] + w_q[1] + w_q[2] + w_q[3];
    const float tot_k = w_k[0] + w_k[1] + w_k[2] + w_k[3];
    constexpr float kDimF = static_cast<float>(kKdaDim);
    sq[tid] = qv / sqrtf(tot_q / kDimF + kL2Eps / kDimF) * kInvSqrtD;
    sk[tid] = kv / sqrtf(tot_k / kDimF + kL2Eps / kDimF) * kInvSqrtD;
    __syncthreads();

    // 3. Recurrence over thread `tid`'s state row (32 float4s in registers)
    const auto* g4 = reinterpret_cast<const float4*>(sg);
    const auto* k4 = reinterpret_cast<const float4*>(sk);
    const auto* q4 = reinterpret_cast<const float4*>(sq);
    float dot = 0.0F;
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      float4 st = resident[vi];
      const float4 av = g4[vi];
      const float4 kk = k4[vi];
      st.x *= av.x;
      st.y *= av.y;
      st.z *= av.z;
      st.w *= av.w;
      resident[vi] = st;
      dot += st.x * kk.x + st.y * kk.y + st.z * kk.z + st.w * kk.w;
      if ((vi & 3) == 3)
        asm volatile("" ::: "memory");
    }
    const float beta = Sigmoid(beta_in[static_cast<uint64_t>(t) * heads + h]);
    const float delta = (v[base + tid] - dot) * beta;
    float o = 0.0F;
#pragma unroll
    for (int vi = 0; vi < 32; ++vi) {
      float4 st = resident[vi];
      const float4 kk = k4[vi];
      const float4 qq = q4[vi];
      st.x = fmaf(delta, kk.x, st.x);
      st.y = fmaf(delta, kk.y, st.y);
      st.z = fmaf(delta, kk.z, st.z);
      st.w = fmaf(delta, kk.w, st.w);
      resident[vi] = st;
      o += st.x * qq.x + st.y * qq.y + st.z * qq.z + st.w * qq.w;
      if ((vi & 3) == 3)
        asm volatile("" ::: "memory");
    }
    const float o_col = o * kInvSqrtD;

    // 4. Per-head RMSNorm * sigmoid(g2)
    float os = o_col * o_col;
    for (int off = 16; off > 0; off >>= 1)
      os += XorLaneOps(os, off);
    if (lane == 0)
      w_o[warp] = os;
    __syncthreads();
    const float tot_o = w_o[0] + w_o[1] + w_o[2] + w_o[3];
    const float inv = 1.0F / sqrtf(tot_o / kDimF + rms_eps);
    out[base + tid] = o_col * inv * norm_w * Sigmoid(g2[base + tid]);

    if (t < 7 && snaps.p[t] != nullptr && t + 1 < n) {
      WriteKdaStateCoalesced(snaps.p[t] + head_off, tid, resident);
    }
    __syncthreads();
  }

  WriteKdaStateCoalesced(s_matrix, tid, resident);
}

// Single-launch vectorized rollback of all KDA state + conv buffers.
__global__ void KdaRollbackKernel(float* const* __restrict__ kda_dst,
                                  const float* const* __restrict__ kda_src,
                                  uint64_t kda_floats,
                                  float* const* __restrict__ conv_dst,
                                  const float* const* __restrict__ conv_src,
                                  uint64_t conv_1_floats,
                                  uint64_t conv_snap_stride,
                                  uint32_t snap_idx) {
  const uint32_t s = blockIdx.y;
  const uint64_t kda_v4 = kda_floats / 4;
  const uint64_t conv_v4 = conv_1_floats / 4;
  const uint64_t total_v4 = kda_v4 + 3 * conv_v4;
  const uint64_t stride = static_cast<uint64_t>(gridDim.x) * blockDim.x;
  float4* kd = kda_v4 > 0 ? reinterpret_cast<float4*>(kda_dst[s]) : nullptr;
  const float4* ks =
      kda_v4 > 0
          ? reinterpret_cast<const float4*>(kda_src[s] + snap_idx * kda_floats)
          : nullptr;
  float* cd_base = conv_dst[s];
  const float* cs_base = conv_src[s];
  for (uint64_t i =
           static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
       i < total_v4; i += stride) {
    if (i < kda_v4) {
      kd[i] = ks[i];
    } else {
      const uint64_t ci = i - kda_v4;
      const uint64_t qkv = ci / conv_v4;
      const uint64_t off = ci - qkv * conv_v4;
      auto* cd = reinterpret_cast<float4*>(cd_base + qkv * conv_1_floats);
      const auto* cs = reinterpret_cast<const float4*>(
          cs_base + qkv * conv_snap_stride + snap_idx * conv_1_floats);
      cd[off] = cs[off];
    }
  }
}

// Two-stage GPU argmax (+ optional top-1 softmax probability) over n floats.
constexpr uint32_t kArgmaxBlocks = 128;

__global__ void DraftArgmaxStage1Kernel(const float* __restrict__ logits,
                                        uint32_t n, float* __restrict__ b_max,
                                        int32_t* __restrict__ b_idx) {
  __shared__ float s_val[256];
  __shared__ int32_t s_idx[256];
  float best_v = -3.402823466e+38F;
  int32_t best_i = 0;
  const uint32_t stride = gridDim.x * blockDim.x;
  for (uint32_t i = blockIdx.x * blockDim.x + threadIdx.x; i < n; i += stride) {
    const float v = logits[i];
    if (v > best_v || (v == best_v && static_cast<int32_t>(i) < best_i)) {
      best_v = v;
      best_i = static_cast<int32_t>(i);
    }
  }
  s_val[threadIdx.x] = best_v;
  s_idx[threadIdx.x] = best_i;
  __syncthreads();
  for (uint32_t off = 128; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      const float ov = s_val[threadIdx.x + off];
      const int32_t oi = s_idx[threadIdx.x + off];
      if (ov > s_val[threadIdx.x] ||
          (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    b_max[blockIdx.x] = s_val[0];
    b_idx[blockIdx.x] = s_idx[0];
  }
}

__global__ void DraftArgmaxStage2Kernel(const float* __restrict__ b_max,
                                        const int32_t* __restrict__ b_idx,
                                        const float* __restrict__ logits,
                                        uint32_t n, int compute_prob,
                                        int32_t* __restrict__ out_idx,
                                        float* __restrict__ out_prob) {
  __shared__ float s_val[kArgmaxBlocks];
  __shared__ int32_t s_idx[kArgmaxBlocks];
  __shared__ float s_max;
  __shared__ float s_red[32];
  if (threadIdx.x < kArgmaxBlocks) {
    s_val[threadIdx.x] = b_max[threadIdx.x];
    s_idx[threadIdx.x] = b_idx[threadIdx.x];
  }
  __syncthreads();
  for (uint32_t off = kArgmaxBlocks / 2; off > 0; off >>= 1) {
    if (threadIdx.x < off) {
      const float ov = s_val[threadIdx.x + off];
      const int32_t oi = s_idx[threadIdx.x + off];
      if (ov > s_val[threadIdx.x] ||
          (ov == s_val[threadIdx.x] && oi < s_idx[threadIdx.x])) {
        s_val[threadIdx.x] = ov;
        s_idx[threadIdx.x] = oi;
      }
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    *out_idx = s_idx[0];
    s_max = s_val[0];
    if (!compute_prob && out_prob != nullptr)
      *out_prob = 1.0F;
  }
  if (!compute_prob || out_prob == nullptr)
    return;
  __syncthreads();
  const float mv = s_max;
  float sum_e = 0.0F;
  for (uint32_t i = threadIdx.x; i < n; i += blockDim.x) {
    const float d = logits[i] - mv;
    if (d > -20.0F)
      sum_e += expf(d);
  }
  sum_e = BlockSum(sum_e, s_red);
  if (threadIdx.x == 0)
    *out_prob = 1.0F / sum_e;
}

__global__ void ConvSnapKernel(const float* x, float* state, float* snaps,
                               const float* w, float* out, uint32_t channels,
                               uint32_t n) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= channels)
    return;
  float s0 = state[c];
  float s1 = state[channels + c];
  float s2 = state[2 * channels + c];
  const float* wc = w + static_cast<size_t>(c) * 4;
  for (uint32_t t = 0; t < n; ++t) {
    const float xv = x[static_cast<size_t>(t) * channels + c];
    const float y = wc[0] * s0 + wc[1] * s1 + wc[2] * s2 + wc[3] * xv;
    out[static_cast<size_t>(t) * channels + c] = y / (1.0F + expf(-y));
    s0 = s1;
    s1 = s2;
    s2 = xv;
    if (t + 1 < n) {
      float* dst = snaps + static_cast<size_t>(t) * 3 * channels;
      dst[c] = s0;
      dst[channels + c] = s1;
      dst[2 * channels + c] = s2;
    }
  }
  state[c] = s0;
  state[channels + c] = s1;
  state[2 * channels + c] = s2;
}

// One block of 128 threads per (token, head) row.
__global__ void KdaPrepKernel(float* q, float* k, const float* f,
                              const float* dt_b, const float* a, float* g,
                              float* beta, uint32_t heads, float lower_bound) {
  __shared__ float red[32];
  const uint32_t row = blockIdx.x;  // token * heads + head
  const uint32_t h = row % heads;
  const size_t i = static_cast<size_t>(row) * kKdaDim + threadIdx.x;
  const uint32_t c = h * kKdaDim + threadIdx.x;  // channel within the token
  const float qv = q[i];
  const float kv = k[i];
  const float qs = BlockSum(qv * qv, red);
  const float ks = BlockSum(kv * kv, red);
  // ggml: rms_norm(x, eps / n) / sqrt(n) == x / sqrt(sum x^2 + eps)
  constexpr float kL2Eps = 1e-6F;
  constexpr float dim = static_cast<float>(kKdaDim);
  q[i] = qv / sqrtf(qs / dim + kL2Eps / dim) * (1.0F / sqrtf(dim));
  k[i] = kv / sqrtf(ks / dim + kL2Eps / dim) * (1.0F / sqrtf(dim));
  g[i] = lower_bound * Sigmoid(-((f[i] + dt_b[c]) * a[h]));
  if (threadIdx.x == 0)
    beta[row] = Sigmoid(beta[row]);
}

// One block of 128 threads per head; thread j keeps state row j (column j
// of S) in registers across the tokens.
__global__ void KdaScanKernel(float* state, const float* q, const float* k,
                              const float* v, const float* g, const float* beta,
                              float* out, uint32_t heads, uint32_t n) {
  __shared__ float sk[kKdaDim];
  __shared__ float sq[kKdaDim];
  __shared__ float sg[kKdaDim];
  const uint32_t h = blockIdx.x;
  const uint32_t j = threadIdx.x;
  float* row = state + (static_cast<size_t>(h) * kKdaDim + j) * kKdaDim;
  float r[kKdaDim];
  for (int i = 0; i < kKdaDim; ++i)
    r[i] = row[i];
  for (uint32_t t = 0; t < n; ++t) {
    const size_t base = (static_cast<size_t>(t) * heads + h) * kKdaDim;
    __syncthreads();
    sk[j] = k[base + j];
    sq[j] = q[base + j];
    sg[j] = expf(g[base + j]);
    __syncthreads();
    float dot = 0.0F;
    for (int i = 0; i < kKdaDim; ++i) {
      r[i] = r[i] * sg[i];
      dot += r[i] * sk[i];
    }
    const float delta =
        (v[base + j] - dot) * beta[static_cast<size_t>(t) * heads + h];
    float o = 0.0F;
    for (int i = 0; i < kKdaDim; ++i) {
      r[i] += delta * sk[i];
      o += r[i] * sq[i];
    }
    out[base + j] = o * (1.0F / sqrtf(static_cast<float>(kKdaDim)));
  }
  for (int i = 0; i < kKdaDim; ++i)
    row[i] = r[i];
}

__global__ void KdaScanSnapKernel(float* state, float* snaps, const float* q,
                                  const float* k, const float* v,
                                  const float* g, const float* beta, float* out,
                                  uint32_t heads, uint32_t n) {
  __shared__ float sq[kKdaDim];
  __shared__ float sk[kKdaDim];
  __shared__ float sg[kKdaDim];
  const uint32_t h = blockIdx.x;
  const int j = static_cast<int>(threadIdx.x);
  const size_t head_stride = static_cast<size_t>(kKdaDim) * kKdaDim;
  const size_t snap_stride = static_cast<size_t>(heads) * head_stride;
  float* row = state + (static_cast<size_t>(h) * kKdaDim + j) * kKdaDim;
  float r[kKdaDim];
  for (int i = 0; i < kKdaDim; ++i)
    r[i] = row[i];
  for (uint32_t t = 0; t < n; ++t) {
    const size_t base = (static_cast<size_t>(t) * heads + h) * kKdaDim;
    sq[j] = q[base + j];
    sk[j] = k[base + j];
    sg[j] = expf(g[base + j]);
    __syncthreads();
    float dot = 0.0F;
    for (int i = 0; i < kKdaDim; ++i) {
      r[i] *= sg[i];
      dot += r[i] * sk[i];
    }
    const float delta =
        (v[base + j] - dot) * beta[static_cast<size_t>(t) * heads + h];
    float o = 0.0F;
    for (int i = 0; i < kKdaDim; ++i) {
      r[i] += delta * sk[i];
      o += r[i] * sq[i];
    }
    out[base + j] = o * (1.0F / sqrtf(static_cast<float>(kKdaDim)));
    if (t + 1 < n) {
      float* dst = snaps + static_cast<size_t>(t) * snap_stride +
                   (static_cast<size_t>(h) * kKdaDim + j) * kKdaDim;
      for (int i = 0; i < kKdaDim; ++i)
        dst[i] = r[i];
    }
    __syncthreads();
  }
  for (int i = 0; i < kKdaDim; ++i)
    row[i] = r[i];
}

// Chunked KDA: the recurrence of KdaScanKernel over kKdaChunk tokens at a
// time in the WY form. With G the per-channel cumulative log decay inside
// the chunk (G[s] = g[0] + ... + g[s]) and S0 the state entering it:
//   U[s] = beta_s (v_s - S0 (k_s e^G[s]) - sum_{r<s} A[s][r] U[r]),
//     A[s][r] = sum_i k_s,i k_r,i e^(G[s]i - G[r]i)
//   o_t  = S0 (q_t e^G[t]) + sum_{s<=t} P[t][s] U[s],
//     P[t][s] = sum_i q_t,i k_s,i e^(G[t]i - G[s]i)
//   S    = S0 diag(e^G[last]) + sum_s U[s] (k_s e^(G[last] - G[s]))^T
// P and A factor as (q_t e^G[t]) . (k_s e^-G[s]): within a 16-token chunk
// |G| <= 16 * 5 = 80, so e^-G stays below 2^116, inside FP32's range. State
// rows (value index j) evolve independently, so a head splits into
// kKdaRowBlocks blocks of kKdaRows rows; each block recomputes A and P.
// Thread (row, part) keeps state row j, keys part + kKdaParts * ii, in
// registers. Rows of 128 are padded to 129 floats against bank conflicts.
constexpr int kKdaChunk = 16;
constexpr int kKdaRows = 32;
constexpr int kKdaRowBlocks = kKdaDim / kKdaRows;
constexpr int kKdaParts = 256 / kKdaRows;      // 8 threads per row
constexpr int kKdaKeys = kKdaDim / kKdaParts;  // 16 keys per thread
constexpr int kKdaPitch = kKdaDim + 1;

__global__ void __launch_bounds__(256)
    KdaChunkKernel(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out,
                   uint32_t heads, uint32_t n) {
  __shared__ float sk[kKdaChunk][kKdaPitch];
  __shared__ float sg[kKdaChunk][kKdaPitch];   // cumulative log decay G
  __shared__ float skg[kKdaChunk][kKdaPitch];  // k e^G, then k e^(G[last] - G)
  __shared__ float sqg[kKdaChunk][kKdaPitch];  // q e^G (q before the prefix)
  __shared__ float skn[kKdaChunk][kKdaPitch];  // k e^-G
  __shared__ float sv[kKdaChunk][kKdaRows];
  __shared__ float su[kKdaChunk][kKdaRows];  // U = T B
  __shared__ float sa[kKdaChunk][kKdaChunk];
  __shared__ float sp[kKdaChunk][kKdaChunk];
  __shared__ float stt[kKdaChunk][kKdaChunk];  // T = (I + diag(beta) A)^-1
  __shared__ float spt[kKdaChunk][kKdaChunk];  // P T
  __shared__ float sb[kKdaChunk][kKdaRows];    // beta (v - S0 k e^G)
  __shared__ float so[kKdaChunk][kKdaRows];    // S0 (q e^G)
  __shared__ float sbeta[kKdaChunk];
  const uint32_t h = blockIdx.x;
  const int tid = static_cast<int>(threadIdx.x);
  const int jl = tid / kKdaParts;
  const int j = static_cast<int>(blockIdx.y) * kKdaRows + jl;
  const int part = tid % kKdaParts;
  const bool lead = part == 0;
  float* row = state + (static_cast<size_t>(h) * kKdaDim + j) * kKdaDim;
  float st[kKdaKeys];  // keys part + kKdaParts * ii
  for (int ii = 0; ii < kKdaKeys; ++ii)
    st[ii] = row[part + kKdaParts * ii];
  const float out_scale = 1.0F / sqrtf(static_cast<float>(kKdaDim));
  for (uint32_t c0 = 0; c0 < n; c0 += kKdaChunk) {
    const int cnt =
        static_cast<int>(min(static_cast<uint32_t>(kKdaChunk), n - c0));
    __syncthreads();
    for (int e = tid; e < kKdaChunk * kKdaDim; e += 256) {
      const int s = e / kKdaDim;
      const int d = e % kKdaDim;
      const bool live = s < cnt;
      const size_t at =
          ((static_cast<size_t>(c0) + s) * heads + h) * kKdaDim + d;
      sqg[s][d] = live ? q[at] : 0.0F;
      sk[s][d] = live ? k[at] : 0.0F;
      sg[s][d] = live ? g[at] : 0.0F;
    }
    for (int e = tid; e < kKdaChunk * kKdaRows; e += 256) {
      const int s = e / kKdaRows;
      const int r = e % kKdaRows;
      sv[s][r] = s < cnt
                     ? v[((static_cast<size_t>(c0) + s) * heads + h) * kKdaDim +
                         blockIdx.y * kKdaRows + r]
                     : 0.0F;
    }
    if (tid < kKdaChunk) {
      sbeta[tid] =
          tid < cnt ? beta[(static_cast<size_t>(c0) + tid) * heads + h] : 0.0F;
    }
    __syncthreads();
    if (tid < kKdaDim) {  // prefix sums of the log decay, per channel
      float acc = 0.0F;
      for (int s = 0; s < kKdaChunk; ++s) {
        acc += sg[s][tid];
        sg[s][tid] = acc;
        const float e = expf(acc);
        skg[s][tid] = sk[s][tid] * e;
        skn[s][tid] = sk[s][tid] / e;
        sqg[s][tid] *= e;
      }
    }
    __syncthreads();
    {  // P[t][s] (s <= t) and A[t][s] (s < t)
      const int t = tid / kKdaChunk;
      const int s = tid % kKdaChunk;
      float p = 0.0F;
      float a = 0.0F;
      if (s <= t) {
        for (int d = 0; d < kKdaDim; ++d) {
          p += sqg[t][d] * skn[s][d];
          a += skg[t][d] * skn[s][d];
        }
      }
      sp[t][s] = p;
      sa[t][s] = s < t ? a : 0.0F;
    }
    // S0 (k_s e^G[s]) and S0 (q_t e^G[t]) for row j, parts summed.
    for (int s = 0; s < kKdaChunk; ++s) {
      float w = 0.0F;
      float o = 0.0F;
      for (int ii = 0; ii < kKdaKeys; ++ii) {
        w += st[ii] * skg[s][part + kKdaParts * ii];
        o += st[ii] * sqg[s][part + kKdaParts * ii];
      }
      for (int m = 1; m < kKdaParts; m <<= 1) {
        w += __shfl_xor(w, m);
        o += __shfl_xor(o, m);
      }
      if (lead) {
        sb[s][jl] = sbeta[s] * (sv[s][jl] - w);
        so[s][jl] = o;
      }
    }
    __syncthreads();
    if (tid < kKdaChunk) {  // column c of T by forward substitution
      const int c = tid;
      float col[kKdaChunk];
      for (int s = 0; s < kKdaChunk; ++s) {
        float acc = 0.0F;
        for (int r = c; r < s; ++r)
          acc += sa[s][r] * col[r];
        col[s] = (s == c ? 1.0F : 0.0F) - (s > c ? sbeta[s] * acc : 0.0F);
        stt[s][c] = col[s];
      }
    }
    __syncthreads();
    {  // P T (both lower triangular)
      const int t = tid / kKdaChunk;
      const int c = tid % kKdaChunk;
      float acc = 0.0F;
      for (int r = c; r <= t; ++r)
        acc += sp[t][r] * stt[r][c];
      spt[t][c] = acc;
    }
    __syncthreads();
    // U = T B and o = S0 q e^G + (P T) B, kKdaRows columns by 16 rows.
    for (int e = tid; e < kKdaChunk * kKdaRows; e += 256) {
      const int t = e / kKdaRows;
      const int col = e % kKdaRows;
      float u = 0.0F;
      float o = so[t][col];
      for (int r = 0; r <= t; ++r) {
        u += stt[t][r] * sb[r][col];
        o += spt[t][r] * sb[r][col];
      }
      su[t][col] = u;
      if (t < cnt) {
        out[((static_cast<size_t>(c0) + t) * heads + h) * kKdaDim +
            blockIdx.y * kKdaRows + col] = o * out_scale;
      }
    }
    // k e^(G[last] - G) for the state update (skg is free again).
    const int last = cnt - 1;
    for (int e = tid; e < kKdaChunk * kKdaDim; e += 256) {
      const int s = e / kKdaDim;
      const int d = e % kKdaDim;
      skg[s][d] = sk[s][d] * expf(sg[last][d] - sg[s][d]);
    }
    __syncthreads();
    for (int ii = 0; ii < kKdaKeys; ++ii) {
      const int key = part + kKdaParts * ii;
      float acc = st[ii] * expf(sg[last][key]);
      for (int s = 0; s < cnt; ++s)
        acc += su[s][jl] * skg[s][key];
      st[ii] = acc;
    }
  }
  for (int ii = 0; ii < kKdaKeys; ++ii)
    row[part + kKdaParts * ii] = st[ii];
}

__global__ void KdaOutKernel(const float* o, const float* gate, const float* w,
                             float* out, float eps) {
  __shared__ float red[32];
  const size_t i = static_cast<size_t>(blockIdx.x) * kKdaDim + threadIdx.x;
  const float v = o[i];
  const float ss = BlockSum(v * v, red);
  const float inv = 1.0F / sqrtf(ss / kKdaDim + eps);
  out[i] = v * inv * w[threadIdx.x] * Sigmoid(gate[i]);
}

// One block of 512 threads per (head, query): blockIdx.x the head, blockIdx.y
// the query. Vectorized float4 QK dots + 1-thread-per-dim PV accumulation.
__global__ void __launch_bounds__(512)
    MlaAttnKernel(const float* q_all, const float* cache,
                  const int32_t* cells_all, const uint32_t* n_cells,
                  uint32_t max_cells, float scale, float* scores,
                  float* out_all, uint32_t heads) {
  __shared__ float red[32];
  __shared__ float sq[kLatent];
  const uint32_t h = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const size_t qrow = static_cast<size_t>(t) * heads + h;
  const float* q = q_all + qrow * kLatent;
  const int32_t* cells = cells_all + static_cast<size_t>(t) * max_cells;
  const uint32_t n = n_cells[t];
  sq[threadIdx.x] = q[threadIdx.x];
  __syncthreads();
  float* sc = scores + qrow * max_cells;
  // One wave per attended cell; 32 lanes x float4 = 128 floats/step (4 steps).
  const int lane = static_cast<int>(threadIdx.x) % warpSize;
  const uint32_t waves = blockDim.x / warpSize;
  const auto* sq4 = reinterpret_cast<const float4*>(sq);
  for (uint32_t c = threadIdx.x / warpSize; c < n; c += waves) {
    const auto* row4 = reinterpret_cast<const float4*>(
        cache + static_cast<size_t>(cells[c]) * kLatent);
    float dot = 0.0F;
    for (int i = lane; i < kLatent / 4; i += warpSize) {
      const float4 a = sq4[i];
      const float4 b = row4[i];
      dot += a.x * b.x + a.y * b.y + a.z * b.z + a.w * b.w;
    }
    for (int o = warpSize / 2; o > 0; o >>= 1)
      dot += __shfl_xor(dot, o);
    if (lane == 0)
      sc[c] = dot * scale;
  }
  __syncthreads();
  float m = -INFINITY;
  for (uint32_t c = threadIdx.x; c < n; c += blockDim.x)
    m = fmaxf(m, sc[c]);
  m = BlockMax(m, red);
  float s = 0.0F;
  for (uint32_t c = threadIdx.x; c < n; c += blockDim.x) {
    const float e = expf(sc[c] - m);
    sc[c] = e;
    s += e;
  }
  const float inv = 1.0F / BlockSum(s, red);
  __syncthreads();
  float* out = out_all + qrow * kLatent;
  const uint32_t i = threadIdx.x;
  float acc = 0.0F;
  for (uint32_t c = 0; c < n; ++c) {
    acc += sc[c] * cache[static_cast<size_t>(cells[c]) * kLatent + i];
  }
  out[i] = acc * inv;
}

// Prefill MLA attention: one block of 512 threads per query covers all 64
// heads, 8 threads per head, thread part p owning dims p, p + 8, ... of the
// latent. Attended cache rows are staged in shared memory kTile at a time and
// read once per query for every head; the softmax is online.
constexpr int kAttnHeads = 64;
constexpr int kAttnParts = 8;
constexpr int kAttnDims = kLatent / kAttnParts;  // 64 per thread
constexpr int kAttnTile = 16;

__global__ void __launch_bounds__(kAttnHeads* kAttnParts)
    MlaAttnTiledKernel(const float* q_all, const float* cache,
                       const int32_t* cells_all, const uint32_t* n_cells,
                       uint32_t max_cells, float scale, float* out_all) {
  __shared__ float rows[kAttnTile][kLatent];
  const uint32_t t = blockIdx.x;
  const int h = static_cast<int>(threadIdx.x) / kAttnParts;
  const int part = static_cast<int>(threadIdx.x) % kAttnParts;
  const size_t qrow = static_cast<size_t>(t) * kAttnHeads + h;
  const float* q = q_all + qrow * kLatent;
  const int32_t* cells = cells_all + static_cast<size_t>(t) * max_cells;
  const uint32_t n = n_cells[t];
  float qr[kAttnDims];
  float acc[kAttnDims];
  for (int i = 0; i < kAttnDims; ++i) {
    qr[i] = q[i * kAttnParts + part];
    acc[i] = 0.0F;
  }
  float m = -INFINITY;
  float l = 0.0F;
  for (uint32_t base = 0; base < n; base += kAttnTile) {
    const uint32_t count = min(static_cast<uint32_t>(kAttnTile), n - base);
    __syncthreads();
    for (uint32_t i = threadIdx.x; i < count * kLatent; i += blockDim.x) {
      const uint32_t c = i / kLatent;
      const uint32_t d = i % kLatent;
      rows[c][d] = cache[static_cast<size_t>(cells[base + c]) * kLatent + d];
    }
    __syncthreads();
    float s[kAttnTile];
    float tile_max = -INFINITY;
    for (int c = 0; c < kAttnTile; ++c) {
      float dot = 0.0F;
      if (static_cast<uint32_t>(c) < count) {
        for (int i = 0; i < kAttnDims; ++i) {
          dot += qr[i] * rows[c][i * kAttnParts + part];
        }
      }
      for (int o = 1; o < kAttnParts; o <<= 1)
        dot += __shfl_xor(dot, o);
      s[c] = static_cast<uint32_t>(c) < count ? dot * scale : -INFINITY;
      tile_max = fmaxf(tile_max, s[c]);
    }
    const float m_new = fmaxf(m, tile_max);
    const float alpha = expf(m - m_new);
    l *= alpha;
    for (int i = 0; i < kAttnDims; ++i)
      acc[i] *= alpha;
    for (int c = 0; c < kAttnTile; ++c) {
      if (static_cast<uint32_t>(c) >= count)
        break;
      const float p = expf(s[c] - m_new);
      l += p;
      for (int i = 0; i < kAttnDims; ++i) {
        acc[i] += p * rows[c][i * kAttnParts + part];
      }
    }
    m = m_new;
  }
  float* out = out_all + qrow * kLatent;
  const float inv = 1.0F / l;
  for (int i = 0; i < kAttnDims; ++i)
    out[i * kAttnParts + part] = acc[i] * inv;
}

__device__ __forceinline__ float KpoolH2F(uint16_t h) {
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

// One thread per (pool, channel): blockIdx.y the pool offset.
__global__ void KpoolPoolKernel(const uint16_t* keys, const uint16_t* gates,
                                const float* ape, float* pooled, uint32_t first,
                                uint32_t kpool, uint32_t dim) {
  const uint32_t c = blockIdx.x * blockDim.x + threadIdx.x;
  if (c >= dim)
    return;
  const uint32_t pool = first + blockIdx.y;
  const size_t base = static_cast<size_t>(pool) * kpool;
  float m = -INFINITY;
  for (uint32_t j = 0; j < kpool; ++j) {
    m = fmaxf(m, KpoolH2F(gates[(base + j) * dim + c]) + ape[j * dim + c]);
  }
  float sum = 0.0F;
  float acc = 0.0F;
  for (uint32_t j = 0; j < kpool; ++j) {
    const float e =
        expf(KpoolH2F(gates[(base + j) * dim + c]) + ape[j * dim + c] - m);
    sum += e;
    acc += e * KpoolH2F(keys[(base + j) * dim + c]);
  }
  pooled[static_cast<size_t>(pool) * dim + c] = acc / sum;
}

typedef __attribute__((__vector_size__(16 * sizeof(__fp16)))) __fp16 kpool_h16;
typedef __attribute__((__vector_size__(8 * sizeof(float)))) float kpool_f8;

constexpr uint32_t kKpoolHeads = 32;
constexpr uint32_t kKpoolDim = 128;
constexpr uint32_t kKpoolWmmaN = 16;
constexpr uint32_t kKpoolTile = 64;
constexpr uint32_t kKpoolThreads = 512;
constexpr uint32_t kKpoolPools = kKpoolThreads / 32 * kKpoolWmmaN;
static_assert(kKpoolHeads * kKpoolDim == 2 * 4 * kKpoolThreads,
              "each thread stages two float4 of a query");

__device__ __forceinline__ uint16_t KpoolF2H(float x) {
  const float s = fminf(fmaxf(x, -65504.0F), 65504.0F);
  return __builtin_bit_cast(uint16_t, static_cast<_Float16>(s));
}

__device__ __forceinline__ uint2 KpoolF2H4(float4 v) {
  return make_uint2(KpoolF2H(v.x) | static_cast<uint32_t>(KpoolF2H(v.y)) << 16,
                    KpoolF2H(v.z) | static_cast<uint32_t>(KpoolF2H(v.w)) << 16);
}

__device__ __forceinline__ kpool_h16 KpoolLd16(const uint16_t* base, int row,
                                               int ld, int col) {
  const uint4* p = reinterpret_cast<const uint4*>(base + row * ld + col);
  kpool_h16 f;
  reinterpret_cast<uint4*>(&f)[0] = p[0];
  reinterpret_cast<uint4*>(&f)[1] = p[1];
  return f;
}

__global__ void __launch_bounds__(kKpoolThreads)
    KpoolScoresWmmaKernel(const float* __restrict__ q_all,
                          const float* __restrict__ w_all,
                          const float* __restrict__ pooled, uint32_t n_pool,
                          float scale, float* __restrict__ scores,
                          uint32_t stride, uint32_t n) {
  __shared__
      __attribute__((aligned(16))) uint16_t sQ[2][kKpoolHeads * kKpoolDim];
  __shared__ float sW[2][kKpoolHeads];

  const uint32_t tid = threadIdx.x;
  const int ll = static_cast<int>(tid & 15);
  const int half = static_cast<int>((tid >> 4) & 1);
  const uint32_t pool = blockIdx.x * kKpoolPools + tid / 32 * kKpoolWmmaN +
                        static_cast<uint32_t>(ll);
  const uint32_t t0 = blockIdx.y * kKpoolTile;
  const uint32_t t1 = min(t0 + kKpoolTile, n);

  kpool_h16 bf[8];
  {
    const float4* k = reinterpret_cast<const float4*>(
        pooled + static_cast<size_t>(pool) * kKpoolDim);
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      uint2 lo = make_uint2(0, 0), hi = lo, lo2 = lo, hi2 = lo;
      if (pool < n_pool) {
        lo = KpoolF2H4(k[4 * kt]);
        hi = KpoolF2H4(k[4 * kt + 1]);
        lo2 = KpoolF2H4(k[4 * kt + 2]);
        hi2 = KpoolF2H4(k[4 * kt + 3]);
      }
      reinterpret_cast<uint4*>(&bf[kt])[0] = make_uint4(lo.x, lo.y, hi.x, hi.y);
      reinterpret_cast<uint4*>(&bf[kt])[1] =
          make_uint4(lo2.x, lo2.y, hi2.x, hi2.y);
    }
  }

  float4 next_q0, next_q1;
  float next_w = 0.0F;
  const auto load_query = [&](uint32_t t) {
    const float4* q = reinterpret_cast<const float4*>(
        q_all + static_cast<size_t>(t) * kKpoolHeads * kKpoolDim);
    next_q0 = q[tid];
    next_q1 = q[tid + kKpoolThreads];
    if (tid < kKpoolHeads)
      next_w = w_all[static_cast<size_t>(t) * kKpoolHeads + tid];
  };
  const auto stage_query = [&](uint32_t buf) {
    uint2* o = reinterpret_cast<uint2*>(sQ[buf]);
    o[tid] = KpoolF2H4(next_q0);
    o[tid + kKpoolThreads] = KpoolF2H4(next_q1);
    if (tid < kKpoolHeads)
      sW[buf][tid] = next_w;
  };
  load_query(t0);
  stage_query(0);
  __syncthreads();

  for (uint32_t t = t0; t < t1; ++t) {
    const uint32_t cur = (t - t0) & 1U;
    const bool more = t + 1 < t1;
    if (more)
      load_query(t + 1);
    kpool_f8 d0 = kpool_f8{0, 0, 0, 0, 0, 0, 0, 0};
    kpool_f8 d1 = d0;
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const kpool_h16 af0 = KpoolLd16(sQ[cur], ll, 128, 16 * kt);
      const kpool_h16 af1 = KpoolLd16(sQ[cur], 16 + ll, 128, 16 * kt);
      d0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af0, bf[kt], d0);
      d1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af1, bf[kt], d1);
    }
    float acc = 0.0F;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      acc += fmaxf(d0[r], 0.0F) * sW[cur][2 * r + half];
      acc += fmaxf(d1[r], 0.0F) * sW[cur][16 + 2 * r + half];
    }
    const uint32_t other_u = __builtin_amdgcn_permlanex16(
        __builtin_bit_cast(uint32_t, acc), __builtin_bit_cast(uint32_t, acc),
        0x76543210U, 0xfedcba98U, false, false);
    acc += __builtin_bit_cast(float, other_u);
    if (half == 0 && pool < n_pool)
      scores[static_cast<size_t>(t) * stride + pool] = acc * scale;
    if (more)
      stage_query(cur ^ 1U);
    __syncthreads();
  }
}

// One wave per pool; blockIdx.y is the query. q and w are staged in shared
// memory (heads * dim <= 4096).
__global__ void KpoolScoresKernel(const float* q_all, const float* w_all,
                                  const float* pooled, uint32_t n_pool,
                                  uint32_t heads, uint32_t dim, float scale,
                                  float* scores, uint32_t stride) {
  __shared__ float sq[4096];
  __shared__ float sw[64];
  const uint32_t t = blockIdx.y;
  const float* q = q_all + static_cast<size_t>(t) * heads * dim;
  const float* w = w_all + static_cast<size_t>(t) * heads;
  for (uint32_t i = threadIdx.x; i < heads * dim; i += blockDim.x)
    sq[i] = q[i];
  for (uint32_t i = threadIdx.x; i < heads; i += blockDim.x)
    sw[i] = w[i];
  __syncthreads();
  const int lane = threadIdx.x % warpSize;
  const uint32_t p =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (p >= n_pool)
    return;
  const float* k = pooled + static_cast<size_t>(p) * dim;
  float score = 0.0F;
  for (uint32_t h = 0; h < heads; ++h) {
    float dot = 0.0F;
    for (uint32_t i = lane; i < dim; i += warpSize)
      dot += sq[h * dim + i] * k[i];
    for (int o = warpSize / 2; o > 0; o >>= 1)
      dot += __shfl_xor(dot, o);
    score += fmaxf(dot, 0.0F) * sw[h];
  }
  if (lane == 0)
    scores[static_cast<size_t>(t) * stride + p] = score * scale;
}

constexpr uint32_t kKpoolLanes = 32;
constexpr uint32_t kKpoolPerLane = kKpoolDim / kKpoolLanes;
constexpr uint32_t kKpoolPoolsPerWave = 4;

struct KpoolLaneQuery {
  float q[kKpoolHeads][kKpoolPerLane];
  float w[kKpoolHeads];
};

__device__ __forceinline__ float KpoolLaneScore(const KpoolLaneQuery& query,
                                                const float* key) {
  float k[kKpoolPerLane];
#pragma unroll
  for (uint32_t j = 0; j < kKpoolPerLane; ++j)
    k[j] = key[j * kKpoolLanes];
  float score = 0.0F;
#pragma unroll
  for (uint32_t h = 0; h < kKpoolHeads; ++h) {
    float dot = 0.0F;
#pragma unroll
    for (uint32_t j = 0; j < kKpoolPerLane; ++j)
      dot += query.q[h][j] * k[j];
#pragma unroll
    for (int o = kKpoolLanes / 2; o > 0; o >>= 1)
      dot += XorLaneOps(dot, o);
    score += fmaxf(dot, 0.0F) * query.w[h];
  }
  return score;
}

__device__ __forceinline__ void KpoolScoreBlockPools(
    const float* q, const float* w, const float* pooled, uint32_t n_pool,
    float scale, float* scores) {
  const uint32_t lane = threadIdx.x % kKpoolLanes;
  const uint32_t wave = threadIdx.x / kKpoolLanes;
  const uint32_t waves = blockDim.x / kKpoolLanes;
  if (blockIdx.x * kKpoolPoolsPerWave * waves >= n_pool)
    return;
  KpoolLaneQuery query;
#pragma unroll
  for (uint32_t h = 0; h < kKpoolHeads; ++h) {
#pragma unroll
    for (uint32_t j = 0; j < kKpoolPerLane; ++j)
      query.q[h][j] = q[h * kKpoolDim + j * kKpoolLanes + lane];
    query.w[h] = w[h];
  }
  for (uint32_t j = 0; j < kKpoolPoolsPerWave; ++j) {
    const uint32_t p = (blockIdx.x * kKpoolPoolsPerWave + j) * waves + wave;
    if (p >= n_pool)
      return;
    const float score = KpoolLaneScore(
        query, pooled + static_cast<size_t>(p) * kKpoolDim + lane);
    if (lane == 0)
      scores[p] = score * scale;
  }
}

__global__ void KpoolScoresLaneKernel(const float* q_all, const float* w_all,
                                      const float* pooled, uint32_t n_pool,
                                      float scale, float* scores,
                                      uint32_t stride) {
  const size_t t = blockIdx.y;
  KpoolScoreBlockPools(q_all + t * kKpoolHeads * kKpoolDim,
                       w_all + t * kKpoolHeads, pooled, n_pool, scale,
                       scores + t * stride);
}

bool KpoolLaneShape(uint32_t heads, uint32_t dim) {
  return heads == kKpoolHeads && dim == kKpoolDim &&
         WaveSize() == static_cast<int>(kKpoolLanes);
}

unsigned KpoolLaneBlocks(uint32_t pools) {
  const unsigned per_block = kKpoolPoolsPerWave * kBlock / kKpoolLanes;
  return (pools + per_block - 1) / per_block;
}

// Order-preserving map of a float to an unsigned key.
__device__ uint32_t FloatKey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000U) != 0 ? ~u : u | 0x80000000U;
}

// Exclusive rank of `flag` among the block's threads in thread order, and
// the block's total in *total. Every thread of the block calls it.
__device__ uint32_t BlockRank(bool flag, uint32_t* warp_counts,
                              uint32_t* total) {
  const uint32_t lane = threadIdx.x % warpSize;
  const uint32_t warp = threadIdx.x / warpSize;
  const uint64_t bits = __ballot(flag);
  if (lane == 0)
    warp_counts[warp] = static_cast<uint32_t>(__popcll(bits));
  __syncthreads();
  uint32_t before = 0;
  uint32_t sum = 0;
  for (uint32_t w = 0; w < blockDim.x / warpSize; ++w) {
    before += w < warp ? warp_counts[w] : 0U;
    sum += warp_counts[w];
  }
  __syncthreads();
  *total = sum;
  return before +
         static_cast<uint32_t>(__popcll(bits & ((uint64_t{1} << lane) - 1U)));
}

// Writes the cells of the `top` best-scored of n_pool pools (all of them
// when n_pool <= top) in ascending pool order and returns the pool count.
// Radix-selects the top-th largest key MSB first, then keeps the pools above
// it and the lowest-indexed ties. The order is fixed so attention sums its
// cells the same way on every run and in the batched and single-position
// kernels.
__device__ uint32_t SelectTopPools(const float* scores, uint32_t n_pool,
                                   uint32_t top, uint32_t kpool,
                                   int32_t* cells) {
  __shared__ uint32_t count;
  __shared__ uint32_t warp_counts[32];
  if (n_pool <= top) {
    const uint32_t m = n_pool * kpool;
    for (uint32_t i = threadIdx.x; i < m; i += blockDim.x)
      cells[i] = static_cast<int32_t>(i);
    return n_pool;
  }
  uint32_t prefix = 0;
  uint32_t remaining = top;  // rank of the wanted key among prefix matches
  for (int bit = 31; bit >= 0; --bit) {
    const uint32_t mask_hi = bit == 31 ? 0U : ~((1U << (bit + 1)) - 1U);
    if (threadIdx.x == 0)
      count = 0;
    __syncthreads();
    uint32_t local = 0;
    for (uint32_t p = threadIdx.x; p < n_pool; p += blockDim.x) {
      const uint32_t key = FloatKey(scores[p]);
      if ((key & mask_hi) == prefix && (key & (1U << bit)) != 0)
        ++local;
    }
    atomicAdd(&count, local);
    __syncthreads();
    const uint32_t ones = count;
    __syncthreads();
    if (ones >= remaining)
      prefix |= 1U << bit;
    else
      remaining -= ones;
  }
  // prefix is the top-th largest key; the first `remaining` ties are kept.
  uint32_t ties = 0;
  uint32_t emitted = 0;
  for (uint32_t base = 0; base < n_pool; base += blockDim.x) {
    const uint32_t p = base + threadIdx.x;
    const uint32_t key = p < n_pool ? FloatKey(scores[p]) : 0U;
    const bool tie = p < n_pool && key == prefix;
    uint32_t tie_total = 0;
    const uint32_t tie_rank = BlockRank(tie, warp_counts, &tie_total);
    const bool keep =
        p < n_pool && (key > prefix || (tie && ties + tie_rank < remaining));
    uint32_t keep_total = 0;
    const uint32_t slot = emitted + BlockRank(keep, warp_counts, &keep_total);
    if (keep) {
      for (uint32_t j = 0; j < kpool; ++j)
        cells[slot * kpool + j] = static_cast<int32_t>(p * kpool + j);
    }
    ties += tie_total;
    emitted += keep_total;
  }
  return top;
}

// One block per query: the selected pools, then the tail.
__global__ void KpoolSelectKernel(const float* scores_all, uint32_t stride,
                                  uint32_t pos0, uint32_t top, uint32_t kpool,
                                  int tail, int32_t* cells_all,
                                  uint32_t max_cells, uint32_t* n_cells) {
  const uint32_t t = blockIdx.x;
  const uint32_t pos = pos0 + t;
  const uint32_t n_pool = (pos + 1) / kpool;
  const uint32_t tail_begin = tail != 0 ? n_pool * kpool : pos + 1;
  const float* scores = scores_all + static_cast<size_t>(t) * stride;
  int32_t* cells = cells_all + static_cast<size_t>(t) * max_cells;
  const uint32_t selected = SelectTopPools(scores, n_pool, top, kpool, cells);
  __syncthreads();
  const uint32_t m = selected * kpool;
  for (uint32_t i = tail_begin + threadIdx.x; i <= pos; i += blockDim.x) {
    cells[m + i - tail_begin] = static_cast<int32_t>(i);
  }
  if (threadIdx.x == 0)
    n_cells[t] = m + (pos + 1 - tail_begin);
}

// Device-position single-token MLA/indexer cache write + pool update.
__global__ void MlaCacheWritePosKernel(const float* kv_norm, float* cache,
                                       uint16_t* cache_f16,
                                       const float* ik_norm, uint16_t* idx_keys,
                                       const float* ig, uint16_t* idx_gates,
                                       const float* ape, float* idx_pooled,
                                       const uint32_t* d_pos, uint32_t lat,
                                       uint32_t ih, uint32_t kpool) {
  const uint32_t pos = *d_pos;
  const uint32_t tid = threadIdx.x;
  for (uint32_t i = tid; i < lat; i += blockDim.x) {
    const float v = kv_norm[i];
    if (cache != nullptr)
      cache[static_cast<size_t>(pos) * lat + i] = v;
    if (cache_f16 != nullptr)
      cache_f16[static_cast<size_t>(pos) * lat + i] = KpoolF2H(v);
  }
  for (uint32_t i = tid; i < ih; i += blockDim.x) {
    idx_keys[static_cast<size_t>(pos) * ih + i] = KpoolF2H(ik_norm[i]);
    idx_gates[static_cast<size_t>(pos) * ih + i] = KpoolF2H(ig[i]);
  }
  __syncthreads();
  if ((pos + 1) % kpool == 0 && tid < ih) {
    const uint32_t pool = pos / kpool;
    const size_t base = static_cast<size_t>(pool) * kpool;
    float m = -INFINITY;
    for (uint32_t j = 0; j < kpool; ++j)
      m = fmaxf(m,
                KpoolH2F(idx_gates[(base + j) * ih + tid]) + ape[j * ih + tid]);
    float sum = 0.0F;
    float acc = 0.0F;
    for (uint32_t j = 0; j < kpool; ++j) {
      const float e = expf(KpoolH2F(idx_gates[(base + j) * ih + tid]) +
                           ape[j * ih + tid] - m);
      sum += e;
      acc += e * KpoolH2F(idx_keys[(base + j) * ih + tid]);
    }
    idx_pooled[static_cast<size_t>(pool) * ih + tid] = acc / sum;
  }
}

__global__ void KpoolScoresPosKernel(const float* q, const float* w,
                                     const float* pooled, const uint32_t* d_pos,
                                     uint32_t kpool, uint32_t top,
                                     uint32_t heads, uint32_t dim, float scale,
                                     float* scores, uint32_t stride) {
  const uint32_t n_pool = (*d_pos + 1) / kpool;
  if (n_pool <= top)
    return;
  const int lane = threadIdx.x % warpSize;
  const uint32_t p =
      blockIdx.x * (blockDim.x / warpSize) + threadIdx.x / warpSize;
  if (blockIdx.x * (blockDim.x / warpSize) >= n_pool)
    return;
  __shared__ float sq[4096];
  __shared__ float sw[64];
  for (uint32_t i = threadIdx.x; i < heads * dim; i += blockDim.x)
    sq[i] = q[i];
  for (uint32_t i = threadIdx.x; i < heads; i += blockDim.x)
    sw[i] = w[i];
  __syncthreads();
  if (p >= n_pool)
    return;
  const float* k = pooled + static_cast<size_t>(p) * dim;
  float score = 0.0F;
  for (uint32_t h = 0; h < heads; ++h) {
    float dot = 0.0F;
    for (uint32_t i = lane; i < dim; i += warpSize)
      dot += sq[h * dim + i] * k[i];
    for (int o = warpSize / 2; o > 0; o >>= 1)
      dot += __shfl_xor(dot, o);
    score += fmaxf(dot, 0.0F) * sw[h];
  }
  if (lane == 0)
    scores[p] = score * scale;
  (void)stride;
}

__global__ void KpoolScoresPosLaneKernel(const float* q, const float* w,
                                         const float* pooled,
                                         const uint32_t* d_pos, uint32_t kpool,
                                         uint32_t top, float scale,
                                         float* scores) {
  const uint32_t n_pool = (*d_pos + 1) / kpool;
  if (n_pool > top)
    KpoolScoreBlockPools(q, w, pooled, n_pool, scale, scores);
}

__global__ void KpoolSelectPosKernel(const float* scores, uint32_t stride,
                                     const uint32_t* d_pos, uint32_t top,
                                     uint32_t kpool, int tail, int32_t* cells,
                                     uint32_t max_cells, uint32_t* n_cells) {
  (void)stride;
  (void)max_cells;
  const uint32_t pos = *d_pos;
  const uint32_t n_pool = (pos + 1) / kpool;
  const uint32_t tail_begin = tail != 0 ? n_pool * kpool : pos + 1;
  const uint32_t selected = SelectTopPools(scores, n_pool, top, kpool, cells);
  __syncthreads();
  const uint32_t m = selected * kpool;
  for (uint32_t i = tail_begin + threadIdx.x; i <= pos; i += blockDim.x)
    cells[m + i - tail_begin] = static_cast<int32_t>(i);
  if (threadIdx.x == 0)
    n_cells[0] = m + (pos + 1 - tail_begin);
}

// Parallel top-k selection over n_expert <= 1024 using block-wide argmax.
__global__ void MoeRouteKernel(const float* logits_all, const float* bias,
                               int32_t* ids_all, float* weights_all,
                               uint32_t n_expert, uint32_t k, int norm,
                               float scale) {
  __shared__ float prob[1024];
  __shared__ float sel[1024];
  __shared__ float red_v[32];
  __shared__ uint32_t red_i[32];
  const size_t t = blockIdx.x;
  const float* logits = logits_all + t * n_expert;
  int32_t* ids = ids_all + t * k;
  float* weights = weights_all + t * k;
  const uint32_t e = threadIdx.x;
  const int lane = static_cast<int>(threadIdx.x) % warpSize;
  const int wave = static_cast<int>(threadIdx.x) / warpSize;
  const int waves = static_cast<int>(blockDim.x) / warpSize;
  if (e < n_expert) {
    prob[e] = Sigmoid(logits[e]);
    sel[e] = prob[e] + bias[e];
  }
  __syncthreads();
  float sum = 0.0F;
  for (uint32_t s = 0; s < k; ++s) {
    float v = e < n_expert ? sel[e] : -INFINITY;
    uint32_t idx = e;
    for (int o = warpSize / 2; o > 0; o >>= 1) {
      const float ov = __shfl_xor(v, o);
      const uint32_t oi = __shfl_xor(idx, o);
      if (ov > v || (ov == v && oi < idx)) {
        v = ov;
        idx = oi;
      }
    }
    if (lane == 0) {
      red_v[wave] = v;
      red_i[wave] = idx;
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      float bv = red_v[0];
      uint32_t bi = red_i[0];
      for (int w = 1; w < waves; ++w) {
        if (red_v[w] > bv || (red_v[w] == bv && red_i[w] < bi)) {
          bv = red_v[w];
          bi = red_i[w];
        }
      }
      sel[bi] = -INFINITY;
      ids[s] = static_cast<int32_t>(bi);
      weights[s] = prob[bi];
      sum += prob[bi];
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    const float inv = norm != 0 ? 1.0F / fmaxf(sum, 6.103515625e-5F) : 1.0F;
    for (uint32_t s = 0; s < k; ++s)
      weights[s] *= inv * scale;
  }
}

__global__ void SwigluKernel(const float* gate, const float* up, float* out,
                             uint32_t count, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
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
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  float sum = 0.0F;
  for (uint32_t s = 0; s < k; ++s) {
    sum += weights[t * k + s] * y[(t * k + s) * dim + i];
  }
  out[t * dim + i] = sum + (shared != nullptr ? shared[t * dim + i] : 0.0F);
}

__global__ void AddKernel(const float* a, const float* b, float* out,
                          uint32_t count) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = a[i] + b[i];
}

__global__ void ConcatNormKernel(const float* e, const float* enorm,
                                 const float* h, const float* hnorm, float* out,
                                 uint32_t dim, float eps) {
  __shared__ float red[32];
  const size_t t = blockIdx.x;
  const float* er = e + t * dim;
  const float* hr = h + t * dim;
  float* yr = out + t * (2 * dim);
  float es = 0.0F;
  float hs = 0.0F;
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    es += er[i] * er[i];
    hs += hr[i] * hr[i];
  }
  const float einv =
      1.0F / sqrtf(BlockSum(es, red) / static_cast<float>(dim) + eps);
  const float hinv =
      1.0F / sqrtf(BlockSum(hs, red) / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    yr[i] = er[i] * einv * enorm[i];
    yr[dim + i] = hr[i] * hinv * hnorm[i];
  }
}

unsigned Blocks(uint32_t count) {
  return (count + kBlock - 1) / kBlock;
}

// Fused hc_pre + RMSNorm + optional FP16 output in one block per token.
// With `coeffs` set, thread 0 first computes the token's mHC coefficients
// into pre/post/comb (E48: one launch less per mHC step).
struct HcCoeffArgs {
  const float* mixes;
  const float* scale;
  const float* base;
  float* post;
  float* comb;
  float eps;
  uint32_t iters;
};

__global__ void HcPreNormHalfKernel(const float* __restrict__ h,
                                    float* __restrict__ pre,
                                    const float* __restrict__ norm_w,
                                    float* __restrict__ xn,
                                    uint16_t* __restrict__ x_half, uint32_t dim,
                                    float eps, HcCoeffArgs coeffs) {
  __shared__ float red[32];
  __shared__ float s_pre[kHc];
  const size_t t = blockIdx.x;
  const float* ht = h + t * kHc * dim;
  if (coeffs.mixes != nullptr) {
    if (threadIdx.x == 0) {
      HcCoeffsToken(static_cast<uint32_t>(t), coeffs.mixes, coeffs.scale,
                    coeffs.base, pre, coeffs.post, coeffs.comb, coeffs.eps,
                    coeffs.iters);
      for (int i = 0; i < kHc; ++i)
        s_pre[i] = pre[t * kHc + i];
    }
  } else if (threadIdx.x < kHc) {
    s_pre[threadIdx.x] = pre[t * kHc + threadIdx.x];
  }
  __syncthreads();
  const float p0 = s_pre[0];
  const float p1 = s_pre[1];
  const float p2 = s_pre[2];
  const float p3 = s_pre[3];
  float* xnt = xn != nullptr ? xn + t * dim : nullptr;
  auto* xht = x_half != nullptr ? reinterpret_cast<_Float16*>(x_half + t * dim)
                                : nullptr;
  float ss = 0.0F;
  constexpr int kMaxVec = 4;
  if ((dim & 3U) == 0U && (dim >> 2) <= kMaxVec * blockDim.x) {
    const uint32_t dim4 = dim >> 2;
    const float4* ht4 = reinterpret_cast<const float4*>(ht);
    float4 reg[kMaxVec];
#pragma unroll
    for (int k = 0; k < kMaxVec; ++k) {
      const uint32_t i4 = threadIdx.x + k * blockDim.x;
      if (i4 >= dim4)
        break;
      const float4 h0 = ht4[i4];
      const float4 h1 = ht4[dim4 + i4];
      const float4 h2 = ht4[2 * dim4 + i4];
      const float4 h3 = ht4[3 * dim4 + i4];
      float4 v;
      v.x = p0 * h0.x + p1 * h1.x + p2 * h2.x + p3 * h3.x;
      v.y = p0 * h0.y + p1 * h1.y + p2 * h2.y + p3 * h3.y;
      v.z = p0 * h0.z + p1 * h1.z + p2 * h2.z + p3 * h3.z;
      v.w = p0 * h0.w + p1 * h1.w + p2 * h2.w + p3 * h3.w;
      reg[k] = v;
      ss += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
    }
    ss = BlockSum(ss, red);
    const float inv = 1.0F / sqrtf(ss / static_cast<float>(dim) + eps);
    const float4* nw4 = reinterpret_cast<const float4*>(norm_w);
    float4* xnt4 = reinterpret_cast<float4*>(xnt);
    uint2* xht4 = reinterpret_cast<uint2*>(xht);
#pragma unroll
    for (int k = 0; k < kMaxVec; ++k) {
      const uint32_t i4 = threadIdx.x + k * blockDim.x;
      if (i4 >= dim4)
        break;
      const float4 w = nw4[i4];
      const float4 v = make_float4(reg[k].x * inv * w.x, reg[k].y * inv * w.y,
                                   reg[k].z * inv * w.z, reg[k].w * inv * w.w);
      if (xnt4 != nullptr)
        xnt4[i4] = v;
      if (xht4 != nullptr) {
        const uint16_t h0 =
            __builtin_bit_cast(uint16_t, static_cast<_Float16>(v.x));
        const uint16_t h1 =
            __builtin_bit_cast(uint16_t, static_cast<_Float16>(v.y));
        const uint16_t h2 =
            __builtin_bit_cast(uint16_t, static_cast<_Float16>(v.z));
        const uint16_t h3 =
            __builtin_bit_cast(uint16_t, static_cast<_Float16>(v.w));
        xht4[i4] = make_uint2(
            static_cast<uint32_t>(h0) | (static_cast<uint32_t>(h1) << 16),
            static_cast<uint32_t>(h2) | (static_cast<uint32_t>(h3) << 16));
      }
    }
    return;
  }
  constexpr int kMaxUnroll = 16;
  if (dim <= kMaxUnroll * blockDim.x) {
    float reg[kMaxUnroll];
    for (int k = 0; k < kMaxUnroll; ++k) {
      const uint32_t i = threadIdx.x + k * blockDim.x;
      if (i >= dim)
        break;
      const float v = p0 * ht[i] + p1 * ht[dim + i] + p2 * ht[2 * dim + i] +
                      p3 * ht[3 * dim + i];
      reg[k] = v;
      ss += v * v;
    }
    ss = BlockSum(ss, red);
    const float inv = 1.0F / sqrtf(ss / static_cast<float>(dim) + eps);
    for (int k = 0; k < kMaxUnroll; ++k) {
      const uint32_t i = threadIdx.x + k * blockDim.x;
      if (i >= dim)
        break;
      const float v = reg[k] * inv * norm_w[i];
      if (xnt != nullptr)
        xnt[i] = v;
      if (xht != nullptr)
        xht[i] = static_cast<_Float16>(v);
    }
    return;
  }
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = p0 * ht[i] + p1 * ht[dim + i] + p2 * ht[2 * dim + i] +
                    p3 * ht[3 * dim + i];
    xnt[i] = v;
    ss += v * v;
  }
  ss = BlockSum(ss, red);
  const float inv = 1.0F / sqrtf(ss / static_cast<float>(dim) + eps);
  for (uint32_t i = threadIdx.x; i < dim; i += blockDim.x) {
    const float v = xnt[i] * inv * norm_w[i];
    xnt[i] = v;
    if (xht != nullptr)
      xht[i] = static_cast<_Float16>(v);
  }
}

__global__ void KdaOutHalfKernel(const float* __restrict__ o,
                                 const float* __restrict__ gate,
                                 const float* __restrict__ w,
                                 uint16_t* __restrict__ out_half, float eps) {
  __shared__ float red[32];
  const size_t i = static_cast<size_t>(blockIdx.x) * kKdaDim + threadIdx.x;
  const float v = o[i];
  const float ss = BlockSum(v * v, red);
  const float inv = 1.0F / sqrtf(ss / kKdaDim + eps);
  reinterpret_cast<_Float16*>(out_half)[i] =
      static_cast<_Float16>(v * inv * w[threadIdx.x] * Sigmoid(gate[i]));
}

__global__ void SwigluHalfKernel(const float* __restrict__ gate,
                                 const float* __restrict__ up,
                                 uint16_t* __restrict__ out_half,
                                 uint32_t count, float limit) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  float g = gate[i];
  float u = up[i];
  if (limit > 0.0F) {
    g = fminf(g, limit);
    u = fminf(fmaxf(u, -limit), limit);
  }
  reinterpret_cast<_Float16*>(out_half)[i] =
      static_cast<_Float16>(g * Sigmoid(g) * u);
}

__device__ __forceinline__ float4 UnpackBF16x4(uint2 v) {
  return make_float4(__uint_as_float((v.x & 0xffffU) << 16),
                     __uint_as_float(v.x & 0xffff0000U),
                     __uint_as_float((v.y & 0xffffU) << 16),
                     __uint_as_float(v.y & 0xffff0000U));
}

template<int kN>
__global__ void __launch_bounds__(256)
    MatvecBF16WaveKernel(const uint16_t* __restrict__ w,
                         const float* __restrict__ x, float* __restrict__ out,
                         uint32_t m, uint32_t k, uint32_t n, uint32_t groups) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5);
  const uint32_t g = blockIdx.y;
  if (r >= m || g >= groups)
    return;
  const size_t x_stride = static_cast<size_t>(groups) * static_cast<size_t>(k);
  const size_t y_stride = static_cast<size_t>(groups) * static_cast<size_t>(m);
  const uint16_t* wr =
      w + (static_cast<size_t>(g) * m + r) * static_cast<size_t>(k);
  const float* xg = x + static_cast<size_t>(g) * static_cast<size_t>(k);
  float* yg = out + static_cast<size_t>(g) * static_cast<size_t>(m);
  float acc[kN] = {};
  if ((k & 7U) == 0U) {
    const uint32_t k8 = k >> 3;
    const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
    for (uint32_t c = lane; c < k8; c += 32U) {
      const uint4 v = wr8[c];
      const float4 w0 = UnpackBF16x4(make_uint2(v.x, v.y));
      const float4 w1 = UnpackBF16x4(make_uint2(v.z, v.w));
#pragma unroll
      for (int t = 0; t < kN; ++t) {
        if (t >= static_cast<int>(n))
          break;
        const float4* xt = reinterpret_cast<const float4*>(
            xg + static_cast<size_t>(t) * x_stride);
        const float4 x0 = xt[2 * c];
        const float4 x1 = xt[2 * c + 1];
        acc[t] = fmaf(w0.x, x0.x, acc[t]);
        acc[t] = fmaf(w0.y, x0.y, acc[t]);
        acc[t] = fmaf(w0.z, x0.z, acc[t]);
        acc[t] = fmaf(w0.w, x0.w, acc[t]);
        acc[t] = fmaf(w1.x, x1.x, acc[t]);
        acc[t] = fmaf(w1.y, x1.y, acc[t]);
        acc[t] = fmaf(w1.z, x1.z, acc[t]);
        acc[t] = fmaf(w1.w, x1.w, acc[t]);
      }
    }
  } else {
    const uint32_t k4 = k >> 2;
    const uint2* wr4 = reinterpret_cast<const uint2*>(wr);
    for (uint32_t c = lane; c < k4; c += 32U) {
      const float4 w0 = UnpackBF16x4(wr4[c]);
#pragma unroll
      for (int t = 0; t < kN; ++t) {
        if (t >= static_cast<int>(n))
          break;
        const float4 x0 = reinterpret_cast<const float4*>(
            xg + static_cast<size_t>(t) * x_stride)[c];
        acc[t] = fmaf(w0.x, x0.x, acc[t]);
        acc[t] = fmaf(w0.y, x0.y, acc[t]);
        acc[t] = fmaf(w0.z, x0.z, acc[t]);
        acc[t] = fmaf(w0.w, x0.w, acc[t]);
      }
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t >= static_cast<int>(n))
      break;
    float s = acc[t];
    s += XorLaneOps(s, 16);
    s += XorLaneOps(s, 8);
    s += XorLaneOps(s, 4);
    s += XorLaneOps(s, 2);
    s += XorLaneOps(s, 1);
    if (lane == 0U)
      yg[static_cast<size_t>(t) * y_stride + r] = s;
  }
}

template<int kN>
__global__ void __launch_bounds__(256) MatvecBF16TripleBatchKernel(
    const uint16_t* __restrict__ w0, float* __restrict__ out0, uint32_t m0,
    const uint16_t* __restrict__ w1, float* __restrict__ out1, uint32_t m1,
    const uint16_t* __restrict__ w2, float* __restrict__ out2, uint32_t m2,
    const float* __restrict__ x, uint32_t k, uint32_t n) {
  __shared__ float red[32];
  uint32_t r = blockIdx.x;
  const uint16_t* w;
  float* out;
  uint32_t m;
  if (r < m0) {
    w = w0;
    out = out0;
    m = m0;
  } else if (r < m0 + m1) {
    r -= m0;
    w = w1;
    out = out1;
    m = m1;
  } else {
    r -= (m0 + m1);
    if (r >= m2)
      return;
    w = w2;
    out = out2;
    m = m2;
  }
  const uint32_t k4 = k >> 2;
  const uint2* wr = reinterpret_cast<const uint2*>(
      w + static_cast<size_t>(r) * static_cast<size_t>(k));
  float acc[kN] = {};
  for (uint32_t c = threadIdx.x; c < k4; c += blockDim.x) {
    const float4 wv = UnpackBF16x4(wr[c]);
#pragma unroll
    for (int t = 0; t < kN; ++t) {
      if (t >= static_cast<int>(n))
        break;
      const float4 xv = reinterpret_cast<const float4*>(
          x + static_cast<size_t>(t) * static_cast<size_t>(k))[c];
      acc[t] = fmaf(wv.x, xv.x, acc[t]);
      acc[t] = fmaf(wv.y, xv.y, acc[t]);
      acc[t] = fmaf(wv.z, xv.z, acc[t]);
      acc[t] = fmaf(wv.w, xv.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t >= static_cast<int>(n))
      break;
    const float sum = BlockSum(acc[t], red);
    if (threadIdx.x == 0)
      out[static_cast<size_t>(t) * static_cast<size_t>(m) + r] = sum;
    __syncthreads();
  }
}

template<int kN>
__global__ void __launch_bounds__(256)
    MatvecBF16DualWaveKernel(const uint16_t* __restrict__ w0,
                             const float* __restrict__ x0,
                             float* __restrict__ out0,
                             const uint16_t* __restrict__ w1,
                             const float* __restrict__ x1,
                             float* __restrict__ out1, uint32_t m, uint32_t k,
                             uint32_t n) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t r = blockIdx.x * 8U + (threadIdx.x >> 5);
  if (r >= m)
    return;
  const bool second = blockIdx.y != 0U;
  const uint16_t* w = second ? w1 : w0;
  const float* x = second ? x1 : x0;
  float* out = second ? out1 : out0;
  const uint16_t* wr = w + static_cast<size_t>(r) * static_cast<size_t>(k);
  float acc[kN] = {};
  const uint32_t k8 = k >> 3;
  const uint4* wr8 = reinterpret_cast<const uint4*>(wr);
  for (uint32_t c = lane; c < k8; c += 32U) {
    const uint4 v = wr8[c];
    const float4 fv0 = UnpackBF16x4(make_uint2(v.x, v.y));
    const float4 fv1 = UnpackBF16x4(make_uint2(v.z, v.w));
#pragma unroll
    for (int t = 0; t < kN; ++t) {
      if (t >= static_cast<int>(n))
        break;
      const float4* xt = reinterpret_cast<const float4*>(
          x + static_cast<size_t>(t) * static_cast<size_t>(k));
      const float4 xv0 = xt[2 * c];
      const float4 xv1 = xt[2 * c + 1];
      acc[t] = fmaf(fv0.x, xv0.x, acc[t]);
      acc[t] = fmaf(fv0.y, xv0.y, acc[t]);
      acc[t] = fmaf(fv0.z, xv0.z, acc[t]);
      acc[t] = fmaf(fv0.w, xv0.w, acc[t]);
      acc[t] = fmaf(fv1.x, xv1.x, acc[t]);
      acc[t] = fmaf(fv1.y, xv1.y, acc[t]);
      acc[t] = fmaf(fv1.z, xv1.z, acc[t]);
      acc[t] = fmaf(fv1.w, xv1.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t >= static_cast<int>(n))
      break;
    float s = acc[t];
    s += XorLaneOps(s, 16);
    s += XorLaneOps(s, 8);
    s += XorLaneOps(s, 4);
    s += XorLaneOps(s, 2);
    s += XorLaneOps(s, 1);
    if (lane == 0U)
      out[static_cast<size_t>(t) * static_cast<size_t>(m) + r] = s;
  }
}

template<int kN>
__global__ void MatvecBF16BatchKernel(const uint16_t* __restrict__ w,
                                      const float* __restrict__ x,
                                      float* __restrict__ out, uint32_t m,
                                      uint32_t k, uint32_t n, uint32_t groups) {
  __shared__ float red[32];
  const uint32_t r = blockIdx.x;
  const uint32_t g = blockIdx.y;
  if (r >= m || g >= groups)
    return;
  const uint32_t k4 = k >> 2;
  const size_t x_stride = static_cast<size_t>(groups) * static_cast<size_t>(k);
  const size_t y_stride = static_cast<size_t>(groups) * static_cast<size_t>(m);
  const uint2* wr = reinterpret_cast<const uint2*>(
      w + (static_cast<size_t>(g) * m + r) * static_cast<size_t>(k));
  const float* xg = x + static_cast<size_t>(g) * static_cast<size_t>(k);
  float* yg = out + static_cast<size_t>(g) * static_cast<size_t>(m);
  float acc[kN] = {};
  for (uint32_t c = threadIdx.x; c < k4; c += blockDim.x) {
    const float4 wv = UnpackBF16x4(wr[c]);
#pragma unroll
    for (int t = 0; t < kN; ++t) {
      if (t >= static_cast<int>(n))
        break;
      const float4 xv = reinterpret_cast<const float4*>(
          xg + static_cast<size_t>(t) * x_stride)[c];
      acc[t] = fmaf(wv.x, xv.x, acc[t]);
      acc[t] = fmaf(wv.y, xv.y, acc[t]);
      acc[t] = fmaf(wv.z, xv.z, acc[t]);
      acc[t] = fmaf(wv.w, xv.w, acc[t]);
    }
  }
#pragma unroll
  for (int t = 0; t < kN; ++t) {
    if (t >= static_cast<int>(n))
      break;
    const float sum = BlockSum(acc[t], red);
    if (threadIdx.x == 0)
      yg[static_cast<size_t>(t) * y_stride + r] = sum;
    __syncthreads();
  }
}

// Exact FP32-accumulated register-tiled GEMM for BF16 weights (64x64x16, 4x4
// micro-tile per thread, 256 threads).
__global__ void __launch_bounds__(256)
    GemmBF16TiledKernel(const uint16_t* __restrict__ w,
                        const float* __restrict__ x, float* __restrict__ out,
                        uint32_t m, uint32_t k, uint32_t n, uint32_t groups) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 16;
  constexpr int kPad = 68;

  __shared__ float sA[2][kBK][kPad];
  __shared__ float sB[2][kBK][kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;
  const int tx = tid & 15;
  const uint32_t r0 = blockIdx.x * kBM;
  const uint32_t t0 = blockIdx.y * kBN;
  const uint32_t g = blockIdx.z;
  const size_t x_stride = static_cast<size_t>(groups) * static_cast<size_t>(k);
  const size_t y_stride = static_cast<size_t>(groups) * static_cast<size_t>(m);
  const uint16_t* wg = w + static_cast<size_t>(g) * m * k;
  const float* xg = x + static_cast<size_t>(g) * k;
  float* yg = out + static_cast<size_t>(g) * m;
  const int lr = tid >> 2;
  const int lc = (tid & 3) << 2;

  auto load_tile = [&](int buf, uint32_t k0) {
    const uint32_t gr = r0 + lr;
    const float4 va = gr < m ? UnpackBF16x4(*reinterpret_cast<const uint2*>(
                                   wg + static_cast<size_t>(gr) * k + k0 + lc))
                             : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    sA[buf][lc + 0][lr] = va.x;
    sA[buf][lc + 1][lr] = va.y;
    sA[buf][lc + 2][lr] = va.z;
    sA[buf][lc + 3][lr] = va.w;

    const uint32_t gt = t0 + lr;
    const float4 vb =
        gt < n ? *reinterpret_cast<const float4*>(
                     xg + static_cast<size_t>(gt) * x_stride + k0 + lc)
               : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    sB[buf][lc + 0][lr] = vb.x;
    sB[buf][lc + 1][lr] = vb.y;
    sB[buf][lc + 2][lr] = vb.z;
    sB[buf][lc + 3][lr] = vb.w;
  };

  float acc[4][4] = {};
  const uint32_t n_tiles = k / kBK;
  int buf = 0;
  load_tile(0, 0);
  __syncthreads();

  for (uint32_t kt = 0; kt < n_tiles; ++kt) {
    const int cur = buf;
    const int nxt = buf ^ 1;
    if (kt + 1 < n_tiles)
      load_tile(nxt, (kt + 1) * kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      const float4 a = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
      const float4 b = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
      acc[0][0] = fmaf(a.x, b.x, acc[0][0]);
      acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
      acc[0][2] = fmaf(a.x, b.z, acc[0][2]);
      acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
      acc[1][0] = fmaf(a.y, b.x, acc[1][0]);
      acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
      acc[1][2] = fmaf(a.y, b.z, acc[1][2]);
      acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
      acc[2][0] = fmaf(a.z, b.x, acc[2][0]);
      acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
      acc[2][2] = fmaf(a.z, b.z, acc[2][2]);
      acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
      acc[3][0] = fmaf(a.w, b.x, acc[3][0]);
      acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
      acc[3][2] = fmaf(a.w, b.z, acc[3][2]);
      acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
    }
    buf = nxt;
    if (kt + 1 < n_tiles)
      __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t gt = t0 + tx * 4 + j;
    if (gt < n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t gr = r0 + ty * 4 + i;
        if (gr < m)
          yg[static_cast<size_t>(gt) * y_stride + gr] = acc[i][j];
      }
    }
  }
}

// Narrow-M (M <= 32, K % 16 == 0) exact FP32 GEMM: 32x32x16 double-buffered
// LDS tile, 4x4 register micro-tile, 64 threads (2 waves) per WG.
template<bool kXHalf>
__global__ void __launch_bounds__(64)
    GemmF32NarrowKernel(const float* __restrict__ w, const void* __restrict__ x,
                        float* __restrict__ out, uint32_t m, uint32_t k,
                        uint32_t n) {
  constexpr int kBM = 32;
  constexpr int kBN = 32;
  constexpr int kBK = 16;
  constexpr int kPad = 36;

  __shared__ float sA[2][kBK][kPad];
  __shared__ float sB[2][kBK][kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 3;  // 0..7
  const int tx = tid & 7;   // 0..7
  const uint32_t r0 = blockIdx.x * kBM;
  const uint32_t t0 = blockIdx.y * kBN;
  const int lr0 = (tid >> 2) * 2;  // 0, 2, ..., 30
  const int lc = (tid & 3) << 2;   // 0, 4, 8, 12

  auto load_x4 = [&](uint32_t gt, uint32_t k0) -> float4 {
    if (gt >= n)
      return make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    if constexpr (kXHalf) {
      const auto* xh = static_cast<const _Float16*>(x) +
                       static_cast<size_t>(gt) * k + k0 + lc;
      const uint2 raw = *reinterpret_cast<const uint2*>(xh);
      const _Float16* h = reinterpret_cast<const _Float16*>(&raw);
      return make_float4(static_cast<float>(h[0]), static_cast<float>(h[1]),
                         static_cast<float>(h[2]), static_cast<float>(h[3]));
    } else {
      return *reinterpret_cast<const float4*>(
          static_cast<const float*>(x) + static_cast<size_t>(gt) * k + k0 + lc);
    }
  };

  auto load_tile = [&](int buf, uint32_t k0) {
#pragma unroll
    for (int dr = 0; dr < 2; ++dr) {
      const int lr = lr0 + dr;
      const uint32_t gr = r0 + lr;
      const float4 va = gr < m ? *reinterpret_cast<const float4*>(
                                     w + static_cast<size_t>(gr) * k + k0 + lc)
                               : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      sA[buf][lc + 0][lr] = va.x;
      sA[buf][lc + 1][lr] = va.y;
      sA[buf][lc + 2][lr] = va.z;
      sA[buf][lc + 3][lr] = va.w;

      const float4 vb = load_x4(t0 + lr, k0);
      sB[buf][lc + 0][lr] = vb.x;
      sB[buf][lc + 1][lr] = vb.y;
      sB[buf][lc + 2][lr] = vb.z;
      sB[buf][lc + 3][lr] = vb.w;
    }
  };

  float acc[4][4] = {};
  const uint32_t n_tiles = k / kBK;
  int buf = 0;
  load_tile(0, 0);
  __syncthreads();

  for (uint32_t kt = 0; kt < n_tiles; ++kt) {
    const int cur = buf;
    const int nxt = buf ^ 1;
    if (kt + 1 < n_tiles)
      load_tile(nxt, (kt + 1) * kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      const float4 a = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
      const float4 b = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
      acc[0][0] = fmaf(a.x, b.x, acc[0][0]);
      acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
      acc[0][2] = fmaf(a.x, b.z, acc[0][2]);
      acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
      acc[1][0] = fmaf(a.y, b.x, acc[1][0]);
      acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
      acc[1][2] = fmaf(a.y, b.z, acc[1][2]);
      acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
      acc[2][0] = fmaf(a.z, b.x, acc[2][0]);
      acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
      acc[2][2] = fmaf(a.z, b.z, acc[2][2]);
      acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
      acc[3][0] = fmaf(a.w, b.x, acc[3][0]);
      acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
      acc[3][2] = fmaf(a.w, b.z, acc[3][2]);
      acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
    }
    buf = nxt;
    if (kt + 1 < n_tiles)
      __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t gt = t0 + tx * 4 + j;
    if (gt < n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t gr = r0 + ty * 4 + i;
        if (gr < m)
          out[static_cast<size_t>(gt) * m + gr] = acc[i][j];
      }
    }
  }
}

// Split-precision WMMA GEMMs for FP32 weights (E65, after ds41's 3-part BF16
// split WMMA). Uses native gfx1151 FP16/BF16 WMMA while preserving FP32
// mantissa accuracy.
using WmmaBf16x16 = short __attribute__((ext_vector_type(16)));
using WmmaF16x16 = __fp16 __attribute__((ext_vector_type(16)));
using WmmaF32x8 = float __attribute__((ext_vector_type(8)));

__device__ __forceinline__ uint32_t SplitBf16RnBits(float x) {
  const uint32_t u = __float_as_uint(x);
  return (u + 0x7fffU + ((u >> 16) & 1U)) >> 16;
}

__device__ __forceinline__ uint16_t SplitF16Bits(float x) {
  const _Float16 h =
      static_cast<_Float16>(fminf(fmaxf(x, -65504.0F), 65504.0F));
  return __builtin_bit_cast(uint16_t, h);
}

__device__ __forceinline__ WmmaBf16x16 LoadBf16Frag(const uint16_t* rows,
                                                    uint32_t pitch,
                                                    uint32_t lane) {
  const uint4 own = *reinterpret_cast<const uint4*>(
      rows + (lane & 15U) * pitch + 8U * (lane >> 4));
  uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[4 + i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210U,
                                            0xfedcba98U, true, true);
  }
  return __builtin_bit_cast(WmmaBf16x16, v);
}

__device__ __forceinline__ WmmaF16x16 LoadF16Frag(const uint16_t* rows,
                                                  uint32_t pitch,
                                                  uint32_t lane) {
  const uint4 own = *reinterpret_cast<const uint4*>(
      rows + (lane & 15U) * pitch + 8U * (lane >> 4));
  uint32_t v[8] = {own.x, own.y, own.z, own.w};
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    v[4 + i] = __builtin_amdgcn_permlanex16(v[i], v[i], 0x76543210U,
                                            0xfedcba98U, true, true);
  }
  return __builtin_bit_cast(WmmaF16x16, v);
}

// Narrow F32 weight x FP16 activation GEMM (e.g. hc_*_fn: M=24, K=16384):
// splits F32 W into (hi, lo) FP16 (22-bit mantissa) and runs 2 FP16 WMMAs per
// K=16 step. Tile: 32 rows x 64 tokens x 32 K, 256 threads (8 waves).
__global__ void __launch_bounds__(256)
    GemmF32NarrowHalfWmmaKernel(const float* __restrict__ w,
                                const uint16_t* __restrict__ x,
                                float* __restrict__ out, uint32_t m, uint32_t k,
                                uint32_t n) {
  constexpr uint32_t kBM = 32;
  constexpr uint32_t kBN = 64;
  constexpr uint32_t kBK = 32;
  constexpr uint32_t kPitch = kBK + 8;

  __shared__ __attribute__((aligned(16))) uint16_t w_sh[2][kBM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t x_sh[kBN * kPitch];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5;
  const uint32_t lane = tid & 31U;
  const uint32_t r0 = blockIdx.x * kBM;
  const uint32_t t0 = blockIdx.y * kBN;
  const uint32_t wr = (wave & 1U) * 16U;
  const uint32_t wt = (wave >> 1) * 16U;

  float s[8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kBK) {
    // Load 32x32 F32 W (256 threads x 4 floats each) and split to hi + lo FP16.
    {
      const uint32_t r = tid >> 3;         // 0..31
      const uint32_t c = (tid & 7U) * 4U;  // 0,4,..,28
      const uint32_t gr = r0 + r;
      const float4 vw = gr < m ? *reinterpret_cast<const float4*>(
                                     w + static_cast<size_t>(gr) * k + k0 + c)
                               : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      const float in[4] = {vw.x, vw.y, vw.z, vw.w};
      uint16_t hi[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = SplitF16Bits(in[e]);
        const float h_val =
            static_cast<float>(__builtin_bit_cast(_Float16, hi[e]));
        lo[e] = SplitF16Bits(in[e] - h_val);
      }
      *reinterpret_cast<uint2*>(&w_sh[0][r * kPitch + c]) = make_uint2(
          static_cast<uint32_t>(hi[0]) | (static_cast<uint32_t>(hi[1]) << 16),
          static_cast<uint32_t>(hi[2]) | (static_cast<uint32_t>(hi[3]) << 16));
      *reinterpret_cast<uint2*>(&w_sh[1][r * kPitch + c]) = make_uint2(
          static_cast<uint32_t>(lo[0]) | (static_cast<uint32_t>(lo[1]) << 16),
          static_cast<uint32_t>(lo[2]) | (static_cast<uint32_t>(lo[3]) << 16));
    }
    // Load 64x32 FP16 X (256 threads x 8 halfs = 1 uint4 each).
    {
      const uint32_t t = tid >> 2;         // 0..63
      const uint32_t c = (tid & 3U) * 8U;  // 0,8,16,24
      const uint32_t gt = t0 + t;
      *reinterpret_cast<uint4*>(&x_sh[t * kPitch + c]) =
          gt < n ? *reinterpret_cast<const uint4*>(
                       x + static_cast<size_t>(gt) * k + k0 + c)
                 : make_uint4(0U, 0U, 0U, 0U);
    }
    __syncthreads();

    WmmaF32x8 acc = {};
#pragma unroll
    for (uint32_t kk = 0; kk < kBK; kk += 16U) {
      const WmmaF16x16 b = LoadF16Frag(x_sh + wt * kPitch + kk, kPitch, lane);
      const WmmaF16x16 a_lo =
          LoadF16Frag(w_sh[1] + wr * kPitch + kk, kPitch, lane);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_lo, b, acc);
      const WmmaF16x16 a_hi =
          LoadF16Frag(w_sh[0] + wr * kPitch + kk, kPitch, lane);
      acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a_hi, b, acc);
    }
#pragma unroll
    for (int e = 0; e < 8; ++e)
      s[e] += acc[e];
    __syncthreads();
  }

  const uint32_t gt = t0 + wt + (lane & 15U);
  if (gt < n) {
#pragma unroll
    for (int e = 0; e < 8; ++e) {
      const uint32_t gr = r0 + wr + 2U * static_cast<uint32_t>(e) + (lane >> 4);
      if (gr < m)
        out[static_cast<size_t>(gt) * m + gr] = s[e];
    }
  }
}

// General F32 weight x F32 activation WMMA GEMM (router, indexer):
// splits W into (hi, mid) BF16 and X into (hi, mid, lo) BF16, running 4 BF16
// WMMAs per K=16 step (W_hi*X_lo + W_mid*X_hi + W_hi*X_mid + W_hi*X_hi).
// Exact 24-bit mantissa when W is BF16-rounded F32, ~16-bit for general F32.
// Tile: 64 rows x 64 tokens x 32 K, 256 threads (8 waves, 2 token frags/wave).
__global__ void __launch_bounds__(256)
    GemmF32TiledBf16WmmaKernel(const float* __restrict__ w,
                               const float* __restrict__ x,
                               float* __restrict__ out, uint32_t m, uint32_t k,
                               uint32_t n) {
  constexpr uint32_t kBM = 64;
  constexpr uint32_t kBN = 64;
  constexpr uint32_t kBK = 32;
  constexpr uint32_t kPitch = kBK + 8;

  __shared__ __attribute__((aligned(16))) uint16_t w_sh[3][kBM * kPitch];
  __shared__ __attribute__((aligned(16))) uint16_t x_sh[3][kBN * kPitch];

  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5;
  const uint32_t lane = tid & 31U;
  const uint32_t r0 = blockIdx.x * kBM;
  const uint32_t t0 = blockIdx.y * kBN;
  const uint32_t wr = (wave & 3U) * 16U;
  const uint32_t wt = (wave >> 2) * 32U;

  float s[2][8] = {};
  for (uint32_t k0 = 0; k0 < k; k0 += kBK) {
    // Load 64x32 F32 W -> hi + mid + lo BF16 (2 float4s per thread).
#pragma unroll
    for (uint32_t i = tid; i < kBM * kBK / 4U; i += 256U) {
      const uint32_t r = i >> 3;
      const uint32_t c = (i & 7U) * 4U;
      const uint32_t gr = r0 + r;
      const float4 vw = gr < m ? *reinterpret_cast<const float4*>(
                                     w + static_cast<size_t>(gr) * k + k0 + c)
                               : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      const float in[4] = {vw.x, vw.y, vw.z, vw.w};
      uint32_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = SplitBf16RnBits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = SplitBf16RnBits(r1);
        lo[e] = SplitBf16RnBits(r1 - __uint_as_float(mid[e] << 16));
      }
      *reinterpret_cast<uint2*>(&w_sh[0][r * kPitch + c]) =
          make_uint2(hi[0] | (hi[1] << 16), hi[2] | (hi[3] << 16));
      *reinterpret_cast<uint2*>(&w_sh[1][r * kPitch + c]) =
          make_uint2(mid[0] | (mid[1] << 16), mid[2] | (mid[3] << 16));
      *reinterpret_cast<uint2*>(&w_sh[2][r * kPitch + c]) =
          make_uint2(lo[0] | (lo[1] << 16), lo[2] | (lo[3] << 16));
    }
    // Load 64x32 F32 X -> hi + mid + lo BF16 (2 float4s per thread).
#pragma unroll
    for (uint32_t i = tid; i < kBN * kBK / 4U; i += 256U) {
      const uint32_t t = i >> 3;
      const uint32_t c = (i & 7U) * 4U;
      const uint32_t gt = t0 + t;
      const float4 vx = gt < n ? *reinterpret_cast<const float4*>(
                                     x + static_cast<size_t>(gt) * k + k0 + c)
                               : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
      const float in[4] = {vx.x, vx.y, vx.z, vx.w};
      uint32_t hi[4], mid[4], lo[4];
#pragma unroll
      for (int e = 0; e < 4; ++e) {
        hi[e] = SplitBf16RnBits(in[e]);
        const float r1 = in[e] - __uint_as_float(hi[e] << 16);
        mid[e] = SplitBf16RnBits(r1);
        lo[e] = SplitBf16RnBits(r1 - __uint_as_float(mid[e] << 16));
      }
      *reinterpret_cast<uint2*>(&x_sh[0][t * kPitch + c]) =
          make_uint2(hi[0] | (hi[1] << 16), hi[2] | (hi[3] << 16));
      *reinterpret_cast<uint2*>(&x_sh[1][t * kPitch + c]) =
          make_uint2(mid[0] | (mid[1] << 16), mid[2] | (mid[3] << 16));
      *reinterpret_cast<uint2*>(&x_sh[2][t * kPitch + c]) =
          make_uint2(lo[0] | (lo[1] << 16), lo[2] | (lo[3] << 16));
    }
    __syncthreads();

    WmmaF32x8 acc[2] = {{}, {}};
#pragma unroll
    for (uint32_t kk = 0; kk < kBK; kk += 16U) {
      const WmmaBf16x16 a_hi =
          LoadBf16Frag(w_sh[0] + wr * kPitch + kk, kPitch, lane);
      const WmmaBf16x16 a_mid =
          LoadBf16Frag(w_sh[1] + wr * kPitch + kk, kPitch, lane);
      const WmmaBf16x16 a_lo =
          LoadBf16Frag(w_sh[2] + wr * kPitch + kk, kPitch, lane);
#pragma unroll
      for (int f = 0; f < 2; ++f) {
        const uint32_t toff =
            (wt + 16U * static_cast<uint32_t>(f)) * kPitch + kk;
        const WmmaBf16x16 b_lo = LoadBf16Frag(x_sh[2] + toff, kPitch, lane);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_hi, b_lo, acc[f]);
        const WmmaBf16x16 b_mid = LoadBf16Frag(x_sh[1] + toff, kPitch, lane);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_mid, b_mid, acc[f]);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_hi, b_mid, acc[f]);
        const WmmaBf16x16 b_hi = LoadBf16Frag(x_sh[0] + toff, kPitch, lane);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_lo, b_hi, acc[f]);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_mid, b_hi, acc[f]);
        acc[f] =
            __builtin_amdgcn_wmma_f32_16x16x16_bf16_w32(a_hi, b_hi, acc[f]);
      }
    }
#pragma unroll
    for (int f = 0; f < 2; ++f) {
#pragma unroll
      for (int e = 0; e < 8; ++e)
        s[f][e] += acc[f][e];
    }
    __syncthreads();
  }

#pragma unroll
  for (int f = 0; f < 2; ++f) {
    const uint32_t gt = t0 + wt + 16U * static_cast<uint32_t>(f) + (lane & 15U);
    if (gt < n) {
#pragma unroll
      for (int e = 0; e < 8; ++e) {
        const uint32_t gr =
            r0 + wr + 2U * static_cast<uint32_t>(e) + (lane >> 4);
        if (gr < m)
          out[static_cast<size_t>(gt) * m + gr] = s[f][e];
      }
    }
  }
}

}  // namespace

// ---- Draft screening head (E43, after ds41 E139) ----------------------------
constexpr uint32_t kScreenGroup = 64;
constexpr uint32_t kScreenTop = 128;
constexpr int kScreenQ8_0 = 8;
constexpr int kScreenQ6_K = 14;
constexpr uint32_t kQ6kBlock = 210;
constexpr uint32_t kQ6kValues = 256;
constexpr uint32_t kQ6kScaleValues = 16;
constexpr uint32_t kQ6kLanesPerBlock = kQ6kValues / kQ6kScaleValues;
constexpr uint32_t kQ6kBlocksPerWave = 32 / kQ6kLanesPerBlock;
constexpr uint32_t kScreenCodeBytes = kScreenGroup / 4;

__device__ __forceinline__ float Q6kQuantTimesScale(const uint8_t* blk,
                                                    uint32_t i) {
  const uint32_t half = i >> 7;
  const uint32_t j = (i >> 5) & 3U;
  const uint32_t l = i & 31U;
  const uint32_t ql = blk[half * 64 + l + (j & 1U) * 32];
  const uint32_t qh = blk[128 + half * 32 + l];
  const int q = static_cast<int>(((j < 2 ? ql : ql >> 4) & 0xFU) |
                                 (((qh >> (2 * j)) & 3U) << 4)) -
                32;
  const int sc = static_cast<int8_t>(blk[192 + half * 8 + (l >> 4) + 2 * j]);
  return static_cast<float>(q * sc);
}

__device__ __forceinline__ float Q6kD(const uint8_t* blk) {
  return __half2float(
      __ushort_as_half(static_cast<uint16_t>(blk[208] | (blk[209] << 8))));
}

__device__ __forceinline__ void ScreenEncode(const float* group_weights,
                                             uint8_t* group_codes,
                                             __half* group_scale) {
  float amax = 0.0F;
  for (uint32_t i = 0; i < kScreenGroup; ++i)
    amax = fmaxf(amax, fabsf(group_weights[i]));
  const float s = amax / 3.0F;
  const float inv = s > 0.0F ? 1.0F / s : 0.0F;
  for (uint32_t byte = 0; byte < kScreenCodeBytes; ++byte) {
    uint32_t packed = 0;
    for (int j = 0; j < 4; ++j) {
      const float t = (group_weights[byte * 4 + j] * inv + 3.0F) * 0.5F;
      const int c = min(3, max(0, static_cast<int>(rintf(t))));
      packed |= static_cast<uint32_t>(c) << (2 * j);
    }
    group_codes[byte] = static_cast<uint8_t>(packed);
  }
  *group_scale = __float2half(s);
}

__global__ void ScreenQuantizeQ6KKernel(const uint8_t* __restrict__ w,
                                        uint8_t* __restrict__ codes,
                                        __half* __restrict__ scales, uint32_t M,
                                        uint32_t K) {
  const uint32_t groups = K / kScreenGroup;
  const uint64_t g =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= static_cast<uint64_t>(M) * groups)
    return;
  const uint64_t row = g / groups;
  const uint32_t gi = static_cast<uint32_t>(g % groups);
  constexpr uint32_t kGroupsPerBlock = kQ6kValues / kScreenGroup;
  const uint8_t* blk =
      w + (row * (K / kQ6kValues) + gi / kGroupsPerBlock) * kQ6kBlock;
  const float d = Q6kD(blk);
  float v[kScreenGroup];
  for (uint32_t i = 0; i < kScreenGroup; ++i)
    v[i] =
        d * Q6kQuantTimesScale(blk, (gi % kGroupsPerBlock) * kScreenGroup + i);
  ScreenEncode(v, codes + g * kScreenCodeBytes, scales + g);
}

__global__ void ScreenQuantizeQ8Kernel(const uint8_t* __restrict__ w,
                                       uint8_t* __restrict__ codes,
                                       __half* __restrict__ scales, uint32_t M,
                                       uint32_t K) {
  const uint32_t groups = K / kScreenGroup;
  const uint64_t g =
      static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
  if (g >= static_cast<uint64_t>(M) * groups)
    return;
  const uint64_t row = g / groups;
  const uint32_t gi = static_cast<uint32_t>(g % groups);
  // Two Q8_0 blocks (34 bytes each) per group.
  const uint8_t* blk = w + row * (K / 32) * 34 + static_cast<uint64_t>(gi) * 68;
  float v[64];
  for (int b = 0; b < 2; ++b) {
    const uint8_t* p = blk + b * 34;
    const float d = __half2float(
        __ushort_as_half(static_cast<uint16_t>(p[0] | (p[1] << 8))));
    for (int i = 0; i < 32; ++i)
      v[b * 32 + i] = d * static_cast<float>(static_cast<int8_t>(p[2 + i]));
  }
  ScreenEncode(v, codes + g * 16, scales + g);
}

// One wave32 per row, eight rows per block.
__global__ void __launch_bounds__(256)
    ScreenGemvKernel(const uint8_t* __restrict__ codes,
                     const __half* __restrict__ scales,
                     const float* __restrict__ x, float* __restrict__ y,
                     uint32_t M, uint32_t K) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t row = blockIdx.x * 8U + (threadIdx.x >> 5);
  if (row >= M)
    return;
  const uint32_t groups = K / kScreenGroup;
  const uint4* rc = reinterpret_cast<const uint4*>(codes) +
                    static_cast<uint64_t>(row) * groups;
  const __half* rs = scales + static_cast<uint64_t>(row) * groups;
  float acc = 0.0F;
  for (uint32_t gi = lane; gi < groups; gi += 32U) {
    const uint4 q = rc[gi];
    const uint32_t words[4] = {q.x, q.y, q.z, q.w};
    const float4* xv =
        reinterpret_cast<const float4*>(x + static_cast<uint64_t>(gi) * 64U);
    float part = 0.0F;
#pragma unroll
    for (int wi = 0; wi < 4; ++wi) {
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const float4 xx = xv[wi * 4 + j];
        const uint32_t byte = (words[wi] >> (8 * j)) & 0xFFU;
        part += static_cast<float>(2 * static_cast<int>(byte & 3U) - 3) * xx.x +
                static_cast<float>(2 * static_cast<int>((byte >> 2) & 3U) - 3) *
                    xx.y +
                static_cast<float>(2 * static_cast<int>((byte >> 4) & 3U) - 3) *
                    xx.z +
                static_cast<float>(2 * static_cast<int>((byte >> 6) & 3U) - 3) *
                    xx.w;
      }
    }
    acc += part * __half2float(rs[gi]);
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);
  if (lane == 0)
    y[row] = acc;
}

__device__ __forceinline__ uint32_t SortableKey(float f) {
  const uint32_t u = __float_as_uint(f);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}

// The kScreenTop largest of y (finite rows) in one block: an 8-bit radix
// select finds the kScreenTop-th largest key, then rows above it and enough
// rows equal to it are compacted.
__global__ void __launch_bounds__(1024)
    ScreenTopKernel(const float* __restrict__ y, uint32_t M,
                    int32_t* __restrict__ out_idx) {
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix, s_mask, s_need;
  __shared__ uint32_t s_above, s_equal;
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_need = kScreenTop;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x)
      hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix, mask = s_mask;
    for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) {
      const uint32_t k = SortableKey(y[i]);
      if ((k & mask) == prefix)
        atomicAdd(&hist[(k >> shift) & 0xFFU], 1U);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t need = s_need;
      int bin = 255;
      for (; bin > 0; --bin) {
        if (hist[bin] >= need)
          break;
        need -= hist[bin];
      }
      s_need = need;
      s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
      s_mask = mask | (0xFFU << shift);
    }
    __syncthreads();
  }
  // s_prefix is now the threshold key; s_need rows equal to it are taken.
  if (threadIdx.x == 0) {
    s_above = 0;
    s_equal = 0;
  }
  __syncthreads();
  const uint32_t th = s_prefix;
  const uint32_t take_equal = s_need;
  const uint32_t above_total = kScreenTop - take_equal;
  for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) {
    const uint32_t k = SortableKey(y[i]);
    if (k > th) {
      const uint32_t at = atomicAdd(&s_above, 1U);
      out_idx[at] = static_cast<int32_t>(i);
    } else if (k == th) {
      const uint32_t at = atomicAdd(&s_equal, 1U);
      if (at < take_equal)
        out_idx[above_total + at] = static_cast<int32_t>(i);
    }
  }
}

// Exact Q8_0 scores of the selected rows: one wave32 per candidate.
__global__ void __launch_bounds__(256)
    ScreenRerankQ8Kernel(const uint8_t* __restrict__ w,
                         const float* __restrict__ x,
                         const int32_t* __restrict__ idx,
                         float* __restrict__ out, uint32_t K) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t c = blockIdx.x * 8U + (threadIdx.x >> 5);
  if (c >= kScreenTop)
    return;
  const uint32_t nb = K / 32;
  const uint8_t* row = w + static_cast<uint64_t>(idx[c]) * nb * 34;
  float acc = 0.0F;
  for (uint32_t b = lane; b < nb; b += 32U) {
    const uint8_t* p = row + b * 34;
    const float d = __half2float(
        __ushort_as_half(static_cast<uint16_t>(p[0] | (p[1] << 8))));
    const float* xb = x + b * 32;
    float part = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      part += static_cast<float>(static_cast<int8_t>(p[2 + i])) * xb[i];
    acc += d * part;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);
  if (lane == 0)
    out[c] = acc;
}

__global__ void __launch_bounds__(256)
    ScreenRerankQ6KKernel(const uint8_t* __restrict__ w,
                          const float* __restrict__ x,
                          const int32_t* __restrict__ idx,
                          float* __restrict__ out, uint32_t K) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t c = blockIdx.x * 8U + (threadIdx.x >> 5);
  if (c >= kScreenTop)
    return;
  const uint32_t nb = K / kQ6kValues;
  const uint8_t* row = w + static_cast<uint64_t>(idx[c]) * nb * kQ6kBlock;
  const uint32_t sub = lane % kQ6kLanesPerBlock * kQ6kScaleValues;
  float acc = 0.0F;
  for (uint32_t b = lane / kQ6kLanesPerBlock; b < nb; b += kQ6kBlocksPerWave) {
    const uint8_t* blk = row + b * kQ6kBlock;
    const float* xb = x + b * kQ6kValues + sub;
    float part = 0.0F;
#pragma unroll
    for (uint32_t i = 0; i < kQ6kScaleValues; ++i)
      part += Q6kQuantTimesScale(blk, sub + i) * xb[i];
    acc += Q6kD(blk) * part;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);
  if (lane == 0)
    out[c] = acc;
}

typedef _Float16 screen_v16h_t __attribute__((ext_vector_type(16)));
typedef float screen_v8f_t __attribute__((ext_vector_type(8)));

__device__ __forceinline__ screen_v16h_t ScreenCat16(uint4 a, uint4 b) {
  union {
    uint4 u[2];
    screen_v16h_t v;
  } t;
  t.u[0] = a;
  t.u[1] = b;
  return t.v;
}

__global__ void __launch_bounds__(256)
    ScreenPackX16Kernel(const float* __restrict__ x, _Float16* __restrict__ x16,
                        uint32_t rows, uint32_t K) {
  const uint32_t r = blockIdx.y;
  const uint32_t k = blockIdx.x * 256U + threadIdx.x;
  if (k >= K)
    return;
  x16[static_cast<uint64_t>(r) * K + k] =
      r < rows ? static_cast<_Float16>(x[static_cast<uint64_t>(r) * K + k])
               : static_cast<_Float16>(0.0F);
}

// Batched 2-bit screening GEMV via FP16 WMMA (16x16x16) with LDS staging:
// 4 waves (128 threads) per block compute 64 vocab rows across up to 16 input
// rows. Weights (4 groups = 64 contiguous bytes per row) and FP16 activations
// are loaded coalesced into LDS, then each wave executes 16 WMMAs per 256 K.
__global__ void __launch_bounds__(128)
    ScreenGemvWmmaKernel(const uint8_t* __restrict__ codes,
                         const __half* __restrict__ scales,
                         const _Float16* __restrict__ x16,
                         float* __restrict__ y, uint32_t rows, uint32_t M,
                         uint32_t K) {
  // Padded strides avoid LDS bank conflicts when lanes 0..15 read different
  // rows at the same column offset.
  __shared__ __attribute__((aligned(16))) uint4 s_q[4][16][5];
  __shared__ __half s_s[4][16][5];
  __shared__ __attribute__((aligned(16))) _Float16 s_x[16][256 + 8];
  const uint32_t tid = threadIdx.x;
  const uint32_t wave = tid >> 5;
  const uint32_t lane = tid & 31U;
  const uint32_t j16 = lane & 15U;
  const uint32_t half = lane >> 4;
  const uint32_t block_row0 = blockIdx.x * 64U;
  const uint32_t row0 = block_row0 + wave * 16U;
  const uint32_t groups = K / kScreenGroup;
  const uint4* rc_base = reinterpret_cast<const uint4*>(codes);
  // Zero padded input rows [rows..15] once.
  for (uint32_t idx = rows * 32U + tid; idx < 16U * 32U; idx += 128U) {
    const uint32_t xr = idx >> 5;
    const uint32_t xc = idx & 31U;
    *reinterpret_cast<uint4*>(&s_x[xr][xc * 8U]) = make_uint4(0U, 0U, 0U, 0U);
  }

  screen_v8f_t acc = {0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F, 0.0F};
  const uint32_t r_sub = lane >> 2;
  const uint32_t dg_ld = lane & 3U;
  const uint32_t n_xu4 = rows * 32U;
  for (uint32_t g0 = 0; g0 < groups; g0 += 4U) {
    // Coalesced load of [0..rows)[g0*64 .. g0*64+256) into s_x.
    for (uint32_t idx = tid; idx < n_xu4; idx += 128U) {
      const uint32_t xr = idx >> 5;
      const uint32_t xc = idx & 31U;
      *reinterpret_cast<uint4*>(&s_x[xr][xc * 8U]) =
          *reinterpret_cast<const uint4*>(x16 + static_cast<uint64_t>(xr) * K +
                                          static_cast<uint64_t>(g0) * 64U +
                                          xc * 8U);
    }
    // Coalesced 64-byte load of 4 consecutive groups per row for this wave.
#pragma unroll
    for (uint32_t hr = 0; hr < 2U; ++hr) {
      const uint32_t rr = hr * 8U + r_sub;
      const uint32_t gr = row0 + rr;
      const uint32_t safe_gr = gr < M ? gr : 0U;
      const uint64_t gidx =
          static_cast<uint64_t>(safe_gr) * groups + g0 + dg_ld;
      s_q[wave][rr][dg_ld] = rc_base[gidx];
      s_s[wave][rr][dg_ld] = scales[gidx];
    }
    __syncthreads();
#pragma unroll
    for (int dg = 0; dg < 4; ++dg) {
      const uint4 q = s_q[wave][j16][dg];
      const uint32_t words[4] = {q.x, q.y, q.z, q.w};
      const float sf = __half2float(s_s[wave][j16][dg]);
      const __half2 s2_h2 = __float2half2_rn(2.0F * sf);
      const __half2 neg11_h2 = __float2half2_rn(-11.0F * sf);
      const _Float16* xk = &s_x[j16][dg * 64];
#pragma unroll
      for (int wi = 0; wi < 4; ++wi) {
        const uint32_t w = words[wi];
        union {
          __half2 h2[8];
          screen_v16h_t v;
        } a;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
          const uint32_t nib = (w >> (4 * i)) & 0xFU;
          const uint32_t bits =
              0x44004400U | ((nib & 3U) << 8) | ((nib & 0xCU) << 22);
          __half2 raw;
          __builtin_memcpy(&raw, &bits, sizeof(raw));
          a.h2[i] = __hfma2(raw, s2_h2, neg11_h2);
        }
        const _Float16* xp = xk + wi * 16;
        const screen_v16h_t b =
            ScreenCat16(*reinterpret_cast<const uint4*>(xp),
                        *reinterpret_cast<const uint4*>(xp + 8));
        acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a.v, b, acc);
      }
    }
    __syncthreads();
  }
  if (j16 < rows) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const uint32_t out_row = row0 + 2U * i + half;
      if (out_row < M)
        y[static_cast<uint64_t>(j16) * M + out_row] = acc[i];
    }
  }
}

__global__ void __launch_bounds__(1024)
    ScreenTopBatchKernel(const float* __restrict__ y_all, uint32_t M,
                         int32_t* __restrict__ out_idx_all) {
  const float* y = y_all + static_cast<uint64_t>(blockIdx.x) * M;
  int32_t* out_idx =
      out_idx_all + static_cast<uint64_t>(blockIdx.x) * kScreenTop;
  __shared__ uint32_t hist[256];
  __shared__ uint32_t s_prefix, s_mask, s_need;
  __shared__ uint32_t s_above, s_equal;
  if (threadIdx.x == 0) {
    s_prefix = 0;
    s_mask = 0;
    s_need = kScreenTop;
  }
  __syncthreads();
  for (int shift = 24; shift >= 0; shift -= 8) {
    for (uint32_t i = threadIdx.x; i < 256; i += blockDim.x)
      hist[i] = 0;
    __syncthreads();
    const uint32_t prefix = s_prefix, mask = s_mask;
    for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) {
      const uint32_t k = SortableKey(y[i]);
      if ((k & mask) == prefix)
        atomicAdd(&hist[(k >> shift) & 0xFFU], 1U);
    }
    __syncthreads();
    if (threadIdx.x == 0) {
      uint32_t need = s_need;
      int bin = 255;
      for (; bin > 0; --bin) {
        if (hist[bin] >= need)
          break;
        need -= hist[bin];
      }
      s_need = need;
      s_prefix = prefix | (static_cast<uint32_t>(bin) << shift);
      s_mask = mask | (0xFFU << shift);
    }
    __syncthreads();
  }
  if (threadIdx.x == 0) {
    s_above = 0;
    s_equal = 0;
  }
  __syncthreads();
  const uint32_t th = s_prefix;
  const uint32_t take_equal = s_need;
  const uint32_t above_total = kScreenTop - take_equal;
  for (uint32_t i = threadIdx.x; i < M; i += blockDim.x) {
    const uint32_t k = SortableKey(y[i]);
    if (k > th) {
      const uint32_t at = atomicAdd(&s_above, 1U);
      out_idx[at] = static_cast<int32_t>(i);
    } else if (k == th) {
      const uint32_t at = atomicAdd(&s_equal, 1U);
      if (at < take_equal)
        out_idx[above_total + at] = static_cast<int32_t>(i);
    }
  }
}

__global__ void __launch_bounds__(256)
    ScreenRerankQ8BatchKernel(const uint8_t* __restrict__ w,
                              const float* __restrict__ x_all,
                              const int32_t* __restrict__ idx_all,
                              float* __restrict__ out_all, uint32_t K) {
  const uint32_t lane = threadIdx.x & 31U;
  const uint32_t c = blockIdx.x * 8U + (threadIdx.x >> 5);
  if (c >= kScreenTop)
    return;
  const uint32_t r = blockIdx.y;
  const float* x = x_all + static_cast<uint64_t>(r) * K;
  const int32_t* idx = idx_all + static_cast<uint64_t>(r) * kScreenTop;
  float* out = out_all + static_cast<uint64_t>(r) * kScreenTop;
  const uint32_t nb = K / 32;
  const uint8_t* row = w + static_cast<uint64_t>(idx[c]) * nb * 34;
  float acc = 0.0F;
  for (uint32_t b = lane; b < nb; b += 32U) {
    const uint8_t* p = row + b * 34;
    const float d = __half2float(
        __ushort_as_half(static_cast<uint16_t>(p[0] | (p[1] << 8))));
    const float* xb = x + b * 32;
    float part = 0.0F;
#pragma unroll
    for (int i = 0; i < 32; ++i)
      part += static_cast<float>(static_cast<int8_t>(p[2 + i])) * xb[i];
    acc += d * part;
  }
#pragma unroll
  for (int off = 16; off > 0; off >>= 1)
    acc += __shfl_xor(acc, off, 32);
  if (lane == 0)
    out[c] = acc;
}

__global__ void __launch_bounds__(128)
    ScreenTopKSelectKernel(const float* __restrict__ in_val,
                           const int32_t* __restrict__ in_idx,
                           float* __restrict__ out_vals,
                           int32_t* __restrict__ out_ids, uint32_t topk) {
  __shared__ float sv[kScreenTop];
  __shared__ int32_t si[kScreenTop];
  const uint32_t r = blockIdx.x;
  const uint32_t t = threadIdx.x;
  const float v = in_val[static_cast<uint64_t>(r) * kScreenTop + t];
  const int32_t id = in_idx[static_cast<uint64_t>(r) * kScreenTop + t];
  sv[t] = v;
  si[t] = id;
  __syncthreads();
  uint32_t rank = 0;
  for (uint32_t j = 0; j < kScreenTop; ++j) {
    const float vj = sv[j];
    rank += (vj > v || (vj == v && si[j] < id)) ? 1U : 0U;
  }
  if (rank < topk) {
    out_vals[static_cast<uint64_t>(r) * topk + rank] = v;
    out_ids[static_cast<uint64_t>(r) * topk + rank] = id;
  }
}

namespace {

// DFly2 attention cells: query q of a block at positions a .. a + n - 1
// attends the frontier's selection (sel, *sel_n cells) and the block's
// positions a .. a + q.
__global__ void DflyCellsKernel(const int32_t* sel, const uint32_t* sel_n,
                                uint32_t a, int32_t* cells, uint32_t* n_cells,
                                uint32_t stride) {
  const uint32_t q = blockIdx.x;
  const uint32_t count = *sel_n;
  int32_t* row = cells + static_cast<size_t>(q) * stride;
  for (uint32_t j = threadIdx.x; j < count; j += blockDim.x)
    row[j] = sel[j];
  for (uint32_t t = threadIdx.x; t <= q; t += blockDim.x)
    row[count + t] = static_cast<int32_t>(a + t);
  if (threadIdx.x == 0)
    n_cells[q] = count + q + 1;
}

// DFly2 attentive correction, block read of slot `slot`, per head: softmax
// over the block latents 0 .. slot (scores q.k * scale + rel_bias[slot - k])
// with a sink, scaled by tanh(gate + gate_bias[slot]), added to ctx.
__global__ void DflyBlockAttnKernel(float* ctx, const float* q,
                                    const float* blocks, const float* gates,
                                    const float* gate_bias,
                                    const float* rel_bias, const float* sink,
                                    uint32_t dim, uint32_t slot,
                                    uint32_t bias_stride, float scale) {
  const uint32_t h = blockIdx.x;
  const uint32_t tid = threadIdx.x;
  const uint32_t n_keys = slot + 1;
  __shared__ float logits[16];
  __shared__ float partial[2];
  __shared__ float weights[16];
  const float* qh = q + static_cast<size_t>(h) * dim;
  for (uint32_t t = 0; t < n_keys; ++t) {
    const float* kt = blocks + static_cast<size_t>(t) * dim;
    float s = 0.0F;
    for (uint32_t d = tid; d < dim; d += blockDim.x)
      s += qh[d] * kt[d];
#pragma unroll
    for (int off = 16; off > 0; off >>= 1)
      s += __shfl_down(s, off, 32);
    if ((tid & 31) == 0)
      partial[tid >> 5] = s;
    __syncthreads();
    if (tid == 0) {
      logits[t] = (partial[0] + partial[1]) * scale +
                  rel_bias[static_cast<size_t>(h) * bias_stride + (slot - t)];
    }
    __syncthreads();
  }
  if (tid == 0) {
    float mx = sink[h];
    for (uint32_t t = 0; t < n_keys; ++t)
      mx = fmaxf(mx, logits[t]);
    float denom = expf(sink[h] - mx);
    for (uint32_t t = 0; t < n_keys; ++t)
      denom += expf(logits[t] - mx);
    const float g = tanhf(
        gates[h] + gate_bias[static_cast<size_t>(h) * bias_stride + slot]);
    const float inv = g / denom;
    for (uint32_t t = 0; t < n_keys; ++t)
      weights[t] = expf(logits[t] - mx) * inv;
  }
  __syncthreads();
  float* out = ctx + static_cast<size_t>(h) * dim;
  for (uint32_t d = tid; d < dim; d += blockDim.x) {
    float acc = 0.0F;
    for (uint32_t t = 0; t < n_keys; ++t)
      acc += weights[t] * blocks[static_cast<size_t>(t) * dim + d];
    out[d] += acc;
  }
}

}  // namespace

extern "C" {

int glm53_ops_init(void) {
  const std::lock_guard<std::mutex> lock(g_blas_mu);
  return GetBlasHandle() != nullptr ? 0 : 1;
}

int glm53_rmsnorm(const float* x, const float* w, float* out, uint32_t dim,
                  uint32_t rows, float eps, hipStream_t stream) {
  if (rows == 0)
    return 0;
  RmsNormKernel<<<rows, kBlock, 0, stream>>>(x, w, out, dim, eps);
  return LaunchStatus();
}

int glm53_layernorm(const float* x, const float* w, const float* b, float* out,
                    uint32_t dim, uint32_t rows, float eps,
                    hipStream_t stream) {
  if (rows == 0)
    return 0;
  LayerNormKernel<<<rows, kBlock, 0, stream>>>(x, w, b, out, dim, eps);
  return LaunchStatus();
}

// Exact FP32 register-tiled SGEMM (64x64x16, 4x4 micro-tile per thread, 256
// threads) for F32 prefill matrices (router 288x4096x2048, indexer proj
// 32x4096x2048) where rocBLAS falls back to an MT32x32x8 tile (~2.3 TFLOPS).
__global__ void __launch_bounds__(256)
    GemmF32TiledKernel(const float* __restrict__ w, const float* __restrict__ x,
                       float* __restrict__ out, uint32_t m, uint32_t k,
                       uint32_t n) {
  constexpr int kBM = 64;
  constexpr int kBN = 64;
  constexpr int kBK = 16;
  constexpr int kPad = 68;  // 4-float pad avoids bank conflicts

  __shared__ float sA[2][kBK][kPad];
  __shared__ float sB[2][kBK][kPad];

  const int tid = static_cast<int>(threadIdx.x);
  const int ty = tid >> 4;  // 0..15 (row micro-tile: 4 rows each)
  const int tx = tid & 15;  // 0..15 (col micro-tile: 4 tokens each)

  const uint32_t r0 = blockIdx.x * kBM;
  const uint32_t t0 = blockIdx.y * kBN;

  // Each of 256 threads loads 1 float4 of W and 1 float4 of x per BK=16 step.
  const int lr = tid >> 2;        // 0..63 (row / token within tile)
  const int lc = (tid & 3) << 2;  // 0, 4, 8, 12 (k offset within BK=16)

  auto load_tile = [&](int buf, uint32_t k0) {
    const uint32_t gr = r0 + lr;
    const float4 va = gr < m ? *reinterpret_cast<const float4*>(
                                   w + static_cast<size_t>(gr) * k + k0 + lc)
                             : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    sA[buf][lc + 0][lr] = va.x;
    sA[buf][lc + 1][lr] = va.y;
    sA[buf][lc + 2][lr] = va.z;
    sA[buf][lc + 3][lr] = va.w;

    const uint32_t gt = t0 + lr;
    const float4 vb = gt < n ? *reinterpret_cast<const float4*>(
                                   x + static_cast<size_t>(gt) * k + k0 + lc)
                             : make_float4(0.0F, 0.0F, 0.0F, 0.0F);
    sB[buf][lc + 0][lr] = vb.x;
    sB[buf][lc + 1][lr] = vb.y;
    sB[buf][lc + 2][lr] = vb.z;
    sB[buf][lc + 3][lr] = vb.w;
  };

  float acc[4][4] = {};
  const uint32_t n_tiles = k / kBK;
  int buf = 0;
  load_tile(0, 0);
  __syncthreads();

  for (uint32_t kt = 0; kt < n_tiles; ++kt) {
    const int cur = buf;
    const int nxt = buf ^ 1;
    if (kt + 1 < n_tiles)
      load_tile(nxt, (kt + 1) * kBK);
#pragma unroll
    for (int kk = 0; kk < kBK; ++kk) {
      const float4 a = *reinterpret_cast<const float4*>(&sA[cur][kk][ty * 4]);
      const float4 b = *reinterpret_cast<const float4*>(&sB[cur][kk][tx * 4]);
      acc[0][0] = fmaf(a.x, b.x, acc[0][0]);
      acc[0][1] = fmaf(a.x, b.y, acc[0][1]);
      acc[0][2] = fmaf(a.x, b.z, acc[0][2]);
      acc[0][3] = fmaf(a.x, b.w, acc[0][3]);
      acc[1][0] = fmaf(a.y, b.x, acc[1][0]);
      acc[1][1] = fmaf(a.y, b.y, acc[1][1]);
      acc[1][2] = fmaf(a.y, b.z, acc[1][2]);
      acc[1][3] = fmaf(a.y, b.w, acc[1][3]);
      acc[2][0] = fmaf(a.z, b.x, acc[2][0]);
      acc[2][1] = fmaf(a.z, b.y, acc[2][1]);
      acc[2][2] = fmaf(a.z, b.z, acc[2][2]);
      acc[2][3] = fmaf(a.z, b.w, acc[2][3]);
      acc[3][0] = fmaf(a.w, b.x, acc[3][0]);
      acc[3][1] = fmaf(a.w, b.y, acc[3][1]);
      acc[3][2] = fmaf(a.w, b.z, acc[3][2]);
      acc[3][3] = fmaf(a.w, b.w, acc[3][3]);
    }
    buf = nxt;
    if (kt + 1 < n_tiles)
      __syncthreads();
  }

#pragma unroll
  for (int j = 0; j < 4; ++j) {
    const uint32_t gt = t0 + tx * 4 + j;
    if (gt < n) {
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const uint32_t gr = r0 + ty * 4 + i;
        if (gr < m)
          out[static_cast<size_t>(gt) * m + gr] = acc[i][j];
      }
    }
  }
}

int glm53_matvec_grouped_bf16(const void* W, const float* x, float* out,
                              uint32_t M, uint32_t K, uint32_t n,
                              uint32_t groups, hipStream_t stream) {
  if (n == 0 || groups == 0 || M == 0)
    return 0;
  const auto* wb = static_cast<const uint16_t*>(W);
  if (n <= 16 && K % 4 == 0) {
    if (static_cast<uint64_t>(M) * groups > 128U || K < 1024U) {
      const dim3 grid((M + 7U) / 8U, groups);
      if (n == 1)
        MatvecBF16WaveKernel<1>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 1, groups);
      else if (n == 2)
        MatvecBF16WaveKernel<2>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 2, groups);
      else if (n == 3)
        MatvecBF16WaveKernel<3>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 3, groups);
      else if (n == 4)
        MatvecBF16WaveKernel<4>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 4, groups);
      else if (n <= 8)
        MatvecBF16WaveKernel<8>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, n, groups);
      else
        MatvecBF16WaveKernel<16>
            <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, n, groups);
      return LaunchStatus();
    }
    const dim3 grid(M, groups);
    if (n == 1)
      MatvecBF16BatchKernel<1>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 1, groups);
    else if (n == 2)
      MatvecBF16BatchKernel<2>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 2, groups);
    else if (n == 3)
      MatvecBF16BatchKernel<3>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 3, groups);
    else if (n == 4)
      MatvecBF16BatchKernel<4>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, 4, groups);
    else if (n <= 8)
      MatvecBF16BatchKernel<8>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, n, groups);
    else
      MatvecBF16BatchKernel<16>
          <<<grid, kBlock, 0, stream>>>(wb, x, out, M, K, n, groups);
    return LaunchStatus();
  }
  if (n > 16 && K % 16 == 0) {
    const dim3 grid((M + 63U) / 64U, (n + 63U) / 64U, groups);
    GemmBF16TiledKernel<<<grid, 256, 0, stream>>>(wb, x, out, M, K, n, groups);
    return LaunchStatus();
  }
  return 1;
}

int glm53_matvec_bf16_triple(const void* W0, float* out0, uint32_t M0,
                             const void* W1, float* out1, uint32_t M1,
                             const void* W2, float* out2, uint32_t M2,
                             const float* x, uint32_t K, uint32_t n,
                             hipStream_t stream) {
  if (n == 0 || n > 16 || K % 4 != 0)
    return 1;
  const uint32_t total = M0 + M1 + M2;
  if (total == 0)
    return 0;
  const auto* w0 = static_cast<const uint16_t*>(W0);
  const auto* w1 = static_cast<const uint16_t*>(W1);
  const auto* w2 = static_cast<const uint16_t*>(W2);
  if (n == 1)
    MatvecBF16TripleBatchKernel<1><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, 1);
  else if (n == 2)
    MatvecBF16TripleBatchKernel<2><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, 2);
  else if (n == 3)
    MatvecBF16TripleBatchKernel<3><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, 3);
  else if (n == 4)
    MatvecBF16TripleBatchKernel<4><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, 4);
  else if (n <= 8)
    MatvecBF16TripleBatchKernel<8><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, n);
  else
    MatvecBF16TripleBatchKernel<16><<<total, kBlock, 0, stream>>>(
        w0, out0, M0, w1, out1, M1, w2, out2, M2, x, K, n);
  return LaunchStatus();
}

int glm53_matvec_bf16_dual(const void* W0, const float* x0, float* out0,
                           const void* W1, const float* x1, float* out1,
                           uint32_t M, uint32_t K, uint32_t n,
                           hipStream_t stream) {
  if (n == 0 || n > 16 || K % 8 != 0)
    return 1;
  if (M == 0)
    return 0;
  const dim3 grid((M + 7U) / 8U, 2U);
  const auto* w0 = static_cast<const uint16_t*>(W0);
  const auto* w1 = static_cast<const uint16_t*>(W1);
  if (n == 1)
    MatvecBF16DualWaveKernel<1>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, 1);
  else if (n == 2)
    MatvecBF16DualWaveKernel<2>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, 2);
  else if (n == 3)
    MatvecBF16DualWaveKernel<3>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, 3);
  else if (n == 4)
    MatvecBF16DualWaveKernel<4>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, 4);
  else if (n <= 8)
    MatvecBF16DualWaveKernel<8>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, n);
  else
    MatvecBF16DualWaveKernel<16>
        <<<grid, kBlock, 0, stream>>>(w0, x0, out0, w1, x1, out1, M, K, n);
  return LaunchStatus();
}

int glm53_gemm_f32_narrow(const float* W, const void* x, float* out, uint32_t M,
                          uint32_t K, uint32_t n, int x_half,
                          hipStream_t stream) {
  if (n == 0 || M == 0)
    return 0;
  if (K % 16 != 0)
    return 1;
  if (x_half && n >= 32 && K % 32 == 0) {
    const dim3 grid((M + 31U) / 32U, (n + 63U) / 64U);
    GemmF32NarrowHalfWmmaKernel<<<grid, 256, 0, stream>>>(
        W, static_cast<const uint16_t*>(x), out, M, K, n);
    return LaunchStatus();
  }
  const dim3 grid((M + 31U) / 32U, (n + 31U) / 32U);
  if (x_half)
    GemmF32NarrowKernel<true><<<grid, 64, 0, stream>>>(W, x, out, M, K, n);
  else
    GemmF32NarrowKernel<false><<<grid, 64, 0, stream>>>(W, x, out, M, K, n);
  return LaunchStatus();
}

int glm53_matvec_small(int type, const void* W, const float* x, float* out,
                       uint32_t M, uint32_t K, uint32_t n, hipStream_t stream) {
  const int wave = WaveSize();
  const unsigned rows_per_block = kBlock / wave;
  const unsigned row_blocks = (M + rows_per_block - 1) / rows_per_block;
  if (n == 0)
    return 0;
  if (type == 30) {
    return glm53_matvec_grouped_bf16(W, x, out, M, K, n, 1, stream);
  }
  if (type == 0 && n <= 16 && K >= 1024 && K % 4 == 0) {
    const auto* wf = static_cast<const float*>(W);
    if (n == 1)
      MatvecF32WideBatchKernel<1>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, 1);
    else if (n == 2)
      MatvecF32WideBatchKernel<2>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, 2);
    else if (n == 3)
      MatvecF32WideBatchKernel<3>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, 3);
    else if (n == 4)
      MatvecF32WideBatchKernel<4>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, 4);
    else if (n <= 8)
      MatvecF32WideBatchKernel<8>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, n);
    else
      MatvecF32WideBatchKernel<16>
          <<<M, kBlock, 0, stream>>>(wf, x, out, M, K, n);
    return LaunchStatus();
  }
  if (type == 0 && n > 16 && M <= 32 && K % 16 == 0) {
    return glm53_gemm_f32_narrow(static_cast<const float*>(W), x, out, M, K, n,
                                 0, stream);
  }
  if (type == 0 && n >= 32 && K % 32 == 0) {
    const dim3 grid((M + 63U) / 64U, (n + 63U) / 64U);
    GemmF32TiledBf16WmmaKernel<<<grid, 256, 0, stream>>>(
        static_cast<const float*>(W), x, out, M, K, n);
    return LaunchStatus();
  }
  if (type == 0 && n > 16 && K % 16 == 0) {
    const dim3 grid((M + 63U) / 64U, (n + 63U) / 64U);
    GemmF32TiledKernel<<<grid, 256, 0, stream>>>(static_cast<const float*>(W),
                                                 x, out, M, K, n);
    return LaunchStatus();
  }
  if (type == 0 && n > 16) {
    const std::lock_guard<std::mutex> lock(g_blas_mu);
    hipblasHandle_t blas_handle = GetBlasHandle();
    if (blas_handle != nullptr &&
        hipblasSetStream(blas_handle, stream) == HIPBLAS_STATUS_SUCCESS) {
      const float alpha = 1.0F;
      const float beta = 0.0F;
      if (hipblasSgemm(blas_handle, HIPBLAS_OP_T, HIPBLAS_OP_N,
                       static_cast<int>(M), static_cast<int>(n),
                       static_cast<int>(K), &alpha,
                       static_cast<const float*>(W), static_cast<int>(K), x,
                       static_cast<int>(K), &beta, out,
                       static_cast<int>(M)) == HIPBLAS_STATUS_SUCCESS) {
        return 0;
      }
    }
  }
  if (n > 8 && K % kGemmK == 0 && (type == 8 || type == 0)) {
    const dim3 tiles((M + kGemmTile - 1) / kGemmTile,
                     (n + kGemmTile - 1) / kGemmTile);
    if (type == 8) {
      GemmSmallKernel<true><<<tiles, 256, 0, stream>>>(W, x, out, M, K, n);
    } else {
      GemmSmallKernel<false><<<tiles, 256, 0, stream>>>(W, x, out, M, K, n);
    }
    return LaunchStatus();
  }
  if (type == 8) {
    if (K % 32 != 0 || wave != 32)
      return 1;
    if (K == 128 && n <= 8) {
      const unsigned blocks128 = (M + 63U) / 64U;
      if (n == 1)
        MatvecQ8K128BatchKernel<1>
            <<<blocks128, kBlock, 0, stream>>>(W, x, out, M, 1);
      else if (n == 2)
        MatvecQ8K128BatchKernel<2>
            <<<blocks128, kBlock, 0, stream>>>(W, x, out, M, 2);
      else if (n == 3)
        MatvecQ8K128BatchKernel<3>
            <<<blocks128, kBlock, 0, stream>>>(W, x, out, M, 3);
      else if (n == 4)
        MatvecQ8K128BatchKernel<4>
            <<<blocks128, kBlock, 0, stream>>>(W, x, out, M, 4);
      else
        MatvecQ8K128BatchKernel<8>
            <<<blocks128, kBlock, 0, stream>>>(W, x, out, M, n);
      return LaunchStatus();
    }
    if (n == 1)
      MatvecSmallBatchKernel<true, 1>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, 1);
    else if (n == 2)
      MatvecSmallBatchKernel<true, 2>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, 2);
    else if (n == 3)
      MatvecSmallBatchKernel<true, 3>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, 3);
    else if (n == 4)
      MatvecSmallBatchKernel<true, 4>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, 4);
    else
      MatvecSmallBatchKernel<true, 8>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, n);
  } else if (type == 0) {
    if (n == 1)
      MatvecSmallBatchKernel<false, 1>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, 1);
    else if (n <= 4)
      MatvecSmallBatchKernel<false, 4>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, n);
    else
      MatvecSmallBatchKernel<false, 8>
          <<<row_blocks, kBlock, 0, stream>>>(W, x, out, M, K, n);
  } else {
    return 1;
  }
  return LaunchStatus();
}

int glm53_hc_coeffs(const float* mixes, const float* scale, const float* base,
                    float* pre, float* post, float* comb, float eps,
                    uint32_t iters, uint32_t n, hipStream_t stream) {
  HcCoeffsKernel<<<(n + 63) / 64, 64, 0, stream>>>(mixes, scale, base, pre,
                                                   post, comb, eps, iters, n);
  return LaunchStatus();
}

int glm53_hc_pre(const float* h, const float* pre, float* out, uint32_t dim,
                 uint32_t n, hipStream_t stream) {
  HcPreKernel<<<dim3(Blocks(dim), n), kBlock, 0, stream>>>(h, pre, out, dim);
  return LaunchStatus();
}

int glm53_hc_post(const float* x, const float* residual, const float* post,
                  const float* comb, float* out, uint32_t dim, uint32_t n,
                  hipStream_t stream) {
  HcPostKernel<<<dim3(Blocks(dim), n), kBlock, 0, stream>>>(x, residual, post,
                                                            comb, out, dim);
  return LaunchStatus();
}

int glm53_hc_post_norm(const float* x, const float* residual, const float* post,
                       const float* comb, float* out, float* flat, uint32_t dim,
                       uint32_t n, float eps, hipStream_t stream) {
  if (n == 0)
    return 0;
  HcPostNormKernel<false>
      <<<n, 1024, 0, stream>>>(x, residual, post, comb, out, flat, dim, eps);
  return LaunchStatus();
}

int glm53_hc_post_norm_half(const float* x, const float* residual,
                            const float* post, const float* comb, float* out,
                            uint16_t* flat_half, uint32_t dim, uint32_t n,
                            float eps, hipStream_t stream) {
  if (n == 0)
    return 0;
  HcPostNormKernel<true><<<n, 1024, 0, stream>>>(x, residual, post, comb, out,
                                                 flat_half, dim, eps);
  return LaunchStatus();
}

int glm53_hc_mean(const float* h, float* out, uint32_t dim, uint32_t n,
                  hipStream_t stream) {
  HcMeanKernel<<<dim3(Blocks(dim), n), kBlock, 0, stream>>>(h, out, dim);
  return LaunchStatus();
}

int glm53_hc_init(const float* x, float* h, uint32_t dim, uint32_t n,
                  hipStream_t stream) {
  HcInitKernel<<<dim3(Blocks(dim), n), kBlock, 0, stream>>>(x, h, dim);
  return LaunchStatus();
}

int glm53_conv(const float* x, float* state, const float* w, float* out,
               uint32_t channels, uint32_t n, hipStream_t stream) {
  ConvKernel<<<Blocks(channels), kBlock, 0, stream>>>(x, state, w, out,
                                                      channels, n);
  return LaunchStatus();
}

int glm53_conv_snap(const float* x, float* state, float* snaps, const float* w,
                    float* out, uint32_t channels, uint32_t n,
                    hipStream_t stream) {
  if (n <= 1 || snaps == nullptr)
    return glm53_conv(x, state, w, out, channels, n, stream);
  ConvSnapKernel<<<Blocks(channels), kBlock, 0, stream>>>(x, state, snaps, w,
                                                          out, channels, n);
  return LaunchStatus();
}

int glm53_kda_prep(float* q, float* k, const float* f, const float* dt_b,
                   const float* a, float* g, float* beta, uint32_t heads,
                   uint32_t n, float lower_bound, hipStream_t stream) {
  KdaPrepKernel<<<heads * n, kKdaDim, 0, stream>>>(q, k, f, dt_b, a, g, beta,
                                                   heads, lower_bound);
  return LaunchStatus();
}

int glm53_kda_scan(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out,
                   uint32_t heads, uint32_t n, hipStream_t stream) {
  KdaScanKernel<<<heads, kKdaDim, 0, stream>>>(state, q, k, v, g, beta, out,
                                               heads, n);
  return LaunchStatus();
}

int glm53_kda_scan_snap(float* state, float* snaps, const float* q,
                        const float* k, const float* v, const float* g,
                        const float* beta, float* out, uint32_t heads,
                        uint32_t n, hipStream_t stream) {
  if (n <= 1 || snaps == nullptr)
    return glm53_kda_scan(state, q, k, v, g, beta, out, heads, n, stream);
  KdaScanSnapKernel<<<heads, kKdaDim, 0, stream>>>(state, snaps, q, k, v, g,
                                                   beta, out, heads, n);
  return LaunchStatus();
}

int glm53_kda_chunk(float* state, const float* q, const float* k,
                    const float* v, const float* g, const float* beta,
                    float* out, uint32_t heads, uint32_t n,
                    hipStream_t stream) {
  if (n == 0)
    return 0;
  KdaChunkKernel<<<dim3(heads, kKdaRowBlocks), 256, 0, stream>>>(
      state, q, k, v, g, beta, out, heads, n);
  return LaunchStatus();
}

int glm53_kda_out(const float* o, const float* gate, const float* w, float* out,
                  uint32_t rows, float eps, hipStream_t stream) {
  KdaOutKernel<<<rows, kKdaDim, 0, stream>>>(o, gate, w, out, eps);
  return LaunchStatus();
}

int glm53_mla_attn(const float* q, const float* cache, const int32_t* cells,
                   const uint32_t* n_cells, uint32_t max_cells, float scale,
                   float* scores, float* out, uint32_t heads, uint32_t n,
                   hipStream_t stream) {
  if (n > 8 && heads == kAttnHeads) {
    MlaAttnTiledKernel<<<n, kAttnHeads * kAttnParts, 0, stream>>>(
        q, cache, cells, n_cells, max_cells, scale, out);
  } else {
    MlaAttnKernel<<<dim3(heads, n), kLatent, 0, stream>>>(
        q, cache, cells, n_cells, max_cells, scale, scores, out, heads);
  }
  return LaunchStatus();
}

int glm53_kpool_pool(const uint16_t* keys, const uint16_t* gates,
                     const float* ape, float* pooled, uint32_t first,
                     uint32_t count, uint32_t kpool, uint32_t dim,
                     hipStream_t stream) {
  if (count == 0)
    return 0;
  KpoolPoolKernel<<<dim3(Blocks(dim), count), kBlock, 0, stream>>>(
      keys, gates, ape, pooled, first, kpool, dim);
  return LaunchStatus();
}

int glm53_kpool_scores(const float* q, const float* w, const float* pooled,
                       uint32_t n_pool, uint32_t heads, uint32_t dim,
                       float scale, float* scores, uint32_t stride, uint32_t n,
                       hipStream_t stream) {
  if (heads * dim > 4096 || heads > 64 || n_pool == 0)
    return 1;
  if (n > 8 && heads == kKpoolHeads && dim == kKpoolDim) {
    KpoolScoresWmmaKernel<<<dim3((n_pool + kKpoolPools - 1) / kKpoolPools,
                                 (n + kKpoolTile - 1) / kKpoolTile),
                            kKpoolThreads, 0, stream>>>(
        q, w, pooled, n_pool, scale, scores, stride, n);
    return LaunchStatus();
  }
  if (KpoolLaneShape(heads, dim)) {
    KpoolScoresLaneKernel<<<dim3(KpoolLaneBlocks(n_pool), n), kBlock, 0,
                            stream>>>(q, w, pooled, n_pool, scale, scores,
                                      stride);
    return LaunchStatus();
  }
  const unsigned per_block = kBlock / WaveSize();
  KpoolScoresKernel<<<dim3((n_pool + per_block - 1) / per_block, n), kBlock, 0,
                      stream>>>(q, w, pooled, n_pool, heads, dim, scale, scores,
                                stride);
  return LaunchStatus();
}

int glm53_kpool_select(const float* scores, uint32_t stride, uint32_t pos0,
                       uint32_t top, uint32_t kpool, int tail, int32_t* cells,
                       uint32_t max_cells, uint32_t* n_cells, uint32_t n,
                       hipStream_t stream) {
  if (top * kpool + kpool > max_cells)
    return 1;
  KpoolSelectKernel<<<n, 1024, 0, stream>>>(scores, stride, pos0, top, kpool,
                                            tail, cells, max_cells, n_cells);
  return LaunchStatus();
}

int glm53_mla_cache_write_pos(const float* kv_norm, float* cache,
                              uint16_t* cache_f16, const float* ik_norm,
                              uint16_t* idx_keys, const float* ig,
                              uint16_t* idx_gates, const float* ape,
                              float* idx_pooled, const uint32_t* d_pos,
                              uint32_t lat, uint32_t ih, uint32_t kpool,
                              hipStream_t stream) {
  MlaCacheWritePosKernel<<<1, kBlock, 0, stream>>>(
      kv_norm, cache, cache_f16, ik_norm, idx_keys, ig, idx_gates, ape,
      idx_pooled, d_pos, lat, ih, kpool);
  return LaunchStatus();
}

int glm53_kpool_scores_pos(const float* q, const float* w, const float* pooled,
                           const uint32_t* d_pos, uint32_t kpool, uint32_t top,
                           uint32_t max_pools, uint32_t heads, uint32_t dim,
                           float scale, float* scores, uint32_t stride,
                           hipStream_t stream) {
  if (heads * dim > 4096 || heads > 64 || max_pools == 0)
    return 1;
  if (KpoolLaneShape(heads, dim)) {
    KpoolScoresPosLaneKernel<<<KpoolLaneBlocks(max_pools), kBlock, 0, stream>>>(
        q, w, pooled, d_pos, kpool, top, scale, scores);
    return LaunchStatus();
  }
  const unsigned per_block = kBlock / WaveSize();
  KpoolScoresPosKernel<<<(max_pools + per_block - 1) / per_block, kBlock, 0,
                         stream>>>(q, w, pooled, d_pos, kpool, top, heads, dim,
                                   scale, scores, stride);
  return LaunchStatus();
}

int glm53_kpool_select_pos(const float* scores, uint32_t stride,
                           const uint32_t* d_pos, uint32_t top, uint32_t kpool,
                           int tail, int32_t* cells, uint32_t max_cells,
                           uint32_t* n_cells, hipStream_t stream) {
  if (top * kpool + kpool > max_cells)
    return 1;
  KpoolSelectPosKernel<<<1, 1024, 0, stream>>>(
      scores, stride, d_pos, top, kpool, tail, cells, max_cells, n_cells);
  return LaunchStatus();
}

int glm53_moe_route(const float* logits, const float* bias, int32_t* ids,
                    float* weights, uint32_t n_expert, uint32_t k, int norm,
                    float scale, uint32_t n, hipStream_t stream) {
  if (n_expert > 1024 || k > n_expert)
    return 1;
  const unsigned threads = (n_expert + 31) / 32 * 32;
  MoeRouteKernel<<<n, threads, 0, stream>>>(logits, bias, ids, weights,
                                            n_expert, k, norm, scale);
  return LaunchStatus();
}

int glm53_swiglu(const float* gate, const float* up, float* out, uint32_t count,
                 float limit, hipStream_t stream) {
  SwigluKernel<<<Blocks(count), kBlock, 0, stream>>>(gate, up, out, count,
                                                     limit);
  return LaunchStatus();
}

int glm53_moe_combine(const float* y, const float* weights, const float* shared,
                      float* out, uint32_t k, uint32_t dim, uint32_t n,
                      hipStream_t stream) {
  MoeCombineKernel<<<dim3(Blocks(dim), n), kBlock, 0, stream>>>(
      y, weights, shared, out, k, dim);
  return LaunchStatus();
}

int glm53_add(const float* a, const float* b, float* out, uint32_t count,
              hipStream_t stream) {
  if (count == 0)
    return 0;
  AddKernel<<<Blocks(count), kBlock, 0, stream>>>(a, b, out, count);
  return LaunchStatus();
}

int glm53_conv_qkv(const float* q_in, const float* k_in, const float* v_in,
                   float* state, float* snaps, uint64_t snap_stride,
                   const float* wq, const float* wk, const float* wv,
                   float* q_out, float* k_out, float* v_out, uint32_t channels,
                   uint32_t n, hipStream_t stream) {
  if (n == 0)
    return 0;
  ConvQkvKernel<<<dim3(Blocks(channels), 3), kBlock, 0, stream>>>(
      q_in, k_in, v_in, state, snaps, snap_stride, wq, wk, wv, q_out, k_out,
      v_out, channels, n);
  return LaunchStatus();
}

int glm53_kda_fused_decode(float* state, float* snaps, const float* q,
                           const float* k, const float* v, const float* f,
                           const float* dt_b, const float* a,
                           const float* beta_in, const float* g2,
                           const float* ssm_norm, float* out, uint32_t heads,
                           uint32_t n, float lower_bound, float rms_eps,
                           hipStream_t stream) {
  if (n == 0)
    return 0;
  KdaSnapPtrs sp{};
  if (snaps != nullptr && n > 1) {
    const uint64_t snap_stride =
        static_cast<uint64_t>(heads) * kKdaDim * kKdaDim;
    const uint32_t cnt = n - 1 < 7 ? n - 1 : 7;
    for (uint32_t t = 0; t < cnt; ++t)
      sp.p[t] = snaps + static_cast<uint64_t>(t) * snap_stride;
  }
  KdaFusedDecodeKernel<<<heads, kKdaDim, 0, stream>>>(
      state, sp, q, k, v, f, dt_b, a, beta_in, g2, ssm_norm, out, heads, n,
      lower_bound, rms_eps);
  return LaunchStatus();
}

int glm53_kda_fused_decode_snaps(float* state, float* const* snap_slots,
                                 uint32_t n_snaps, const float* q,
                                 const float* k, const float* v, const float* f,
                                 const float* dt_b, const float* a,
                                 const float* beta_in, const float* g2,
                                 const float* ssm_norm, float* out,
                                 uint32_t heads, uint32_t n, float lower_bound,
                                 float rms_eps, hipStream_t stream) {
  if (n == 0)
    return 0;
  KdaSnapPtrs sp{};
  if (snap_slots != nullptr && n > 1) {
    const uint32_t cnt = n_snaps < 7 ? n_snaps : 7;
    for (uint32_t t = 0; t < cnt; ++t)
      sp.p[t] = snap_slots[t];
  }
  KdaFusedDecodeKernel<<<heads, kKdaDim, 0, stream>>>(
      state, sp, q, k, v, f, dt_b, a, beta_in, g2, ssm_norm, out, heads, n,
      lower_bound, rms_eps);
  return LaunchStatus();
}

int glm53_kda_rollback(float* const* kda_dst, const float* const* kda_src,
                       uint64_t kda_floats, float* const* conv_dst,
                       const float* const* conv_src, uint64_t conv_1_floats,
                       uint64_t conv_snap_stride, uint32_t n_layers,
                       uint32_t snap_idx, hipStream_t stream) {
  if (n_layers == 0)
    return 0;
  if (kda_floats % 4 != 0 || conv_1_floats % 4 != 0)
    return 1;
  KdaRollbackKernel<<<dim3(16, n_layers), kBlock, 0, stream>>>(
      kda_dst, kda_src, kda_floats, conv_dst, conv_src, conv_1_floats,
      conv_snap_stride, snap_idx);
  return LaunchStatus();
}

uint32_t glm53_screen_top() {
  return kScreenTop;
}

uint64_t glm53_screen_bytes(uint32_t M, uint32_t K) {
  const uint64_t groups = static_cast<uint64_t>(M) * (K / kScreenGroup);
  return groups * 16 + groups * sizeof(__half);
}

int glm53_screen_quantize(int type, const void* w, void* screen, uint32_t M,
                          uint32_t K, hipStream_t stream) {
  if (K % kScreenGroup != 0 || w == nullptr || screen == nullptr ||
      (type != kScreenQ8_0 && (type != kScreenQ6_K || K % kQ6kValues != 0)))
    return 1;
  const uint64_t groups = static_cast<uint64_t>(M) * (K / kScreenGroup);
  auto* codes = static_cast<uint8_t*>(screen);
  auto* scales = reinterpret_cast<__half*>(codes + groups * 16);
  const auto grid = static_cast<uint32_t>((groups + 255) / 256);
  if (type == kScreenQ8_0)
    ScreenQuantizeQ8Kernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), codes, scales, M, K);
  else
    ScreenQuantizeQ6KKernel<<<grid, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), codes, scales, M, K);
  return LaunchStatus();
}

int glm53_screen_head(int type, const void* screen, const void* w,
                      const float* x, float* scratch_y, int32_t* out_idx,
                      float* out_val, uint32_t M, uint32_t K,
                      hipStream_t stream) {
  if (K % kScreenGroup != 0 || M < kScreenTop ||
      (type != kScreenQ8_0 && (type != kScreenQ6_K || K % kQ6kValues != 0)))
    return 1;
  const uint64_t groups = static_cast<uint64_t>(M) * (K / kScreenGroup);
  const auto* codes = static_cast<const uint8_t*>(screen);
  const auto* scales = reinterpret_cast<const __half*>(codes + groups * 16);
  ScreenGemvKernel<<<(M + 7) / 8, 256, 0, stream>>>(codes, scales, x, scratch_y,
                                                    M, K);
  ScreenTopKernel<<<1, 1024, 0, stream>>>(scratch_y, M, out_idx);
  if (type == kScreenQ8_0)
    ScreenRerankQ8Kernel<<<kScreenTop / 8, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, out_idx, out_val, K);
  else
    ScreenRerankQ6KKernel<<<kScreenTop / 8, 256, 0, stream>>>(
        static_cast<const uint8_t*>(w), x, out_idx, out_val, K);
  return LaunchStatus();
}

int glm53_screen_head_topk(const void* screen, const void* w_q8, const float* x,
                           uint32_t rows, void* scratch_x16, float* scratch_y,
                           int32_t* scratch_idx, float* scratch_val,
                           float* out_vals, int32_t* out_ids, uint32_t topk,
                           uint32_t M, uint32_t K, hipStream_t stream) {
  if (rows == 0 || rows > 16 || topk == 0 || topk > kScreenTop ||
      K % (kScreenGroup * 4) != 0 || M < kScreenTop || scratch_x16 == nullptr) {
    return 1;
  }
  const uint64_t groups = static_cast<uint64_t>(M) * (K / kScreenGroup);
  const auto* codes = static_cast<const uint8_t*>(screen);
  const auto* scales = reinterpret_cast<const __half*>(codes + groups * 16);
  auto* x16 = static_cast<_Float16*>(scratch_x16);
  ScreenPackX16Kernel<<<dim3((K + 255) / 256, 16), 256, 0, stream>>>(x, x16,
                                                                     rows, K);
  ScreenGemvWmmaKernel<<<(M + 63) / 64, 128, 0, stream>>>(
      codes, scales, x16, scratch_y, rows, M, K);
  ScreenTopBatchKernel<<<rows, 1024, 0, stream>>>(scratch_y, M, scratch_idx);
  ScreenRerankQ8BatchKernel<<<dim3(kScreenTop / 8, rows), 256, 0, stream>>>(
      static_cast<const uint8_t*>(w_q8), x, scratch_idx, scratch_val, K);
  ScreenTopKSelectKernel<<<rows, kScreenTop, 0, stream>>>(
      scratch_val, scratch_idx, out_vals, out_ids, topk);
  return LaunchStatus();
}

int glm53_draft_argmax(const float* logits, uint32_t n, int compute_prob,
                       void* scratch, int32_t* out_idx, float* out_prob,
                       hipStream_t stream) {
  if (n == 0 || scratch == nullptr || out_idx == nullptr)
    return 1;
  auto* b_max = static_cast<float*>(scratch);
  auto* b_idx = reinterpret_cast<int32_t*>(b_max + kArgmaxBlocks);
  DraftArgmaxStage1Kernel<<<kArgmaxBlocks, 256, 0, stream>>>(logits, n, b_max,
                                                             b_idx);
  DraftArgmaxStage2Kernel<<<1, 256, 0, stream>>>(
      b_max, b_idx, logits, n, compute_prob, out_idx, out_prob);
  return LaunchStatus();
}

int glm53_hc_pre_norm_half(const float* h, const float* pre,
                           const float* norm_w, float* xn, uint16_t* x_half,
                           uint32_t dim, uint32_t n, float eps,
                           hipStream_t stream) {
  if (n == 0)
    return 0;
  HcPreNormHalfKernel<<<n, kBlock, 0, stream>>>(
      h, const_cast<float*>(pre), norm_w, xn, x_half, dim, eps, HcCoeffArgs{});
  return LaunchStatus();
}

int glm53_hc_coeffs_pre_norm_half(const float* mixes, const float* scale,
                                  const float* base, float* pre, float* post,
                                  float* comb, float hc_eps, uint32_t iters,
                                  const float* h, const float* norm_w,
                                  float* xn, uint16_t* x_half, uint32_t dim,
                                  uint32_t n, float eps, hipStream_t stream) {
  if (n == 0)
    return 0;
  HcPreNormHalfKernel<<<n, kBlock, 0, stream>>>(
      h, pre, norm_w, xn, x_half, dim, eps,
      HcCoeffArgs{mixes, scale, base, post, comb, hc_eps, iters});
  return LaunchStatus();
}

int glm53_kda_out_half(const float* o, const float* gate, const float* w,
                       uint16_t* out_half, uint32_t rows, float eps,
                       hipStream_t stream) {
  if (rows == 0)
    return 0;
  KdaOutHalfKernel<<<rows, kKdaDim, 0, stream>>>(o, gate, w, out_half, eps);
  return LaunchStatus();
}

int glm53_swiglu_half(const float* gate, const float* up, uint16_t* out_half,
                      uint32_t count, float limit, hipStream_t stream) {
  if (count == 0)
    return 0;
  SwigluHalfKernel<<<Blocks(count), kBlock, 0, stream>>>(gate, up, out_half,
                                                         count, limit);
  return LaunchStatus();
}

int glm53_concat_norm(const float* e, const float* enorm, const float* h,
                      const float* hnorm, float* out, uint32_t dim, uint32_t n,
                      float eps, hipStream_t stream) {
  if (n == 0)
    return 0;
  ConcatNormKernel<<<n, kBlock, 0, stream>>>(e, enorm, h, hnorm, out, dim, eps);
  return LaunchStatus();
}

int glm53_dfly_cells(const int32_t* sel, const uint32_t* sel_n, uint32_t a,
                     uint32_t n, int32_t* cells, uint32_t* n_cells,
                     uint32_t stride, hipStream_t stream) {
  if (n == 0)
    return 0;
  DflyCellsKernel<<<n, 256, 0, stream>>>(sel, sel_n, a, cells, n_cells, stride);
  return LaunchStatus();
}

int glm53_dfly_block_attn(float* ctx, const float* q, const float* blocks,
                          const float* gates, const float* gate_bias,
                          const float* rel_bias, const float* sink,
                          uint32_t heads, uint32_t dim, uint32_t slot,
                          uint32_t bias_stride, float scale,
                          hipStream_t stream) {
  if (heads == 0 || slot >= 16 || slot >= bias_stride)
    return 1;
  DflyBlockAttnKernel<<<heads, 64, 0, stream>>>(ctx, q, blocks, gates,
                                                gate_bias, rel_bias, sink, dim,
                                                slot, bias_stride, scale);
  return LaunchStatus();
}

}  // extern "C"
