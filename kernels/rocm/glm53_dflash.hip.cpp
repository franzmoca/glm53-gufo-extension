// DFlash2 drafter kernels (glm53_dflash.h). The block attention, top-k and
// selector kernels are Gufo's Inkling 2 Mini DFlash2 kernels
// (src/models/inkling2/hip/dflash2.hip) with F32 outputs in place of the
// int8 copies its GEMVs read; the rest take the hidden size as a parameter.
#include "glm53_dflash.h"

#include <hip/hip_fp16.h>

#include <algorithm>
#include <cmath>
#include <cstdint>

namespace {

constexpr int kBlock = GLM53_DFLASH_BLOCK;
constexpr int kHeads = GLM53_DFLASH_HEADS;
constexpr int kKvHeads = GLM53_DFLASH_KV_HEADS;
constexpr int kHead = GLM53_DFLASH_HEAD;
constexpr int kQ = kHeads * kHead;
constexpr int kKV = kKvHeads * kHead;
constexpr int kTopK = GLM53_DFLASH_TOPK;
constexpr int kRank = GLM53_DFLASH_RANK;
constexpr int kAttnSplits = GLM53_DFLASH_ATTN_SPLITS;
constexpr int kHc = 4;

int Status() {
  return hipGetLastError() == hipSuccess ? 0 : -1;
}

__device__ __forceinline__ float wsum(float v) {
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v += __shfl_xor(v, o, 32);
  return v;
}

__global__ void TapKernel(const float* h, float* out, uint32_t dim,
                          uint32_t ld) {
  const uint32_t i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= dim)
    return;
  const size_t t = blockIdx.y;
  const float* ht = h + t * kHc * dim;
  float sum = ht[i];
  for (int s = 1; s < kHc; ++s)
    sum += ht[s * dim + i];
  out[t * ld + i] = sum * (1.0F / kHc);
}

__global__ void DynConvKernel(const float* x, const float* coef,
                              const float* base, int side, float* out,
                              uint32_t n, uint32_t dim, uint32_t groups) {
  const size_t i = static_cast<size_t>(blockIdx.x) * 256 + threadIdx.x;
  if (i >= static_cast<size_t>(n) * dim)
    return;
  const uint32_t t = i / dim, c = i % dim, g = c / (dim / groups);
  const float* cf =
      coef + static_cast<size_t>(t) * 4 * groups + side * 2 * groups;
  const float* b = base + static_cast<size_t>(side) * 2 * dim;
  float y = (b[c] + cf[g]) * x[i];
  if (t % kBlock != 0)
    y += (b[dim + c] + cf[groups + g]) * x[i - dim];
  out[i] = y;
}

// Block of 256 threads per row; dim / 256 channels a thread.
__global__ void __launch_bounds__(256)
    ConvAddNormKernel(const float* y, const float* coef, const float* base,
                      float* x, const float* w, float* h, uint32_t dim,
                      uint32_t groups, float eps) {
  __shared__ float red[8];
  const uint32_t r = blockIdx.x, gs = dim / groups;
  const float* cf = coef + static_cast<size_t>(r) * 4 * groups + 2 * groups;
  const float* b = base + 2 * static_cast<size_t>(dim);
  float ss = 0.F;
  for (uint32_t c = threadIdx.x; c < dim; c += 256) {
    const size_t o = static_cast<size_t>(r) * dim + c;
    const uint32_t g = c / gs;
    float yc = (b[c] + cf[g]) * y[o];
    if (r % kBlock != 0)
      yc += (b[dim + c] + cf[groups + g]) * y[o - dim];
    const float v = x[o] + yc;
    x[o] = v;
    ss += v * v;
  }
  ss = wsum(ss);
  if (threadIdx.x % 32 == 0)
    red[threadIdx.x / 32] = ss;
  __syncthreads();
  float tot = 0.F;
#pragma unroll
  for (int i = 0; i < 8; ++i)
    tot += red[i];
  const float inv = rsqrtf(tot / dim + eps);
  for (uint32_t c = threadIdx.x; c < dim; c += 256) {
    const size_t o = static_cast<size_t>(r) * dim + c;
    h[o] = x[o] * inv * w[c];
  }
}

// NeoX rotation of one 128-dim head held as lane values d and d + 64.
__device__ __forceinline__ void rope_pair(float& x0, float& x1, int d, int p,
                                          float theta) {
  const float inv = powf(theta, -(2.F * d) / kHead);
  float sn, cs;
  sincosf(p * inv, &sn, &cs);
  const float a = x0, b = x1;
  x0 = a * cs - b * sn;
  x1 = b * cs + a * sn;
}

__global__ void __launch_bounds__(64)
    QkKernel(float* q, float* k, const float* qn, const float* kn, int pos,
             float theta, float eps) {
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, d = threadIdx.x;
  const bool isq = h < kHeads;
  float* x = isq ? q + static_cast<size_t>(r) * kQ + h * kHead
                 : k + static_cast<size_t>(r) * kKV + (h - kHeads) * kHead;
  const float* w = isq ? qn : kn;
  float x0 = x[d], x1 = x[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + eps);
  x0 = x0 * inv * w[d];
  x1 = x1 * inv * w[d + 64];
  rope_pair(x0, x1, d, pos + r, theta);
  x[d] = x0;
  x[d + 64] = x1;
}

__global__ void __launch_bounds__(64) KvStoreKernel(glm53_dflash_kv_args a) {
  __shared__ float red[2];
  const int r = blockIdx.x, h = blockIdx.y, l = blockIdx.z, d = threadIdx.x;
  const float* kr = a.k[l] + static_cast<size_t>(r) * a.ld + h * kHead;
  float x0 = kr[d], x1 = kr[d + 64];
  const float ss = wsum(x0 * x0 + x1 * x1);
  if ((d & 31) == 0)
    red[d / 32] = ss;
  __syncthreads();
  const float inv = rsqrtf((red[0] + red[1]) / kHead + a.eps);
  x0 = x0 * inv * a.knorm[l][d];
  x1 = x1 * inv * a.knorm[l][d + 64];
  const int p = a.pos0 + r;
  rope_pair(x0, x1, d, p, a.theta);
  const size_t row = static_cast<size_t>(p % a.cap) * kKV + h * kHead;
  a.kc[l][row + d] = static_cast<_Float16>(x0);
  a.kc[l][row + d + 64] = static_cast<_Float16>(x1);
  const float* vr = a.v[l] + static_cast<size_t>(r) * a.ld + h * kHead;
  a.vc[l][row + d] = static_cast<_Float16>(vr[d]);
  a.vc[l][row + d + 64] = static_cast<_Float16>(vr[d + 64]);
}

// ---- block attention (Inkling's k_attn_kv / k_attn_combine2) --------------
// Grid (KV head, split), 256 threads. Each 32-key tile of K and V is read once
// into LDS (F16; the block's own keys rounded from F32) for the head's 32
// query rows (4 query heads x 8 block rows). Waves 0-3 take the scores with
// F16 WMMA; then wave w owns rows 4w..4w+3: the online softmax per row and
// tile. One partial (max, sum, values) per query head, row and split.
struct AttnK {
  glm53_dflash_attn_args a;
  int nsplits;
};
typedef _Float16 v16h_t __attribute__((ext_vector_type(16)));
typedef float v8f_t __attribute__((ext_vector_type(8)));
__device__ __forceinline__ v16h_t cat16(uint4 x, uint4 y) {
  union {
    uint4 u[2];
    v16h_t v;
  } t;
  t.u[0] = x;
  t.u[1] = y;
  return t.v;
}
constexpr int kQPerKv = kHeads / kKvHeads;  // 4
__global__ void __launch_bounds__(256) AttnKvKernel(AttnK ak) {
  const glm53_dflash_attn_args& a = ak.a;
  constexpr int NQ = kBlock, NR = kQPerKv, KP = kHead + 8;  // padded K row
  constexpr int SR = NR * NQ + 1;                           // padded score row
  const int kvh = blockIdx.x, split = blockIdx.y, t = threadIdx.x, w = t / 32,
            l = t % 32;
  const int pos = a.pos;
  const int lo = max(a.first, max(0, pos - a.window));
  const int nctx = pos - lo, nkeys = nctx + kBlock;
  const int nsplits = ak.nsplits;
  const int per = ((nkeys + nsplits - 1) / nsplits + 31) / 32 * 32;
  const int k0 = split * per, k1 = min(nkeys, k0 + per);
  constexpr float scale = 0.08838834764831845F;
  __shared__ __attribute__((aligned(16))) _Float16 sk[32][KP];
  __shared__ __attribute__((aligned(16))) _Float16 sv[32][kHead];
  __shared__ float ss[32][SR];  // [key][row] scores
  __shared__ float4 sp[8][32];  // [wave][key] -> p of rows 4w..4w+3
  const int kb = w & 1, qg = (w >> 1) & 1, j16 = l & 15;
  const int Rq = qg * 16 + j16;  // query row: head kvh * 4 + Rq / 8, row Rq % 8
  v16h_t bq[8];
  if (w < 4) {
    const float* qp =
        a.q + static_cast<size_t>(Rq % NQ) * kQ + (kvh * NR + Rq / NQ) * kHead;
#pragma unroll
    for (int c = 0; c < 8; ++c) {
      const float4* q4 = reinterpret_cast<const float4*>(qp + 16 * c);
      v16h_t v;
#pragma unroll
      for (int i = 0; i < 4; ++i) {
        const float4 x = q4[i];
        v[4 * i] = static_cast<_Float16>(x.x * scale);
        v[4 * i + 1] = static_cast<_Float16>(x.y * scale);
        v[4 * i + 2] = static_cast<_Float16>(x.z * scale);
        v[4 * i + 3] = static_cast<_Float16>(x.w * scale);
      }
      bq[c] = v;
    }
  }
  // thread t loads 16 dims (16p..16p+15) of key t / 8 of a tile
  const int lk = t / 8, lp = t % 8;
  uint4 rk[2], rv[2];
  auto fetch = [&](int t0) {
    const int j = t0 + lk;
    if (j < k1 && j < nctx) {
      int c = lo + j;
      if (c >= a.cap)
        c -= a.cap * (c / a.cap);
      const size_t row = static_cast<size_t>(c) * kKV + kvh * kHead + 16 * lp;
      rk[0] = *reinterpret_cast<const uint4*>(a.kc + row);
      rk[1] = *reinterpret_cast<const uint4*>(a.kc + row + 8);
      rv[0] = *reinterpret_cast<const uint4*>(a.vc + row);
      rv[1] = *reinterpret_cast<const uint4*>(a.vc + row + 8);
    } else if (j < k1) {
      const size_t row =
          static_cast<size_t>(j - nctx) * kKV + kvh * kHead + 16 * lp;
      _Float16 hk[16], hv[16];
#pragma unroll
      for (int i = 0; i < 16; ++i) {
        hk[i] = static_cast<_Float16>(a.k[row + i]);
        hv[i] = static_cast<_Float16>(a.v[row + i]);
      }
      __builtin_memcpy(rk, hk, 32);
      __builtin_memcpy(rv, hv, 32);
    } else {
      rk[0] = rk[1] = rv[0] = rv[1] = make_uint4(0, 0, 0, 0);
    }
  };
  float m[NR], s[NR];
  float4 o[NR];
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    m[r] = -INFINITY;
    s[r] = 0.F;
    o[r] = make_float4(0.F, 0.F, 0.F, 0.F);
  }
  if (k0 < k1)
    fetch(k0);
  for (int t0 = k0; t0 < k1; t0 += 32) {
    __syncthreads();  // the previous tile is consumed
    *reinterpret_cast<uint4*>(&sk[lk][16 * lp]) = rk[0];
    *reinterpret_cast<uint4*>(&sk[lk][16 * lp + 8]) = rk[1];
    *reinterpret_cast<uint4*>(&sv[lk][16 * lp]) = rv[0];
    *reinterpret_cast<uint4*>(&sv[lk][16 * lp + 8]) = rv[1];
    __syncthreads();
    if (t0 + 32 < k1)
      fetch(t0 + 32);
    if (w < 4) {
      const _Float16* kr = sk[kb * 16 + j16];
      v8f_t c = {0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int q = 0; q < 8; ++q)
        c = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
            cat16(*reinterpret_cast<const uint4*>(kr + 16 * q),
                  *reinterpret_cast<const uint4*>(kr + 16 * q + 8)),
            bq[q], c);
      const int half = l >> 4;
#pragma unroll
      for (int i = 0; i < 8; ++i)
        ss[kb * 16 + 2 * i + half][Rq] = c[i];
    }
    __syncthreads();
    const bool valid = t0 + l < k1;
    float pr[NR];
#pragma unroll
    for (int r = 0; r < NR; ++r) {
      const float x = valid ? ss[l][NR * w + r] : -INFINITY;
      float mt = x;
#pragma unroll
      for (int y = 16; y > 0; y >>= 1)
        mt = fmaxf(mt, __shfl_xor(mt, y, 32));
      const float mn = fmaxf(m[r], mt), al = __expf(m[r] - mn);
      pr[r] = __expf(x - mn);
      s[r] = s[r] * al + pr[r];
      o[r].x *= al;
      o[r].y *= al;
      o[r].z *= al;
      o[r].w *= al;
      m[r] = mn;
    }
    sp[w][l] = make_float4(pr[0], pr[1], pr[2], pr[3]);
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
    const int nk = min(32, k1 - t0);
#pragma unroll 8
    for (int k = 0; k < nk; ++k) {
      const uint2 raw = *reinterpret_cast<const uint2*>(&sv[k][4 * l]);
      const __half2* hp = reinterpret_cast<const __half2*>(&raw);
      const float2 v01 = __half22float2(hp[0]), v23 = __half22float2(hp[1]);
      const float4 p = sp[w][k];
      const float pp[NR] = {p.x, p.y, p.z, p.w};
#pragma unroll
      for (int r = 0; r < NR; ++r) {
        o[r].x += pp[r] * v01.x;
        o[r].y += pp[r] * v01.y;
        o[r].z += pp[r] * v23.x;
        o[r].w += pp[r] * v23.y;
      }
    }
  }
#pragma unroll
  for (int r = 0; r < NR; ++r) {
    const float st = wsum(s[r]);
    const int R = NR * w + r, h = kvh * NR + R / NQ, row = R % NQ;
    float* e = a.ws + ((static_cast<size_t>(h) * nsplits + split) * NQ + row) *
                          (kHead + 2);
    e[2 + 4 * l] = o[r].x;
    e[3 + 4 * l] = o[r].y;
    e[4 + 4 * l] = o[r].z;
    e[5 + 4 * l] = o[r].w;
    if (l == 0) {
      e[0] = m[r];
      e[1] = st;
    }
  }
}
static_assert(kAttnSplits <= 32, "AttnCombineKernel reduces splits in a wave");
__global__ void __launch_bounds__(128) AttnCombineKernel(AttnK ak) {
  const glm53_dflash_attn_args& a = ak.a;
  constexpr int NQ = kBlock;
  const int h = blockIdx.x, r = blockIdx.y, d = threadIdx.x;
  const int nsplits = ak.nsplits;
  const float* ws = a.ws + static_cast<size_t>(h) * nsplits * NQ * (kHead + 2);
  __shared__ float sf[kAttnSplits], ssum[kAttnSplits];
  __shared__ float smax;
  float mx = -INFINITY;
  if (d < nsplits) {
    const float* e = ws + (static_cast<size_t>(d) * NQ + r) * (kHead + 2);
    mx = e[0];
    ssum[d] = e[1];
  }
  float v = mx;
#pragma unroll
  for (int o = 16; o > 0; o >>= 1)
    v = fmaxf(v, __shfl_xor(v, o, 32));
  if (d == 0)
    smax = v;
  __syncthreads();
  const float mm = smax;
  if (d < nsplits)
    sf[d] = mx == -INFINITY ? 0.F : __expf(mx - mm);
  __syncthreads();
  float ssv = 0.F, oo = 0.F;
#pragma unroll 8
  for (int x = 0; x < nsplits; ++x) {
    const float f = sf[x];
    ssv += ssum[x] * f;
    oo += ws[(static_cast<size_t>(x) * NQ + r) * (kHead + 2) + 2 + d] * f;
  }
  a.out[static_cast<size_t>(r) * kQ + h * kHead + d] = oo / ssv;
}

// ---- top-16 (Inkling's k_tk_gmax / k_tk_select) -------------------------
// Keys ordered like the floats (larger float, larger key).
__device__ __forceinline__ uint32_t fkey(float v) {
  const uint32_t u = __float_as_uint(v);
  return (u & 0x80000000U) ? ~u : (u | 0x80000000U);
}
__device__ __forceinline__ float kfloat(uint32_t k) {
  return __uint_as_float((k & 0x80000000U) ? (k & 0x7FFFFFFFU) : ~k);
}
// Stage 1: the key of each 32-column group's largest value.
__global__ void __launch_bounds__(256)
    TkGroupMaxKernel(const float* __restrict__ x, int ld, int n, int ng,
                     uint32_t* __restrict__ gk) {
  const int row = blockIdx.y, g = blockIdx.x * 256 + threadIdx.x;
  if (g >= ng)
    return;
  const float4* p = reinterpret_cast<const float4*>(
      x + static_cast<size_t>(row) * ld + 32 * g);
  float m = -INFINITY;
  if (32 * g + 32 <= n && ld % 4 == 0) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const float4 v = p[i];
      m = fmaxf(m, fmaxf(fmaxf(v.x, v.y), fmaxf(v.z, v.w)));
    }
  } else {
    for (int c = 32 * g; c < min(n, 32 * g + 32); ++c)
      m = fmaxf(m, x[static_cast<size_t>(row) * ld + c]);
  }
  gk[static_cast<size_t>(row) * ng + g] = fkey(m);
}
// The kk-th largest key (1-based) among key(i), i < count, MSB first in four
// 8-bit passes over a 256-bin LDS histogram; *above gets the number of keys
// larger than it.
template<class K>
__device__ uint32_t radix_kth(K key, int count, int kk, unsigned* hist,
                              int* above) {
  __shared__ uint32_t s_prefix;
  __shared__ int s_kk;
  uint32_t prefix = 0, mask = 0;
  int left = kk;
  for (int shift = 24; shift >= 0; shift -= 8) {
    if (threadIdx.x < 256)
      hist[threadIdx.x] = 0;
    __syncthreads();
    for (int i = threadIdx.x; i < count; i += blockDim.x) {
      const uint32_t x = key(i);
      if ((x & mask) == prefix)
        atomicAdd(&hist[(x >> shift) & 255], 1U);
    }
    __syncthreads();
    if (threadIdx.x < 32) {  // wave 0: bins 8l..8l+7, from the top
      const int l = threadIdx.x;
      unsigned v[8], sum = 0;
#pragma unroll
      for (int b = 0; b < 8; ++b) {
        v[b] = hist[255 - (8 * l + b)];
        sum += v[b];
      }
      unsigned inc = sum;
#pragma unroll
      for (int o = 1; o < 32; o <<= 1) {
        const unsigned t = __shfl_up(inc, o, 32);
        if (l >= o)
          inc += t;
      }
      const unsigned before = inc - sum;
      if (before < static_cast<unsigned>(left) &&
          inc >= static_cast<unsigned>(left)) {
        unsigned run = before;
        for (int b = 0; b < 8; ++b) {
          if (run + v[b] >= static_cast<unsigned>(left)) {
            s_prefix =
                prefix | (static_cast<uint32_t>(255 - (8 * l + b)) << shift);
            s_kk = left - static_cast<int>(run);
            break;
          }
          run += v[b];
        }
      }
    }
    __syncthreads();
    prefix = s_prefix;
    left = s_kk;
    mask |= 255U << shift;
    __syncthreads();
  }
  *above = kk - left;
  return prefix;
}
// Stage 2, 1024 threads per row: the groups whose maximum reaches the 16th
// largest group maximum hold the top 16; their values go to LDS and the top
// 16 of them (lowest ids among ties) are ordered.
constexpr int kTkMaxGroups = 256, kTkThreads = 1024, kTkEqList = 1024;
__global__ void __launch_bounds__(kTkThreads)
    TkSelectKernel(const float* __restrict__ x, int ld, int n, int ng,
                   const uint32_t* __restrict__ gk, float* vals, int32_t* ids) {
  constexpr int KOUT = kTopK;
  __shared__ unsigned hist[256];
  __shared__ uint32_t ck[kTkMaxGroups * 32];
  __shared__ int glist[kTkMaxGroups];
  __shared__ int wsums[2][kTkThreads / 32];
  __shared__ int s_ngl, s_neq;
  __shared__ int eq_list[kTkEqList];
  __shared__ uint32_t sel_k[KOUT];
  __shared__ int sel_i[KOUT];
  const int row = blockIdx.x, t = threadIdx.x, l = t % 32, w = t / 32;
  const uint32_t* g = gk + static_cast<size_t>(row) * ng;
  int gt_groups;
  const uint32_t T =
      radix_kth([&](int i) { return g[i]; }, ng, KOUT, hist, &gt_groups);
  const int per = (ng + kTkThreads - 1) / kTkThreads;
  const int g0 = t * per, g1 = min(ng, g0 + per);
  int ngt = 0, neq = 0;
  for (int i = g0; i < g1; ++i) {
    const uint32_t k = g[i];
    ngt += k > T;
    neq += k == T;
  }
  int pgt = ngt, peq = neq;
#pragma unroll
  for (int o = 1; o < 32; o <<= 1) {
    const int a = __shfl_up(pgt, o, 32), b = __shfl_up(peq, o, 32);
    if (l >= o) {
      pgt += a;
      peq += b;
    }
  }
  if (l == 31) {
    wsums[0][w] = pgt;
    wsums[1][w] = peq;
  }
  __syncthreads();
  int bgt = 0, beq = 0, tgt = 0;
  for (int i = 0; i < kTkThreads / 32; ++i) {
    if (i < w) {
      bgt += wsums[0][i];
      beq += wsums[1][i];
    }
    tgt += wsums[0][i];
  }
  {
    int ogt = bgt + pgt - ngt, oeq = tgt + beq + peq - neq;
    for (int i = g0; i < g1; ++i) {
      const uint32_t k = g[i];
      if (k > T)
        glist[ogt++] = i;
      else if (k == T && oeq < kTkMaxGroups)
        glist[oeq++] = i;
    }
  }
  if (t == 0) {
    int teq = 0;
    for (int i = 0; i < kTkThreads / 32; ++i)
      teq += wsums[1][i];
    s_ngl = min(kTkMaxGroups, tgt + teq);
  }
  __syncthreads();
  const int ngl = s_ngl, nc = ngl * 32;
  for (int i = t; i < nc; i += kTkThreads) {
    const int c = glist[i / 32] * 32 + i % 32;
    ck[i] = c < n ? fkey(x[static_cast<size_t>(row) * ld + c]) : 0U;
  }
  __syncthreads();
  int nabove;
  const uint32_t V =
      radix_kth([&](int i) { return ck[i]; }, nc, KOUT, hist, &nabove);
  if (t == 0) {
    s_ngl = 0;
    s_neq = 0;
  }
  __syncthreads();
  for (int i = t; i < nc; i += kTkThreads) {
    const uint32_t k = ck[i];
    const int c = glist[i / 32] * 32 + i % 32;
    if (k > V) {
      const int p = atomicAdd(&s_ngl, 1);
      sel_k[p] = k;
      sel_i[p] = c;
    }
  }
  __syncthreads();
  const int need = KOUT - nabove;  // >= 1
  for (int i = t; i < nc; i += kTkThreads)
    if (ck[i] == V) {
      const int p = atomicAdd(&s_neq, 1);
      if (p < kTkEqList)
        eq_list[p] = glist[i / 32] * 32 + i % 32;
    }
  __syncthreads();
  const int neqv = s_neq;
  if (neqv <= kTkEqList) {
    for (int e = t; e < neqv; e += kTkThreads) {
      const int id = eq_list[e];
      int r = 0;
      for (int j = 0; j < neqv; ++j)
        r += eq_list[j] < id;
      if (r < need) {
        sel_k[nabove + r] = V;
        sel_i[nabove + r] = id;
      }
    }
  } else {
    for (int i = t; i < nc; i += kTkThreads)
      if (ck[i] == V) {
        const int id = glist[i / 32] * 32 + i % 32;
        int r = 0;
        for (int j = 0; j < nc; ++j)
          r += ck[j] == V && glist[j / 32] * 32 + j % 32 < id;
        if (r < need) {
          sel_k[nabove + r] = V;
          sel_i[nabove + r] = id;
        }
      }
  }
  __syncthreads();
  if (t < KOUT) {  // rank sort: larger first, then lower id
    const uint32_t k = sel_k[t];
    const int id = sel_i[t];
    int r = 0;
    for (int j = 0; j < KOUT; ++j)
      r += sel_k[j] > k || (sel_k[j] == k && sel_i[j] < id);
    vals[static_cast<size_t>(row) * KOUT + r] = kfloat(k);
    ids[static_cast<size_t>(row) * KOUT + r] = id;
  }
}

// ---- codebook rows: block per row, thread per value -----------------------
__device__ __forceinline__ float h2f(const uint8_t* p) {
  return __half2float(*reinterpret_cast<const __half*>(p));
}
__global__ void __launch_bounds__(256)
    RowsKernel(int type, const uint8_t* __restrict__ table,
               const int32_t* __restrict__ ids, float* out) {
  const int c = threadIdx.x;
  const size_t id = static_cast<size_t>(ids[blockIdx.x]);
  float v = 0.F;
  if (type == 0) {
    v = reinterpret_cast<const float*>(table)[id * kRank + c];
  } else if (type == 8) {  // Q8_0: 8 blocks of (half d, 32 x int8)
    const uint8_t* b = table + id * (kRank / 32) * 34 + (c / 32) * 34;
    v = h2f(b) * static_cast<float>(static_cast<int8_t>(b[2 + c % 32]));
  } else if (type == 12) {  // Q4_K: d, dmin, scales[12], qs[128]
    const uint8_t* b = table + id * 144;
    const uint8_t* sc = b + 4;
    const int j = c / 64, hi = (c % 64) / 32, l = c % 32, is = 2 * j + hi;
    int s, m;
    if (is < 4) {
      s = sc[is] & 63;
      m = sc[is + 4] & 63;
    } else {
      s = (sc[is + 4] & 0xF) | ((sc[is - 4] >> 6) << 4);
      m = (sc[is + 4] >> 4) | ((sc[is] >> 6) << 4);
    }
    const uint8_t q = b[16 + 32 * j + l];
    v = h2f(b) * s * (hi ? q >> 4 : q & 0xF) - h2f(b + 2) * m;
  } else if (type == 14) {  // Q6_K: ql[128], qh[64], scales[16], d
    const uint8_t* b = table + id * 210;
    const int half = c / 128, r = c % 128, quarter = r / 32, l = r % 32;
    const uint8_t* ql = b + 64 * half;
    const uint8_t* qh = b + 128 + 32 * half;
    const int8_t* sc = reinterpret_cast<const int8_t*>(b + 192) + 8 * half;
    const uint8_t lo = quarter & 1 ? ql[l + 32] : ql[l];
    const int q = ((quarter < 2 ? lo & 0xF : lo >> 4) |
                   (((qh[l] >> (2 * quarter)) & 3) << 4)) -
                  32;
    v = h2f(b + 208) * sc[l / 16 + 2 * quarter] * q;
  }
  out[static_cast<size_t>(blockIdx.x) * kRank + c] = v;
}

// ---- selector lattice: block per (proposal, predecessor), thread per rank
// dim. out[j][p][c] = vals[j][c] + <P[pred_p] * hid[j], S[ids[j][c]]>, pred_p
// the anchor at j = 0 (p = 0 only) and candidate p of proposal j - 1 after.
__global__ void __launch_bounds__(256)
    LatticeKernel(const float* vals, const float* hid, const float* sf,
                  const float* pf, const float* pa, float* out) {
  __shared__ float red[8][kTopK];
  const int j = blockIdx.x, p = blockIdx.y;
  if (j == 0 && p > 0)
    return;
  const int r = threadIdx.x, w = r / 32, l = r % 32;
  const float* pr =
      j == 0 ? pa : pf + (static_cast<size_t>(j - 1) * kTopK + p) * kRank;
  const float a = pr[r] * hid[j * kRank + r];
#pragma unroll
  for (int c = 0; c < kTopK; ++c) {
    const float v =
        wsum(a * sf[(static_cast<size_t>(j) * kTopK + c) * kRank + r]);
    if (l == 0)
      red[w][c] = v;
  }
  __syncthreads();
  if (r < kTopK) {
    float t = vals[j * kTopK + r];
    for (int x = 0; x < 8; ++x)
      t += red[x][r];
    out[(static_cast<size_t>(j) * kTopK + p) * kTopK + r] = t;
  }
}

}  // namespace

extern "C" {

int glm53_dflash_tap(const float* h, float* out, uint32_t dim, uint32_t n,
                     uint32_t ld, hipStream_t stream) {
  if (n == 0)
    return 0;
  TapKernel<<<dim3((dim + 255) / 256, n), 256, 0, stream>>>(h, out, dim, ld);
  return Status();
}

int glm53_dflash_dynconv(const float* x, const float* coef, const float* base,
                         int side, float* out, uint32_t n, uint32_t dim,
                         uint32_t groups, hipStream_t stream) {
  if (groups == 0 || dim % groups != 0)
    return -1;
  const size_t count = static_cast<size_t>(n) * dim;
  DynConvKernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
      x, coef, base, side, out, n, dim, groups);
  return Status();
}

int glm53_dflash_conv_add_norm(const float* y, const float* coef,
                               const float* base, float* x, const float* w,
                               float* h, uint32_t n, uint32_t dim,
                               uint32_t groups, float eps, hipStream_t stream) {
  if (groups == 0 || dim % groups != 0)
    return -1;
  ConvAddNormKernel<<<n, 256, 0, stream>>>(y, coef, base, x, w, h, dim, groups,
                                           eps);
  return Status();
}

int glm53_dflash_qk(float* q, float* k, const float* qnorm, const float* knorm,
                    int pos, float theta, float eps, hipStream_t stream) {
  QkKernel<<<dim3(kBlock, kHeads + kKvHeads), 64, 0, stream>>>(
      q, k, qnorm, knorm, pos, theta, eps);
  return Status();
}

int glm53_dflash_kv_store(const glm53_dflash_kv_args* a, hipStream_t stream) {
  if (a->layers < 1 || a->layers > GLM53_DFLASH_MAX_LAYERS || a->n < 1)
    return a->n == 0 ? 0 : -1;
  KvStoreKernel<<<dim3(a->n, kKvHeads, a->layers), 64, 0, stream>>>(*a);
  return Status();
}

int glm53_dflash_attn(const glm53_dflash_attn_args* a, hipStream_t stream) {
  const int lo = std::max(a->first, std::max(0, a->pos - a->window));
  const int nkeys = std::max(0, a->pos - lo) + kBlock;
  int splits = (nkeys + 127) / 128;
  splits = splits < 2 ? 2 : splits > kAttnSplits ? kAttnSplits : splits;
  const AttnK ak{*a, splits};
  AttnKvKernel<<<dim3(kKvHeads, splits), 256, 0, stream>>>(ak);
  AttnCombineKernel<<<dim3(kHeads, kBlock), 128, 0, stream>>>(ak);
  return Status();
}

int glm53_dflash_topk(const float* logits, int ld, int n, int rows, float* ws,
                      float* vals, int32_t* ids, hipStream_t stream) {
  if (rows < 1)
    return 0;
  const int ng = (n + 31) / 32;
  uint32_t* gk = reinterpret_cast<uint32_t*>(ws);
  TkGroupMaxKernel<<<dim3((ng + 255) / 256, rows), 256, 0, stream>>>(logits, ld,
                                                                     n, ng, gk);
  TkSelectKernel<<<rows, kTkThreads, 0, stream>>>(logits, ld, n, ng, gk, vals,
                                                  ids);
  return Status();
}

int glm53_dflash_rows(int type, const void* table, const int32_t* ids,
                      uint32_t count, float* out, hipStream_t stream) {
  if (type != 0 && type != 8 && type != 12 && type != 14)
    return -1;
  if (count == 0)
    return 0;
  RowsKernel<<<count, kRank, 0, stream>>>(
      type, static_cast<const uint8_t*>(table), ids, out);
  return Status();
}

int glm53_dflash_lattice(const float* vals, const float* hid, const float* sf,
                         const float* pf, const float* pa, int n, float* out,
                         hipStream_t stream) {
  if (n < 1)
    return 0;
  LatticeKernel<<<dim3(n, kTopK), 256, 0, stream>>>(vals, hid, sf, pf, pa, out);
  return Status();
}

}  // extern "C"
