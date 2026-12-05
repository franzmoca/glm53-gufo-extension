#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

// 64-token chunked KDA recurrence for gfx1151 (WMMA f16, wave32).
//
// Stage 2 (KdaFusedHWmmaKernel) is ported and adapted from kyojin / exllamav3
// `exllamav3/vendor/fla/hip/kda_fused_h.hip` (MIT license); Stage 1
// (KdaIntraWmmaKernel) follows the 4x16 block-inversion structure of kyojin's
// `kda_intra_fused.py` (MIT license). Adapted to FP16 WMMA with FP32 I/O and
// state layout state[h][j][i] = S[i][j] for GLM-5.3 Flash.

#include "glm53_kda_wmma.h"

#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>

namespace {

typedef __attribute__((__vector_size__(16 * sizeof(__fp16)))) __fp16 h16;
typedef __attribute__((__vector_size__(8 * sizeof(float)))) float f8;
typedef uint32_t v8u __attribute__((ext_vector_type(8)));

constexpr int kBT = 64;
constexpr int kBC = 16;
constexpr int kKD = 128;
constexpr int kVD = 128;
constexpr int kLDR = 136;  // row-major [token][dim] FP16 pitch
constexpr int kLDT = 72;   // transposed [dim][token] / A-matrix FP16 pitch
constexpr float kLog2E = 1.4426950408889634F;

__device__ __forceinline__ _Float16 SatF16(float x) {
  return static_cast<_Float16>(fminf(fmaxf(x, -65504.0F), 65504.0F));
}

__device__ __forceinline__ uint16_t F2H(float f) {
  return __builtin_bit_cast(uint16_t, SatF16(f));
}

__device__ __forceinline__ float H2F(uint16_t h) {
  return static_cast<float>(__builtin_bit_cast(_Float16, h));
}

__device__ __forceinline__ uint32_t Pack2H(float a, float b) {
  return static_cast<uint32_t>(F2H(a)) | (static_cast<uint32_t>(F2H(b)) << 16);
}

__device__ __forceinline__ float Ex2(float x) {
  return __builtin_amdgcn_exp2f(x);
}

__device__ __forceinline__ int Pin(int x) {
  asm volatile("" : "+v"(x));
  return x;
}

__device__ __forceinline__ void PinV(f8& x) {
  asm volatile("" : "+v"(x));
}

__device__ __forceinline__ f8 WmmaF16(v8u a, v8u b, f8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
      __builtin_bit_cast(h16, a), __builtin_bit_cast(h16, b), c);
}

__device__ __forceinline__ v8u Ld16(const uint16_t* base, int row, int ld,
                                    int col) {
  const uint4* p = reinterpret_cast<const uint4*>(base + row * ld + col);
  const uint4 x = p[0];
  const uint4 y = p[1];
  return v8u{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
}

__device__ __forceinline__ v8u Ld16G(const uint16_t* p, bool ok) {
  const uint4* q = reinterpret_cast<const uint4*>(p);
  const uint4 x = q[0];
  const uint4 y = q[1];
  v8u r = v8u{x.x, x.y, x.z, x.w, y.x, y.y, y.z, y.w};
  if (!ok)
    r = v8u{0, 0, 0, 0, 0, 0, 0, 0};
  return r;
}

// Convert FP32 WMMA C tile -> FP16 WMMA B fragment on gfx1151 (wave32).
__device__ __forceinline__ v8u CToB(const f8& c, int half) {
  uint32_t own[4], oth[4];
#pragma unroll
  for (int m = 0; m < 4; ++m) {
    own[m] = Pack2H(c[2 * m], c[2 * m + 1]);
    oth[m] = __builtin_amdgcn_permlanex16(own[m], own[m], 0x76543210U,
                                          0xfedcba98U, true, true);
  }
  v8u b;
#pragma unroll
  for (int d = 0; d < 8; ++d) {
    const uint32_t o = (own[d >> 1] >> (16 * (d & 1))) & 0xffffU;
    const uint32_t t = (oth[d >> 1] >> (16 * (d & 1))) & 0xffffU;
    b[d] = half ? (t | (o << 16)) : (o | (t << 16));
  }
  return b;
}

// Zero the strict upper triangle of a diagonal A fragment.
__device__ __forceinline__ void TrilMask(v8u& a, int ll) {
#pragma unroll
  for (int m = 0; m < 8; ++m) {
    if (2 * m > ll)
      a[m] &= 0xffff0000U;
    if (2 * m + 1 > ll)
      a[m] &= 0x0000ffffU;
  }
}

// 16x16 matmul C = A @ B in LDS (256 threads = 1 thread per output element).
__device__ __forceinline__ void Matmul16(const float A[kBC][kBC],
                                         const float B[kBC][kBC],
                                         float C[kBC][kBC], int r, int c,
                                         float sign) {
  float acc = 0.0F;
#pragma unroll
  for (int k = 0; k < kBC; ++k)
    acc += A[r][k] * B[k][c];
  C[r][c] = sign * acc;
}

__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

// Stage 1: per-(chunk, head) chunk-local log2 cumsum of g, 64x64 Aqk (scaled)
// and Akk = (I + strict_tril(beta * K_g K_g^T))^-1.
__global__ void __launch_bounds__(256)
    KdaIntraWmmaKernel(const float* __restrict__ q, const float* __restrict__ k,
                       const float* __restrict__ g,
                       const float* __restrict__ beta,
                       float* __restrict__ gk_log2, uint16_t* __restrict__ Akk,
                       uint16_t* __restrict__ Aqk, float scale, uint32_t heads,
                       uint32_t n) {
  // Keep total LDS under 32 KiB (30,208 B) for 2 WGs/CU on gfx1151:
  // gk_log2 is written once in Phase 1 and read back L1-cached in Phases 2-3.
  __shared__ float sGref[kKD];            //    512 B (reference row)
  __shared__ float sBeta[kBT];            //    256 B
  __shared__ float sAi[4][kBC][kBC];      //  4,096 B (diagonal inverses)
  __shared__ float sOff[6][kBC][kBC];     //  6,144 B (off-diag Akk, then Ai)
  __shared__ float sRed[2][3][kBC][kBC];  //  6,144 B (8-wave WMMA reduce)
  // Scratch union (13,056 B): FP32 diag half-tiles, FP16 inter tiles, or inv.
  __shared__ union {
    struct {
      float qa[kBC][65];
      float ka[kBC][65];
      float kb[kBC][65];
    } diag;
    struct {
      __attribute__((aligned(16))) uint16_t qa[kBC][kLDR];
      __attribute__((aligned(16))) uint16_t ka[kBC][kLDR];
      __attribute__((aligned(16))) uint16_t kb[kBC][kLDR];
    } inter;
    struct {
      float tmp1[kBC][kBC];
      float tmp2[kBC][kBC];
      float ai10[kBC][kBC];
      float ai21[kBC][kBC];
      float ai20[kBC][kBC];
      float ai32[kBC][kBC];
      float ai31[kBC][kBC];
      float ai30[kBC][kBC];
    } inv;
  } scratch;

  const uint32_t t0 = blockIdx.x * kBT;
  const uint32_t h = blockIdx.y;
  const int tid = static_cast<int>(threadIdx.x);
  const int wv = tid >> 5;
  const int lane = tid & 31;
  const int ll = lane & 15;
  const int half = lane >> 4;
  const int r16 = tid >> 4;
  const int c16 = tid & 15;
  const uint32_t cnt = min(static_cast<uint32_t>(kBT), n - t0);

  // 1. Load beta and compute chunk-local log2 cumsum of g.
  if (tid < kBT) {
    sBeta[tid] = tid < static_cast<int>(cnt)
                     ? beta[(static_cast<size_t>(t0) + tid) * heads + h]
                     : 0.0F;
  }
  if (tid < kKD) {
    const int d = tid;
    float acc = 0.0F;
    for (uint32_t s = 0; s < cnt; ++s) {
      const size_t idx = ((static_cast<size_t>(t0) + s) * heads + h) * kKD + d;
      acc += g[idx] * kLog2E;
      gk_log2[idx] = acc;
    }
  }
  __syncthreads();  // Wait for global gk_log2 writes to be visible.

  // 2. Four 16x16 diagonal blocks: factored FP32 dot (exp2(g_i - g_j) =
  // exp2(g_i - g_mid) * exp2(g_mid - g_j), |g - g_mid| <= 58 < FP32 range)
  // followed by parallel 4-block forward substitution.
  for (int b = 0; b < 4; ++b) {
    const uint32_t tb = t0 + b * kBC;
    const int gi = b * kBC + r16;
    const uint32_t g_mid_t = min(tb + static_cast<uint32_t>(kBC / 2), n - 1U);
    if (tid < kKD) {
      sGref[tid] =
          gk_log2[(static_cast<size_t>(g_mid_t) * heads + h) * kKD + tid];
    }
    LdsBarrier();
    float aq = 0.0F;
    float ak = 0.0F;
#pragma unroll
    for (int hd = 0; hd < 2; ++hd) {
      const int d0 = hd * 64;
      for (int e = tid; e < kBC * 64; e += 256) {
        const int s = e >> 6;
        const int d_loc = e & 63;
        const int d = d0 + d_loc;
        const bool ok = tb + s < n;
        if (ok) {
          const size_t idx =
              ((static_cast<size_t>(tb) + s) * heads + h) * kKD + d;
          const float dg = gk_log2[idx] - sGref[d];
          const float ep = Ex2(dg);
          const float em = Ex2(-dg);
          const float qv = q[idx];
          const float kv = k[idx];
          scratch.diag.qa[s][d_loc] = qv * ep;
          scratch.diag.ka[s][d_loc] = kv * ep;
          scratch.diag.kb[s][d_loc] = kv * em;
        } else {
          scratch.diag.qa[s][d_loc] = 0.0F;
          scratch.diag.ka[s][d_loc] = 0.0F;
          scratch.diag.kb[s][d_loc] = 0.0F;
        }
      }
      LdsBarrier();

      if (c16 <= r16 && tb + r16 < n) {
#pragma unroll 8
        for (int d = 0; d < 64; ++d) {
          const float kbv = scratch.diag.kb[c16][d];
          aq += scratch.diag.qa[r16][d] * kbv;
          ak += scratch.diag.ka[r16][d] * kbv;
        }
      }
      LdsBarrier();
    }
    if (tb + r16 < n) {
      const size_t out_row =
          ((static_cast<size_t>(tb) + r16) * heads + h) * kBT + b * kBC + c16;
      Aqk[out_row] = F2H(c16 <= r16 ? aq * scale : 0.0F);
    }
    // Store strictly lower Akk_bb into sAi[b] temporarily for forward subst.
    sAi[b][r16][c16] = (c16 < r16 && tb + r16 < n) ? ak * sBeta[gi] : 0.0F;
  }
  LdsBarrier();

  // Parallel forward substitution: 64 threads (4 blocks x 16 cols) invert
  // all four (I + Akk_bb) diagonal blocks simultaneously.
  if (tid < 4 * kBC) {
    const int b = tid / kBC;
    const int col = tid % kBC;
    float vcol[kBC];
    for (int row = 0; row < kBC; ++row) {
      float acc = 0.0F;
      for (int p = col; p < row; ++p)
        acc += sAi[b][row][p] * vcol[p];
      vcol[row] = (row == col ? 1.0F : 0.0F) - (row > col ? acc : 0.0F);
    }
    for (int row = 0; row < kBC; ++row)
      sAi[b][row][col] = vcol[row];
  }
  LdsBarrier();

  // 3. Six off-diagonal 16x16 blocks via 8-wave FP16 WMMA (4 K-split waves
  // each for Aqk and Akk).
  // Pair index mapping: (1,0)->0, (2,0)->1, (2,1)->2, (3,0)->3, (3,1)->4,
  // (3,2)->5.
  int pair_idx = 0;
  for (int a = 1; a < 4; ++a) {
    const uint32_t ta = t0 + a * kBC;
    const bool a_live = ta < n;
    if (a_live) {
      if (tid < kKD) {
        sGref[tid] = gk_log2[(static_cast<size_t>(ta) * heads + h) * kKD + tid];
      }
      LdsBarrier();
      for (int e = tid; e < kBC * kKD; e += 256) {
        const int s = e / kKD;
        const int d = e % kKD;
        const bool ok = ta + s < n;
        const size_t idx =
            ((static_cast<size_t>(ta) + s) * heads + h) * kKD + d;
        const float ed = ok ? Ex2(gk_log2[idx] - sGref[d]) : 0.0F;
        scratch.inter.qa[s][d] = ok ? F2H(q[idx] * ed) : 0;
        scratch.inter.ka[s][d] = ok ? F2H(k[idx] * ed) : 0;
      }
    }
    LdsBarrier();

    for (int b = 0; b < a; ++b, ++pair_idx) {
      if (!a_live) {
        sOff[pair_idx][r16][c16] = 0.0F;
        LdsBarrier();
        continue;
      }
      const uint32_t tb = t0 + b * kBC;
      for (int e = tid; e < kBC * kKD; e += 256) {
        const int s = e / kKD;
        const int d = e % kKD;
        const bool ok = tb + s < n;
        const size_t idx =
            ((static_cast<size_t>(tb) + s) * heads + h) * kKD + d;
        const float ed = ok ? Ex2(sGref[d] - gk_log2[idx]) : 0.0F;
        scratch.inter.kb[s][d] = ok ? F2H(k[idx] * ed) : 0;
      }
      LdsBarrier();

      // Waves 0..3 split K=128 into 4 slices of 32 for Aqk; waves 4..7 for Akk.
      const int is_k = wv >> 2;
      const int kw = wv & 3;
      const uint16_t* lhs =
          is_k == 0 ? &scratch.inter.qa[0][0] : &scratch.inter.ka[0][0];
      f8 acc = f8{0, 0, 0, 0, 0, 0, 0, 0};
#pragma unroll
      for (int kt = 0; kt < 2; ++kt) {
        const int col = 16 * (2 * kw + kt);
        const v8u af = Ld16(lhs, ll, kLDR, col);
        const v8u bf = Ld16(&scratch.inter.kb[0][0], ll, kLDR, col);
        acc = WmmaF16(af, bf, acc);
      }
      if (kw > 0) {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int row = 2 * r + half;
          sRed[is_k][kw - 1][row][ll] = acc[r];
        }
      }
      LdsBarrier();
      if (kw == 0) {
        if (is_k == 0) {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + half;
            const float sum = acc[r] + sRed[0][0][row][ll] +
                              sRed[0][1][row][ll] + sRed[0][2][row][ll];
            if (ta + row < n) {
              Aqk[((static_cast<size_t>(ta) + row) * heads + h) * kBT +
                  b * kBC + ll] = F2H(sum * scale);
            }
          }
        } else {
#pragma unroll
          for (int r = 0; r < 8; ++r) {
            const int row = 2 * r + half;
            const float sum = acc[r] + sRed[1][0][row][ll] +
                              sRed[1][1][row][ll] + sRed[1][2][row][ll];
            const float bv = ta + row < n ? sBeta[a * kBC + row] : 0.0F;
            sOff[pair_idx][row][ll] = sum * bv;
          }
        }
      }
      LdsBarrier();
    }
  }

  // 4. Block inversion of the 64x64 lower-triangular matrix (exact FP32).
  // Ai10 = -Ai11 * Akk10 * Ai00
  Matmul16(sAi[1], sOff[0], scratch.inv.tmp1, r16, c16, 1.0F);
  __syncthreads();
  Matmul16(scratch.inv.tmp1, sAi[0], scratch.inv.ai10, r16, c16, -1.0F);
  // Ai21 = -Ai22 * Akk21 * Ai11
  Matmul16(sAi[2], sOff[2], scratch.inv.tmp2, r16, c16, 1.0F);
  __syncthreads();
  Matmul16(scratch.inv.tmp2, sAi[1], scratch.inv.ai21, r16, c16, -1.0F);
  __syncthreads();

  // Ai20 = -Ai22 * (Akk20 * Ai00 + Akk21 * Ai10)
  Matmul16(sOff[1], sAi[0], scratch.inv.tmp1, r16, c16, 1.0F);
  Matmul16(sOff[2], scratch.inv.ai10, scratch.inv.tmp2, r16, c16, 1.0F);
  __syncthreads();
  scratch.inv.tmp1[r16][c16] += scratch.inv.tmp2[r16][c16];
  __syncthreads();
  Matmul16(sAi[2], scratch.inv.tmp1, scratch.inv.ai20, r16, c16, -1.0F);

  // Ai32 = -Ai33 * Akk32 * Ai22
  Matmul16(sAi[3], sOff[5], scratch.inv.tmp2, r16, c16, 1.0F);
  __syncthreads();
  Matmul16(scratch.inv.tmp2, sAi[2], scratch.inv.ai32, r16, c16, -1.0F);
  __syncthreads();

  // Ai31 = -Ai33 * (Akk31 * Ai11 + Akk32 * Ai21)
  Matmul16(sOff[4], sAi[1], scratch.inv.tmp1, r16, c16, 1.0F);
  Matmul16(sOff[5], scratch.inv.ai21, scratch.inv.tmp2, r16, c16, 1.0F);
  __syncthreads();
  scratch.inv.tmp1[r16][c16] += scratch.inv.tmp2[r16][c16];
  __syncthreads();
  Matmul16(sAi[3], scratch.inv.tmp1, scratch.inv.ai31, r16, c16, -1.0F);
  __syncthreads();

  // Ai30 = -Ai33 * (Akk30 * Ai00 + Akk31 * Ai10 + Akk32 * Ai20)
  {
    float s = 0.0F;
#pragma unroll
    for (int p = 0; p < kBC; ++p) {
      s += sOff[3][r16][p] * sAi[0][p][c16] +
           sOff[4][r16][p] * scratch.inv.ai10[p][c16] +
           sOff[5][r16][p] * scratch.inv.ai20[p][c16];
    }
    scratch.inv.tmp1[r16][c16] = s;
  }
  __syncthreads();
  Matmul16(sAi[3], scratch.inv.tmp1, scratch.inv.ai30, r16, c16, -1.0F);
  __syncthreads();

  // 5. Store full 64x64 Akk (lower triangular, zeros in upper blocks).
  auto store_block = [&](int rb, int cb, const float M[kBC][kBC]) {
    const uint32_t row = t0 + rb * kBC + r16;
    if (row < n) {
      Akk[(static_cast<size_t>(row) * heads + h) * kBT + cb * kBC + c16] =
          M != nullptr ? F2H(M[r16][c16]) : 0;
    }
  };
  store_block(0, 0, sAi[0]);
  store_block(0, 1, nullptr);
  store_block(0, 2, nullptr);
  store_block(0, 3, nullptr);
  store_block(1, 0, scratch.inv.ai10);
  store_block(1, 1, sAi[1]);
  store_block(1, 2, nullptr);
  store_block(1, 3, nullptr);
  store_block(2, 0, scratch.inv.ai20);
  store_block(2, 1, scratch.inv.ai21);
  store_block(2, 2, sAi[2]);
  store_block(2, 3, nullptr);
  store_block(3, 0, scratch.inv.ai30);
  store_block(3, 1, scratch.inv.ai31);
  store_block(3, 2, scratch.inv.ai32);
  store_block(3, 3, sAi[3]);
}

// Stage 2: per-head fused chunk state recurrence + output (ported from
// kyojin's kda_fused_h.hip, MIT license, adapted to FP16 WMMA & FP32 I/O).
__global__ void __launch_bounds__(256) KdaFusedHWmmaKernel(
    float* __restrict__ state, const float* __restrict__ q,
    const float* __restrict__ k, const float* __restrict__ v,
    const float* __restrict__ gk_log2, const float* __restrict__ beta,
    const uint16_t* __restrict__ Akk, const uint16_t* __restrict__ Aqk,
    float* __restrict__ out, float scale, uint32_t heads, uint32_t n) {
  __shared__ __attribute__((aligned(16))) uint16_t sW[kBT * kLDR];
  __shared__ __attribute__((aligned(16))) uint16_t sX[kKD * kLDT];
  __shared__ __attribute__((aligned(16))) uint16_t sY[kKD * kLDT];
  __shared__ __attribute__((aligned(16))) uint16_t sA[kBT * kLDT];
  __shared__ float sEgn[kKD];

  const int tid = static_cast<int>(threadIdx.x);
  const int wv = tid >> 5;
  const int lane = tid & 31;
  const int ll = lane & 15;
  const int half = lane >> 4;
  const uint32_t i_hv = blockIdx.x;
  const int NT = static_cast<int>((n + kBT - 1) / kBT);

  const int cp = tid & 63;
  const int tg = tid >> 6;
  const int tgu = __builtin_amdgcn_readfirstlane(tg);
  const int col = 16 * wv + ll;  // value column owned by this lane
  const int ar = tid >> 2;
  const int ac = 16 * (tid & 3);

  // Load state: state[h][j][i] = S[i][j], where j = col, i = 16*kt + 2*r +
  // half.
  f8 h[8];
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      h[kt][r] = state[(static_cast<size_t>(i_hv) * kVD + col) * kKD +
                       (16 * kt + 2 * r + half)];
    }
  }

  for (int i_t = 0; i_t < NT; ++i_t) {
    const int t0 = i_t * kBT;
    const int last = min(t0 + kBT, static_cast<int>(n)) - 1;
    const float2 gn = *reinterpret_cast<const float2*>(
        gk_log2 + (static_cast<size_t>(last) * heads + i_hv) * kKD + 2 * cp);

    const v8u akk =
        Ld16G(Akk +
                  (static_cast<size_t>(min(t0 + ar, static_cast<int>(n) - 1)) *
                       heads +
                   i_hv) *
                      kBT +
                  ac,
              t0 + ar < static_cast<int>(n));

    uint32_t kgp[2][8], qgp[16];
    __syncthreads();  // previous chunk done with sX, sY, sEgn, sW

    // Phase 1: 4 groups of 4 tokens, writing kb^T / vb^T straight to LDS.
#pragma unroll
    for (int gi = 0; gi < 4; ++gi) {
      float2 rk[4], rq[4], rv[4], rg[4];
      float rb[4];
#pragma unroll
      for (int j = 0; j < 4; ++j) {
        const int tc = min(t0 + 16 * tgu + 4 * gi + j, static_cast<int>(n) - 1);
        const size_t base =
            (static_cast<size_t>(tc) * heads + i_hv) * kKD + 2 * cp;
        rk[j] = *reinterpret_cast<const float2*>(k + base);
        rq[j] = *reinterpret_cast<const float2*>(q + base);
        rv[j] = *reinterpret_cast<const float2*>(v + base);
        rg[j] = *reinterpret_cast<const float2*>(gk_log2 + base);
        rb[j] = beta[static_cast<size_t>(tc) * heads + i_hv];
      }
#pragma unroll
      for (int s2 = 2 * gi; s2 < 2 * (gi + 1); ++s2) {
        uint16_t kb[2][2], vb[2][2], kg[2][2];
#pragma unroll
        for (int e = 0; e < 2; ++e) {
          const int s = 2 * s2 + e;
          const int j = s - 4 * gi;
          const bool ok = t0 + 16 * tgu + s < static_cast<int>(n);
          const float fb = ok ? rb[j] : 0.0F;
          const float2 gv = ok ? rg[j] : make_float2(0.0F, 0.0F);
          const float2 kv = ok ? rk[j] : make_float2(0.0F, 0.0F);
          const float2 qv = ok ? rq[j] : make_float2(0.0F, 0.0F);
          const float2 vv = ok ? rv[j] : make_float2(0.0F, 0.0F);
          const float eg0 = Ex2(gv.x);
          const float eg1 = Ex2(gv.y);
          kb[0][e] = F2H(kv.x * fb * eg0);
          kb[1][e] = F2H(kv.y * fb * eg1);
          vb[0][e] = F2H(vv.x * fb);
          vb[1][e] = F2H(vv.y * fb);
          kg[0][e] = F2H(kv.x * (ok ? Ex2(gn.x - gv.x) : 0.0F));
          kg[1][e] = F2H(kv.y * (ok ? Ex2(gn.y - gv.y) : 0.0F));
          qgp[s] = Pack2H(qv.x * eg0, qv.y * eg1);
        }
#pragma unroll
        for (int c = 0; c < 2; ++c) {
          *reinterpret_cast<uint32_t*>(sX + (2 * cp + c) * kLDT + 16 * tg +
                                       2 * s2) =
              static_cast<uint32_t>(kb[c][0]) |
              (static_cast<uint32_t>(kb[c][1]) << 16);
          *reinterpret_cast<uint32_t*>(sY + (2 * cp + c) * kLDT + 16 * tg +
                                       2 * s2) =
              static_cast<uint32_t>(vb[c][0]) |
              (static_cast<uint32_t>(vb[c][1]) << 16);
          kgp[c][s2] = static_cast<uint32_t>(kg[c][0]) |
                       (static_cast<uint32_t>(kg[c][1]) << 16);
        }
      }
    }

    if (tg == 0) {
      sEgn[2 * cp] = Ex2(gn.x);
      sEgn[2 * cp + 1] = Ex2(gn.y);
    }
    {
      uint4* d = reinterpret_cast<uint4*>(sA + ar * kLDT + ac);
      d[0] = make_uint4(akk[0], akk[1], akk[2], akk[3]);
      d[1] = make_uint4(akk[4], akk[5], akk[6], akk[7]);
    }
    __syncthreads();

    const v8u aqk =
        Ld16G(Aqk +
                  (static_cast<size_t>(min(t0 + ar, static_cast<int>(n) - 1)) *
                       heads +
                   i_hv) *
                      kBT +
                  ac,
              t0 + ar < static_cast<int>(n));

    // Phase 2: w = Akk @ kb^T and u = Akk @ vb^T.
    uint32_t up[4][4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int l_ = Pin(ll);
      const int c_ = Pin(col);
      v8u A[4];
#pragma unroll
      for (int j = 0; j <= a; ++j)
        A[j] = Ld16(sA, 16 * a + l_, kLDT, 16 * j);
      f8 w = f8{0, 0, 0, 0, 0, 0, 0, 0};
      f8 u = w;
#pragma unroll
      for (int j = 0; j <= a; ++j) {
        w = WmmaF16(A[j], Ld16(sX, c_, kLDT, 16 * j), w);
        u = WmmaF16(A[j], Ld16(sY, c_, kLDT, 16 * j), u);
      }
#pragma unroll
      for (int r = 0; r < 8; ++r)
        sW[(16 * a + 2 * r + half) * kLDR + col] = F2H(w[r]);
#pragma unroll
      for (int m = 0; m < 4; ++m)
        up[a][m] = Pack2H(u[2 * m], u[2 * m + 1]);
      __builtin_amdgcn_sched_barrier(0);
    }
    __syncthreads();

    // Stage qg, kg^T, Aqk into LDS.
#pragma unroll
    for (int s = 0; s < 16; ++s) {
      *reinterpret_cast<uint32_t*>(sX + (16 * tg + s) * kLDR + 2 * cp) = qgp[s];
    }
#pragma unroll
    for (int c = 0; c < 2; ++c) {
#pragma unroll
      for (int s2 = 0; s2 < 8; ++s2) {
        *reinterpret_cast<uint32_t*>(sY + (2 * cp + c) * kLDT + 16 * tg +
                                     2 * s2) = kgp[c][s2];
      }
    }
    {
      uint4* d = reinterpret_cast<uint4*>(sA + ar * kLDT + ac);
      d[0] = make_uint4(aqk[0], aqk[1], aqk[2], aqk[3]);
      d[1] = make_uint4(aqk[4], aqk[5], aqk[6], aqk[7]);
    }
    __syncthreads();

    // Phase 3: o = qg @ h and vn = w @ h.
    f8 oa[4], vn[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
      oa[a] = f8{0, 0, 0, 0, 0, 0, 0, 0};
      vn[a] = oa[a];
    }
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const v8u hb = CToB(h[kt], half);
      const int l_ = Pin(ll);
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        oa[a] = WmmaF16(Ld16(sX, 16 * a + l_, kLDR, 16 * kt), hb, oa[a]);
        vn[a] = WmmaF16(Ld16(sW, 16 * a + l_, kLDR, 16 * kt), hb, vn[a]);
      }
#pragma unroll
      for (int a = 0; a < 4; ++a) {
        PinV(oa[a]);
        PinV(vn[a]);
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    // Phase 4: v_new = u - vn; o = scale * o + tril(Aqk) @ v_new.
    v8u vs[4];
#pragma unroll
    for (int a = 0; a < 4; ++a) {
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const uint16_t uh =
            static_cast<uint16_t>((up[a][r >> 1] >> (16 * (r & 1))) & 0xffffU);
        vn[a][r] = H2F(uh) - vn[a][r];
        oa[a][r] *= scale;
      }
      vs[a] = CToB(vn[a], half);
    }

#pragma unroll
    for (int a = 0; a < 4; ++a) {
      const int l_ = Pin(ll);
#pragma unroll
      for (int j = 0; j <= a; ++j) {
        v8u A = Ld16(sA, 16 * a + l_, kLDT, 16 * j);
        if (j == a)
          TrilMask(A, ll);
        oa[a] = WmmaF16(A, vs[j], oa[a]);
      }
      PinV(oa[a]);
      if (t0 + kBT <= static_cast<int>(n)) {
        float* ob =
            out +
            (static_cast<size_t>(t0 + 16 * a + half) * heads + i_hv) * kVD +
            col;
        const size_t rs = static_cast<size_t>(2) * heads * kVD;
#pragma unroll
        for (int r = 0; r < 8; ++r)
          ob[r * rs] = oa[a][r];
      } else {
#pragma unroll
        for (int r = 0; r < 8; ++r) {
          const int t = t0 + 16 * a + 2 * r + half;
          if (t < static_cast<int>(n)) {
            out[(static_cast<size_t>(t) * heads + i_hv) * kVD + col] = oa[a][r];
          }
        }
      }
      __builtin_amdgcn_sched_barrier(0);
    }

    // Phase 5: h = h * exp2(g_last) + kg^T @ v_new.
#pragma unroll
    for (int kt = 0; kt < 8; ++kt) {
      const int l_ = Pin(ll);
#pragma unroll
      for (int r = 0; r < 8; ++r)
        h[kt][r] *= sEgn[16 * kt + 2 * r + half];
#pragma unroll
      for (int j = 0; j < 4; ++j)
        h[kt] = WmmaF16(Ld16(sY, 16 * kt + l_, kLDT, 16 * j), vs[j], h[kt]);
      PinV(h[kt]);
      __builtin_amdgcn_sched_barrier(0);
    }
  }

  // Store final state: state[h][j][i] = S[i][j].
#pragma unroll
  for (int kt = 0; kt < 8; ++kt) {
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      state[(static_cast<size_t>(i_hv) * kVD + col) * kKD +
            (16 * kt + 2 * r + half)] = h[kt][r];
    }
  }
}

}  // namespace

extern "C" {

size_t glm53_kda_wmma_scratch_bytes(uint32_t heads, uint32_t n) {
  const size_t gk_bytes = static_cast<size_t>(n) * heads * kKD * sizeof(float);
  const size_t a_bytes =
      static_cast<size_t>(n) * heads * kBT * sizeof(uint16_t);
  return gk_bytes + 2 * a_bytes;
}

int glm53_kda_wmma(float* state, const float* q, const float* k, const float* v,
                   const float* g, const float* beta, float* out, void* scratch,
                   uint32_t heads, uint32_t n, hipStream_t stream) {
  if (n == 0)
    return 0;
  if (scratch == nullptr)
    return 1;
  auto* base = static_cast<uint8_t*>(scratch);
  const size_t gk_bytes = static_cast<size_t>(n) * heads * kKD * sizeof(float);
  const size_t a_bytes =
      static_cast<size_t>(n) * heads * kBT * sizeof(uint16_t);
  auto* gk_log2 = reinterpret_cast<float*>(base);
  auto* Akk = reinterpret_cast<uint16_t*>(base + gk_bytes);
  auto* Aqk = reinterpret_cast<uint16_t*>(base + gk_bytes + a_bytes);

  const float scale = 1.0F / std::sqrt(static_cast<float>(kKD));
  const uint32_t n_chunks = (n + kBT - 1) / kBT;

  KdaIntraWmmaKernel<<<dim3(n_chunks, heads), 256, 0, stream>>>(
      q, k, g, beta, gk_log2, Akk, Aqk, scale, heads, n);
  if (hipGetLastError() != hipSuccess)
    return 1;

  KdaFusedHWmmaKernel<<<heads, 256, 0, stream>>>(
      state, q, k, v, gk_log2, beta, Akk, Aqk, out, scale, heads, n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

}  // extern "C"

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
