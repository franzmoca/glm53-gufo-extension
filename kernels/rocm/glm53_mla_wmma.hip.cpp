#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute push(__attribute__((target("no-real-true16"))), \
                             apply_to = function)
#endif

// Absorbed-MLA prefill attention for gfx1151 (WMMA f16, wave32).
//
// Ported and adapted from kyojin / exllamav3 `hipsp/sp_mla.cu` (MIT license),
// simplified for GLM-5.3 Flash's 512-dim no-RoPE latent and FP32 Q/O tensors.
//
// One workgroup (16 waves = 512 threads) computes one query across all 64
// heads. Wave w splits as:
//   mt = w & 3  (4 head tiles of 16 heads)
//   qq = w >> 2 (4 latent quarters of 128 dims = 8 WMMA K-steps of 16)
// Q is converted to FP16 on entry and held resident as 8 WMMA B fragments
// (64 VGPRs). Each 16-key tile of the FP16 latent cache is gathered once into
// LDS row-major (Kn, for QK) and transposed with [evens | odds] key-slot
// packing (Vt, for PV). Partial QK scores from the 4 quarters reduce through
// LDS, every wave of a head tile runs the same lazy-rescale online softmax,
// and PV accumulates 128 output dims per quarter in FP32.

#include "glm53_mla_wmma.h"

#include <hip/hip_runtime.h>

#include <cstdint>

namespace {

typedef __attribute__((__vector_size__(16 * sizeof(__fp16)))) __fp16 h16;
typedef __attribute__((__vector_size__(8 * sizeof(float)))) float f8;

constexpr int kHeads = 64;
constexpr int kLatent = 512;
constexpr int kKPitch = 1040;  // 512 * 2 + 16 pad (65 * 16 B, conflict-free)
constexpr int kVPitch = 48;    // 16 * 2 + 16 pad
constexpr float kLog2E = 1.4426950408889634F;
constexpr float kLazy = 8.0F;

__device__ __forceinline__ uint32_t Perm16(uint32_t x) {
  return __builtin_amdgcn_permlanex16(x, x, 0x76543210U, 0xfedcba98U, true,
                                      true);
}

__device__ __forceinline__ void LdsBarrier() {
  asm volatile("s_waitcnt lgkmcnt(0)\n\ts_barrier" ::: "memory");
}

__device__ __forceinline__ float PermF(float x) {
  return __builtin_bit_cast(float, Perm16(__builtin_bit_cast(uint32_t, x)));
}

__device__ __forceinline__ _Float16 SatF16(float x) {
  return static_cast<_Float16>(fminf(fmaxf(x, -65504.0F), 65504.0F));
}

__device__ __forceinline__ uint32_t Pack2(float a, float b) {
  return static_cast<uint32_t>(__builtin_bit_cast(uint16_t, SatF16(a))) |
         (static_cast<uint32_t>(__builtin_bit_cast(uint16_t, SatF16(b))) << 16);
}

__device__ __forceinline__ h16 MakeH16(uint4 a, uint4 b) {
  h16 f;
  reinterpret_cast<uint4*>(&f)[0] = a;
  reinterpret_cast<uint4*>(&f)[1] = b;
  return f;
}

template<bool kSplitK>
__global__ void __launch_bounds__(512)
    __attribute__((amdgpu_waves_per_eu(1, 4)))
    MlaAttnWmmaKernel(const float* __restrict__ q_all,
                      const _Float16* __restrict__ cache,
                      const int32_t* __restrict__ cells_all,
                      const uint32_t* __restrict__ n_cells, uint32_t max_cells,
                      float scale, float* __restrict__ out_all,
                      float* __restrict__ part_m, float* __restrict__ part_l,
                      uint32_t splits) {
  __shared__ __attribute__((aligned(16))) char Kn[16 * kKPitch];
  __shared__ __attribute__((aligned(16))) char Vt[kLatent * kVPitch];
  __shared__ __attribute__((aligned(16))) float Sp[4 * 4 * 16 * 16];

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;
  const int l = tid & 31;
  const int n_lane = l & 15;
  const int hh = l >> 4;
  const int mt = w & 3;
  const int qq = w >> 2;

  // Schedule heaviest causal queries first in prefill to avoid tail-wave
  // stalls.
  const uint32_t t = kSplitK ? blockIdx.x : (gridDim.x - 1U - blockIdx.x);
  const int sp = kSplitK ? static_cast<int>(blockIdx.y) : 0;
  const int32_t* cells = cells_all + static_cast<size_t>(t) * max_cells;
  const int nv = static_cast<int>(n_cells[t]);
  const int total_tiles = (nv + 15) >> 4;
  const int head = mt * 16 + n_lane;
  int tau_begin = 0;
  int tau_end = total_tiles;
  if constexpr (kSplitK) {
    const int s_int = static_cast<int>(splits);
    const int per_split = (total_tiles + s_int - 1) / s_int;
    tau_begin = sp * per_split;
    tau_end = tau_begin + per_split;
    if (tau_end > total_tiles)
      tau_end = total_tiles;
    if (tau_begin >= tau_end) {
      if (qq == 0 && hh == 0) {
        const size_t idx =
            (static_cast<size_t>(t) * splits + static_cast<size_t>(sp)) *
                kHeads +
            head;
        part_m[idx] = -1e30F;
        part_l[idx] = 0.0F;
      }
      return;
    }
  }
  const float* qp =
      q_all + (static_cast<size_t>(t) * kHeads + head) * kLatent + 128 * qq;

  // Resident Q B fragments (both half-waves hold the same 16 K dims).
  h16 qf[8];
#pragma unroll
  for (int s = 0; s < 8; ++s) {
    const float4* p = reinterpret_cast<const float4*>(qp + 16 * s);
    const float4 f0 = p[0];
    const float4 f1 = p[1];
    const float4 f2 = p[2];
    const float4 f3 = p[3];
    qf[s] = MakeH16(make_uint4(Pack2(f0.x, f0.y), Pack2(f0.z, f0.w),
                               Pack2(f1.x, f1.y), Pack2(f1.z, f1.w)),
                    make_uint4(Pack2(f2.x, f2.y), Pack2(f2.z, f2.w),
                               Pack2(f3.x, f3.y), Pack2(f3.z, f3.w)));
  }

  f8 acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};

  float m = -1e30F;
  float ls = 0.0F;
  const float c = scale * kLog2E;

  // Gather geometry: 512 threads load 16 keys x 512 FP16 = 2 keys x 8 dims
  // each.
  const int cT0 = tid >> 3;       // 0..63 (dim chunk 8*cT0 .. 8*cT0+7)
  const int tg = (tid >> 1) & 3;  // 0..3 (key group 4*tg)
  const int te = tid & 1;         // 0..1 (key parity)
  uint4 ga = make_uint4(0, 0, 0, 0);
  uint4 gb = make_uint4(0, 0, 0, 0);

  auto gload = [&](int tau) {
    const int v0 = tau * 16 + 4 * tg + te;
    const int v1 = v0 + 2;
    ga = v0 < nv
             ? *reinterpret_cast<const uint4*>(
                   cache + static_cast<size_t>(cells[v0]) * kLatent + 8 * cT0)
             : make_uint4(0, 0, 0, 0);
    gb = v1 < nv
             ? *reinterpret_cast<const uint4*>(
                   cache + static_cast<size_t>(cells[v1]) * kLatent + 8 * cT0)
             : make_uint4(0, 0, 0, 0);
  };

  auto wK = [&]() {
    const int k0 = 4 * tg + te;
    *reinterpret_cast<uint4*>(Kn + k0 * kKPitch + 16 * cT0) = ga;
    *reinterpret_cast<uint4*>(Kn + (k0 + 2) * kKPitch + 16 * cT0) = gb;
  };

  auto wV = [&]() {
    const uint32_t av[4] = {ga.x, ga.y, ga.z, ga.w};
    const uint32_t bv[4] = {gb.x, gb.y, gb.z, gb.w};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
      const uint32_t a = av[j >> 1];
      const uint32_t b = bv[j >> 1];
      const uint32_t pr = (j & 1) ? ((a >> 16) | (b & 0xffff0000U))
                                  : ((a & 0xffffU) | (b << 16));
      const int d = (8 * cT0 + j) ^ (cT0 & 3);
      *reinterpret_cast<uint32_t*>(Vt + d * kVPitch + 16 * te + 4 * tg) = pr;
    }
  };

  if (tau_begin < tau_end) {
    gload(tau_begin);
    wK();
  }
  __syncthreads();

  const char* kb = Kn + n_lane * kKPitch + 2 * 128 * qq;
  float* spw = Sp + ((mt * 4 + qq) * 16 + hh) * 16 + n_lane;

  for (int tau = tau_begin; tau < tau_end; ++tau) {
    const bool more = tau + 1 < tau_end;
    wV();
    if (more)
      gload(tau + 1);

    // QK: 8 WMMA steps over the 128-dim quarter (16 keys x 16 heads).
    f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0};
    f8 s1 = s0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4* kp = reinterpret_cast<const uint4*>(kb + 32 * k);
      const h16 af = MakeH16(kp[0], kp[1]);
      if ((k & 1) == 0) {
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, qf[k], s0);
      } else {
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, qf[k], s1);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      s0[i] += s1[i];

#pragma unroll
    for (int i = 0; i < 8; ++i)
      spw[2 * i * 16] = s0[i];
    LdsBarrier();

    float sv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float p[4];
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2) {
        p[q2] = (q2 == qq)
                    ? s0[i]
                    : Sp[(((mt * 4 + q2) * 16 + 2 * i + hh) * 16) + n_lane];
      }
      sv[i] = ((p[0] + p[1]) + (p[2] + p[3])) * c;
    }

    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const bool ok = tau * 16 + 2 * i + hh < nv;
      sv[i] = ok ? sv[i] : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, PermF(mx));
    const bool upd = mx > m + kLazy;
    const float mn = upd ? mx : m;
    const float alpha = upd ? __builtin_amdgcn_exp2f(m - mn) : 1.0F;
    m = mn;

    float ps = 0.0F;
    uint32_t pw[4];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float p0 = __builtin_amdgcn_exp2f(sv[i] - mn);
      const float p1 = __builtin_amdgcn_exp2f(sv[i + 1] - mn);
      ps += p0 + p1;
      pw[i >> 1] = Pack2(p0, p1);
    }
    ls = ls * alpha + ps;
    if (__any(upd)) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          acc[i][j] *= alpha;
      }
    }

    const h16 pb = MakeH16(
        make_uint4(pw[0], pw[1], pw[2], pw[3]),
        make_uint4(Perm16(pw[0]), Perm16(pw[1]), Perm16(pw[2]), Perm16(pw[3])));

    // PV: 8 WMMA steps over the 128 output dims owned by this quarter.
    uint4 fv[3][2];
    const char* vpb[8];
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
      const int d = 16 * (8 * qq + tt) + n_lane;
      vpb[tt] = Vt + (d ^ ((d >> 3) & 3)) * kVPitch;
    }
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      fv[tt][0] = *reinterpret_cast<const uint4*>(vpb[tt] + 16 * hh);
      fv[tt][1] = *reinterpret_cast<const uint4*>(vpb[tt] + 16 * (hh ^ 1));
    }
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
      if (tt + 2 < 8) {
        fv[(tt + 2) % 3][0] =
            *reinterpret_cast<const uint4*>(vpb[tt + 2] + 16 * hh);
        fv[(tt + 2) % 3][1] =
            *reinterpret_cast<const uint4*>(vpb[tt + 2] + 16 * (hh ^ 1));
      }
      __builtin_amdgcn_sched_barrier(0);
      acc[tt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          MakeH16(fv[tt % 3][0], fv[tt % 3][1]), pb, acc[tt]);
      __builtin_amdgcn_sched_barrier(0);
    }
    if (more)
      wK();
    LdsBarrier();
  }

  ls += PermF(ls);
  if constexpr (kSplitK) {
    const size_t slot =
        static_cast<size_t>(t) * splits + static_cast<size_t>(sp);
    float* op = out_all + (slot * kHeads + head) * kLatent + 128 * qq;
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        op[16 * tt + 2 * i + hh] = acc[tt][i];
      }
    }
    if (qq == 0 && hh == 0) {
      part_m[slot * kHeads + head] = m;
      part_l[slot * kHeads + head] = ls;
    }
  } else {
    const float inv = 1.0F / fmaxf(ls, 1e-30F);
    float* op =
        out_all + (static_cast<size_t>(t) * kHeads + head) * kLatent + 128 * qq;
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
        op[16 * tt + 2 * i + hh] = acc[tt][i] * inv;
      }
    }
  }
}

__global__ void MlaAttnSplitReduceKernel(const float* __restrict__ part_o,
                                         const float* __restrict__ part_m,
                                         const float* __restrict__ part_l,
                                         float* __restrict__ out_all,
                                         uint32_t splits) {
  const uint32_t h = blockIdx.x;
  const uint32_t t = blockIdx.y;
  const uint32_t d = threadIdx.x;
  const size_t base = static_cast<size_t>(t) * splits;
  float m_max = -1e30F;
  for (uint32_t s = 0; s < splits; ++s) {
    const float ms = part_m[(base + s) * kHeads + h];
    if (ms > m_max)
      m_max = ms;
  }
  float l_tot = 0.0F;
  float acc = 0.0F;
  for (uint32_t s = 0; s < splits; ++s) {
    const size_t idx = (base + s) * kHeads + h;
    const float ls = part_l[idx];
    if (ls > 0.0F) {
      const float w = __builtin_amdgcn_exp2f(part_m[idx] - m_max);
      l_tot += w * ls;
      acc += w * part_o[idx * kLatent + d];
    }
  }
  out_all[(static_cast<size_t>(t) * kHeads + h) * kLatent + d] =
      acc / fmaxf(l_tot, 1e-30F);
}

// 2-query-per-workgroup (1024 threads = 32 waves) dense causal absorbed-MLA
// prefill kernel. Shares Kn (16.6 KiB) and Vt (24.6 KiB) across two adjacent
// queries, halving KV cache reads and LDS staging while filling all 32
// waves/CU. Query 1 reuses Kn as its score reduction buffer after QK finishes,
// keeping total LDS at the same 57,600 B.
__global__ void __launch_bounds__(1024)
    MlaAttnWmmaKernel2Q(const float* __restrict__ q_all,
                        const _Float16* __restrict__ cache,
                        const uint32_t* __restrict__ n_cells, float scale,
                        float* __restrict__ out_all, uint32_t n) {
  __shared__ __attribute__((aligned(16))) char Kn[16 * kKPitch];
  __shared__ __attribute__((aligned(16))) char Vt[kLatent * kVPitch];
  __shared__ __attribute__((aligned(16))) float Sp[4 * 4 * 16 * 16];

  const int tid = static_cast<int>(threadIdx.x);
  const int w = tid >> 5;  // 0..31
  const int l = tid & 31;
  const int n_lane = l & 15;
  const int hh = l >> 4;
  const int qi = w >> 4;        // 0..1 (query within pair)
  const int qq = (w >> 2) & 3;  // 0..3 (128-dim latent quarter)
  const int mt = w & 3;         // 0..3 (16-head tile)

  // Schedule heaviest causal pairs first to avoid tail-wave stalls.
  const uint32_t pair = gridDim.x - 1U - blockIdx.x;
  const uint32_t t0 = 2U * pair;
  const uint32_t t1 = t0 + 1U;
  const uint32_t t = t0 + static_cast<uint32_t>(qi);
  const bool t_valid = t < n;
  const int nv0 = t0 < n ? static_cast<int>(n_cells[t0]) : 0;
  const int nv1 = t1 < n ? static_cast<int>(n_cells[t1]) : 0;
  const int nv_max = nv0 > nv1 ? nv0 : nv1;
  const int nv_mine = qi == 0 ? nv0 : nv1;
  const int total_tiles = (nv_max + 15) >> 4;
  const int head = mt * 16 + n_lane;

  h16 qf[8];
  if (t_valid) {
    const float* qp =
        q_all + (static_cast<size_t>(t) * kHeads + head) * kLatent + 128 * qq;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const float4* p = reinterpret_cast<const float4*>(qp + 16 * s);
      const float4 f0 = p[0];
      const float4 f1 = p[1];
      const float4 f2 = p[2];
      const float4 f3 = p[3];
      qf[s] = MakeH16(make_uint4(Pack2(f0.x, f0.y), Pack2(f0.z, f0.w),
                                 Pack2(f1.x, f1.y), Pack2(f1.z, f1.w)),
                      make_uint4(Pack2(f2.x, f2.y), Pack2(f2.z, f2.w),
                                 Pack2(f3.x, f3.y), Pack2(f3.z, f3.w)));
    }
  } else {
#pragma unroll
    for (int s = 0; s < 8; ++s)
      qf[s] = MakeH16(make_uint4(0, 0, 0, 0), make_uint4(0, 0, 0, 0));
  }

  f8 acc[8];
#pragma unroll
  for (int i = 0; i < 8; ++i)
    acc[i] = f8{0, 0, 0, 0, 0, 0, 0, 0};

  float m = -1e30F;
  float ls = 0.0F;
  const float c = scale * kLog2E;

  // Gather geometry: 1024 threads load 16 keys x 512 FP16 = 1 uint4 each.
  const int cT0 = tid >> 4;       // 0..63 (dim chunk 8*cT0 .. 8*cT0+7)
  const int tg = (tid >> 2) & 3;  // 0..3 (key group 4*tg)
  const int te = (tid >> 1) & 1;  // 0..1 (key parity)
  const int ph = tid & 1;         // 0 = key 4*tg+te, 1 = key 4*tg+te+2
  const int k_my = 4 * tg + te + 2 * ph;
  uint4 ga = make_uint4(0, 0, 0, 0);

  auto gload = [&](int tau) {
    const int v = tau * 16 + k_my;
    ga = v < nv_max ? *reinterpret_cast<const uint4*>(
                          cache + static_cast<size_t>(v) * kLatent + 8 * cT0)
                    : make_uint4(0, 0, 0, 0);
  };

  auto wK = [&]() {
    *reinterpret_cast<uint4*>(Kn + k_my * kKPitch + 16 * cT0) = ga;
  };

  auto wV = [&]() {
    uint4 pr_other;
    pr_other.x = __shfl_xor(ga.x, 1, 32);
    pr_other.y = __shfl_xor(ga.y, 1, 32);
    pr_other.z = __shfl_xor(ga.z, 1, 32);
    pr_other.w = __shfl_xor(ga.w, 1, 32);
    const uint32_t av[4] = {
        ph == 0 ? ga.x : pr_other.x, ph == 0 ? ga.y : pr_other.y,
        ph == 0 ? ga.z : pr_other.z, ph == 0 ? ga.w : pr_other.w};
    const uint32_t bv[4] = {
        ph == 0 ? pr_other.x : ga.x, ph == 0 ? pr_other.y : ga.y,
        ph == 0 ? pr_other.z : ga.z, ph == 0 ? pr_other.w : ga.w};
    const int j0 = ph * 4;
#pragma unroll
    for (int jj = 0; jj < 4; ++jj) {
      const int j = j0 + jj;
      const uint32_t a = av[j >> 1];
      const uint32_t b = bv[j >> 1];
      const uint32_t pr = (j & 1) ? ((a >> 16) | (b & 0xffff0000U))
                                  : ((a & 0xffffU) | (b << 16));
      const int d = (8 * cT0 + j) ^ (cT0 & 3);
      *reinterpret_cast<uint32_t*>(Vt + d * kVPitch + 16 * te + 4 * tg) = pr;
    }
  };

  if (total_tiles > 0) {
    gload(0);
    wK();
  }
  __syncthreads();

  const char* kb = Kn + n_lane * kKPitch + 2 * 128 * qq;
  float* sp_buf = qi == 0 ? Sp : reinterpret_cast<float*>(Kn);
  float* spw = sp_buf + ((mt * 4 + qq) * 16 + hh) * 16 + n_lane;

  for (int tau = 0; tau < total_tiles; ++tau) {
    const bool more = tau + 1 < total_tiles;
    wV();
    if (more)
      gload(tau + 1);

    // QK: 8 WMMA steps over the 128-dim quarter (16 keys x 16 heads).
    f8 s0 = f8{0, 0, 0, 0, 0, 0, 0, 0};
    f8 s1 = s0;
#pragma unroll
    for (int k = 0; k < 8; ++k) {
      const uint4* kp = reinterpret_cast<const uint4*>(kb + 32 * k);
      const h16 af = MakeH16(kp[0], kp[1]);
      if ((k & 1) == 0) {
        s0 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, qf[k], s0);
      } else {
        s1 = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(af, qf[k], s1);
      }
    }
#pragma unroll
    for (int i = 0; i < 8; ++i)
      s0[i] += s1[i];
    // Wait for all 32 waves to finish reading Kn before qi==1 reuses Kn.
    LdsBarrier();

#pragma unroll
    for (int i = 0; i < 8; ++i)
      spw[2 * i * 16] = s0[i];
    LdsBarrier();

    float sv[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      float p[4];
#pragma unroll
      for (int q2 = 0; q2 < 4; ++q2) {
        p[q2] = (q2 == qq)
                    ? s0[i]
                    : sp_buf[(((mt * 4 + q2) * 16 + 2 * i + hh) * 16) + n_lane];
      }
      sv[i] = ((p[0] + p[1]) + (p[2] + p[3])) * c;
    }

    float mx = -INFINITY;
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      const bool ok = tau * 16 + 2 * i + hh < nv_mine;
      sv[i] = ok ? sv[i] : -INFINITY;
      mx = fmaxf(mx, sv[i]);
    }
    mx = fmaxf(mx, PermF(mx));
    const bool upd = mx > m + kLazy;
    const float mn = upd ? mx : m;
    const float alpha = upd ? __builtin_amdgcn_exp2f(m - mn) : 1.0F;
    m = mn;

    float ps = 0.0F;
    uint32_t pw[4];
#pragma unroll
    for (int i = 0; i < 8; i += 2) {
      const float p0 = __builtin_amdgcn_exp2f(sv[i] - mn);
      const float p1 = __builtin_amdgcn_exp2f(sv[i + 1] - mn);
      ps += p0 + p1;
      pw[i >> 1] = Pack2(p0, p1);
    }
    ls = ls * alpha + ps;
    if (__any(upd)) {
#pragma unroll
      for (int i = 0; i < 8; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j)
          acc[i][j] *= alpha;
      }
    }

    const h16 pb = MakeH16(
        make_uint4(pw[0], pw[1], pw[2], pw[3]),
        make_uint4(Perm16(pw[0]), Perm16(pw[1]), Perm16(pw[2]), Perm16(pw[3])));

    // PV: 8 WMMA steps over the 128 output dims owned by this quarter.
    uint4 fv[3][2];
    const char* vpb[8];
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
      const int d = 16 * (8 * qq + tt) + n_lane;
      vpb[tt] = Vt + (d ^ ((d >> 3) & 3)) * kVPitch;
    }
#pragma unroll
    for (int tt = 0; tt < 2; ++tt) {
      fv[tt][0] = *reinterpret_cast<const uint4*>(vpb[tt] + 16 * hh);
      fv[tt][1] = *reinterpret_cast<const uint4*>(vpb[tt] + 16 * (hh ^ 1));
    }
#pragma unroll
    for (int tt = 0; tt < 8; ++tt) {
      if (tt + 2 < 8) {
        fv[(tt + 2) % 3][0] =
            *reinterpret_cast<const uint4*>(vpb[tt + 2] + 16 * hh);
        fv[(tt + 2) % 3][1] =
            *reinterpret_cast<const uint4*>(vpb[tt + 2] + 16 * (hh ^ 1));
      }
      __builtin_amdgcn_sched_barrier(0);
      acc[tt] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(
          MakeH16(fv[tt % 3][0], fv[tt % 3][1]), pb, acc[tt]);
      __builtin_amdgcn_sched_barrier(0);
    }
    LdsBarrier();
    if (more) {
      wK();
      LdsBarrier();
    }
  }

  if (!t_valid)
    return;
  ls += PermF(ls);
  const float inv = 1.0F / fmaxf(ls, 1e-30F);
  float* op =
      out_all + (static_cast<size_t>(t) * kHeads + head) * kLatent + 128 * qq;
#pragma unroll
  for (int tt = 0; tt < 8; ++tt) {
#pragma unroll
    for (int i = 0; i < 8; ++i) {
      op[16 * tt + 2 * i + hh] = acc[tt][i] * inv;
    }
  }
}

}  // namespace

extern "C" int glm53_mla_attn_wmma_causal(const float* q,
                                          const uint16_t* cache_f16,
                                          const uint32_t* n_cells, float scale,
                                          float* out, uint32_t heads,
                                          uint32_t n, hipStream_t stream) {
  if (n == 0)
    return 0;
  if (heads != kHeads)
    return 1;
  const uint32_t pairs = (n + 1U) / 2U;
  MlaAttnWmmaKernel2Q<<<pairs, 1024, 0, stream>>>(
      q, reinterpret_cast<const _Float16*>(cache_f16), n_cells, scale, out, n);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" int glm53_mla_attn_wmma(const float* q, const uint16_t* cache_f16,
                                   const int32_t* cells,
                                   const uint32_t* n_cells, uint32_t max_cells,
                                   float scale, float* out, uint32_t heads,
                                   uint32_t n, hipStream_t stream) {
  if (n == 0)
    return 0;
  if (heads != kHeads)
    return 1;
  MlaAttnWmmaKernel<false><<<n, 512, 0, stream>>>(
      q, reinterpret_cast<const _Float16*>(cache_f16), cells, n_cells,
      max_cells, scale, out, nullptr, nullptr, 1);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

extern "C" uint64_t glm53_mla_attn_wmma_splitk_scratch_floats(uint32_t n,
                                                              uint32_t splits) {
  const uint64_t slots = static_cast<uint64_t>(n) * splits * kHeads;
  return slots * (kLatent + 2);
}

extern "C" int glm53_mla_attn_wmma_splitk(
    const float* q, const uint16_t* cache_f16, const int32_t* cells,
    const uint32_t* n_cells, uint32_t max_cells, float scale, float* out,
    float* scratch, uint32_t heads, uint32_t n, uint32_t splits,
    hipStream_t stream) {
  if (n == 0)
    return 0;
  if (heads != kHeads || splits == 0 || scratch == nullptr)
    return 1;
  const size_t slots = static_cast<size_t>(n) * splits * kHeads;
  float* part_o = scratch;
  float* part_m = part_o + slots * kLatent;
  float* part_l = part_m + slots;
  MlaAttnWmmaKernel<true><<<dim3(n, splits), 512, 0, stream>>>(
      q, reinterpret_cast<const _Float16*>(cache_f16), cells, n_cells,
      max_cells, scale, part_o, part_m, part_l, splits);
  MlaAttnSplitReduceKernel<<<dim3(kHeads, n), kLatent, 0, stream>>>(
      part_o, part_m, part_l, out, splits);
  return hipGetLastError() == hipSuccess ? 0 : 1;
}

#if defined(__HIP_DEVICE_COMPILE__)
#pragma clang attribute pop
#endif
