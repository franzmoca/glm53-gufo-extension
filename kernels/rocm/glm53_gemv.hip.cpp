/* Single-token decode projections for the V4.1 Flash dense Q5_K, Q6_K and
 * Q8_0 weights (and the DSpark drafter's Q4_K): weights stay in their GGUF
 * blocks, activations stay FP32. A
 * lane's unit of work is one 16-byte vector of quantized values; lanes
 * holding the same task of different rows read the same activations, which
 * the hardware broadcasts. A workgroup's eight waves form 8 / S row groups
 * of S waves; the S waves of a group take interleaved super-blocks of its
 * rows and are summed in wave order. */
#include "glm53_gemv.h"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstdio>

#include "glm53_gemv_tasks.hpp"

namespace {

using namespace glm53_gemv_tasks;

constexpr int kWave = 32;
constexpr int kWaves = 8;

__device__ __forceinline__ float XorLane(float v, int offset) {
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
  return __shfl_xor(v, offset, kWave);
}

template<int kType>
struct Format;
template<>
struct Format<13> {  // Q5_K
  static constexpr int kBlockBytes = 176;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<true>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    Decode(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<true>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
};
template<>
struct Format<12> {  // Q4_K (DSpark drafter projections)
  static constexpr int kBlockBytes = 144;
  static constexpr int kTasks = 8;
  using Raw = RawQ45K;
  using SplitRaw = Raw;
  static __device__ __forceinline__ Raw Load(const uint8_t* b, int t) {
    return LoadQ45K<false>(b, t);
  }
  static __device__ __forceinline__ Raw LoadSplit(const uint8_t* b, int t) {
    return Load(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const Raw& r, int t,
                                                     float (&w)[32]) {
    Decode(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const Raw& r, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ45K<false>(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return DotQ45K(acc, w, t, x);
  }
};
template<>
struct Format<14> {  // Q6_K (Unsloth's dense projections)
  static constexpr int kBlockBytes = 210;
  static constexpr int kTasks = 8;
  using SplitRaw = RawQ6K32;
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    return LoadQ6K32(b, t);
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& r, int t,
                                                     float (&w)[32]) {
    DecodeQ6K32(r, t, w);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ6K32(b, t, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    const float* xv = x + OffsetQ6K32(t);
    acc = Accumulate<16>(acc, w, xv);
    return Accumulate<16>(acc, w + 16, xv + 32);
  }
};
struct RawQ8_0 {
  uint32_t r[9];
};
template<>
struct Format<8> {  // Q8_0, eight 34-byte blocks per 256 values
  static constexpr int kBlockBytes = 272;
  static constexpr int kTasks = 8;
  /* The split kernel's register ring: the nine words around block t, decoded
   * as DecodeQ8_0 does. */
  struct SplitRaw : RawQ8_0 {};
  static __device__ __forceinline__ SplitRaw LoadSplit(const uint8_t* b,
                                                       int t) {
    const auto* words =
        reinterpret_cast<const uint32_t*>(b + 34 * t - (t & 1 ? 2 : 0));
    SplitRaw r;
#pragma unroll
    for (int i = 0; i < 9; ++i)
      r.r[i] = words[i];
    return r;
  }
  static __device__ __forceinline__ void DecodeSplit(const SplitRaw& raw, int t,
                                                     float (&w)[32]) {
    const bool odd = (t & 1) != 0;
    const float d = HalfBits(odd ? raw.r[0] >> 16 : raw.r[0]);
    uint32_t qs[8];
#pragma unroll
    for (int i = 0; i < 8; ++i)
      qs[i] = odd ? raw.r[i + 1]
                  : __builtin_amdgcn_alignbyte(raw.r[i + 1], raw.r[i], 2);
    const auto* q = reinterpret_cast<const int8_t*>(qs);
#pragma unroll
    for (int i = 0; i < 32; ++i)
      w[i] = d * static_cast<float>(q[i]);
  }
  static __device__ __forceinline__ void Decode(const uint8_t* b, int t,
                                                float (&w)[32]) {
    DecodeQ8_0(b + 34 * t, (t & 1) != 0, w);
  }
  static __device__ __forceinline__ float Dot(float acc, const float (&w)[32],
                                              int t, const float* x) {
    return Accumulate<32>(acc, w, x + 32 * t);
  }
};

/* Row r of token c reads x + c * x_stride + (r / rows_per_x) * k, for the
 * first n <= kCols tokens. Rows from m1 on come from w2 and go to y2 (row
 * r - m1, token stride m - m1); the others to y (token stride y_stride). With
 * kSwiGLU, w_up holds a second matrix of the same shape whose rows are taken
 * in the same pass, and row r stores silu(min(gate, limit)) * clamp(up,
 * +-limit). Each lane decodes its weights once for all tokens; every token
 * sees the FMA order of a single-token pass. */
template<int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    gemv_kernel(const uint8_t* __restrict__ w, const uint8_t* __restrict__ w_up,
                float limit, const float* __restrict__ x, uint64_t x_stride,
                float* __restrict__ y, uint32_t y_stride, uint32_t m,
                uint32_t k, uint32_t rows_per_x, const uint8_t* __restrict__ w2,
                float* __restrict__ y2, uint32_t m1, uint32_t n) {
  using F = Format<kType>;
  constexpr int kRowsPerWave = kWave / F::kTasks;
  constexpr int kGroups = kWaves / S;
  __shared__ float partial[S > 1 ? kCols : 1][kWaves][kWave];
  __shared__ float partial_up[S > 1 && kSwiGLU ? kCols : 1][kWaves][kWave];
  const int lane = threadIdx.x % kWave;
  const int wave = threadIdx.x / kWave;
  const int group = wave / S;
  const int slice = wave % S;
  const int t = lane % F::kTasks;
  const uint32_t row =
      (blockIdx.x * kGroups + group) * kRowsPerWave + lane / F::kTasks;
  const uint32_t blocks_per_row = k / 256;
  float acc[kCols] = {};
  float acc_up[kCols] = {};
  const bool second = row >= m1;
  if (row < m) {
    const uint64_t offset =
        (uint64_t)(second ? row - m1 : row) * blocks_per_row * F::kBlockBytes;
    const uint8_t* base = (second ? w2 : w) + offset;
    const float* xr = x + (uint64_t)(row / rows_per_x) * k;
    if constexpr (kCols > 1 && requires { typename F::SplitRaw; }) {
      /* Several tokens make each block's FMAs long; the next block's
       * weights load before this block is decoded. */
      const uint8_t* base_up = kSwiGLU ? w_up + offset : nullptr;
      typename F::SplitRaw next{}, next_up{};
      if (slice < (int)blocks_per_row) {
        next = F::LoadSplit(base + (uint64_t)slice * F::kBlockBytes, t);
        if constexpr (kSwiGLU)
          next_up = F::LoadSplit(base_up + (uint64_t)slice * F::kBlockBytes, t);
      }
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        const typename F::SplitRaw raw = next, raw_up = next_up;
        if (blk + S < blocks_per_row) {
          next = F::LoadSplit(base + (uint64_t)(blk + S) * F::kBlockBytes, t);
          if constexpr (kSwiGLU)
            next_up =
                F::LoadSplit(base_up + (uint64_t)(blk + S) * F::kBlockBytes, t);
        }
        float wv[32];
        F::DecodeSplit(raw, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::DecodeSplit(raw_up, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
    } else if constexpr (kCols == 1 && kType == 8) {
      /* Single-row Q8_0: keep U blocks of weight loads in flight per lane
       * before decoding and accumulating in exact block order. */
      constexpr int U = kSwiGLU ? 2 : 4;
      const uint8_t* base_up = kSwiGLU ? w_up + offset : nullptr;
      using RawT = typename F::SplitRaw;
      uint32_t blk = slice;
      for (; blk + (U - 1) * S < blocks_per_row; blk += U * S) {
        RawT r[U];
        RawT r_up[kSwiGLU ? U : 1];
#pragma unroll
        for (int u = 0; u < U; ++u) {
          r[u] =
              F::LoadSplit(base + (uint64_t)(blk + u * S) * F::kBlockBytes, t);
          if constexpr (kSwiGLU)
            r_up[u] = F::LoadSplit(
                base_up + (uint64_t)(blk + u * S) * F::kBlockBytes, t);
        }
#pragma unroll
        for (int u = 0; u < U; ++u) {
          float wv[32];
          F::DecodeSplit(r[u], t, wv);
          acc[0] = F::Dot(acc[0], wv, t, xr + (blk + u * S) * 256);
          if constexpr (kSwiGLU) {
            F::DecodeSplit(r_up[u], t, wv);
            acc_up[0] = F::Dot(acc_up[0], wv, t, xr + (blk + u * S) * 256);
          }
        }
      }
      for (; blk < blocks_per_row; blk += S) {
        const RawT r = F::LoadSplit(base + (uint64_t)blk * F::kBlockBytes, t);
        RawT r_up{};
        if constexpr (kSwiGLU)
          r_up = F::LoadSplit(base_up + (uint64_t)blk * F::kBlockBytes, t);
        float wv[32];
        F::DecodeSplit(r, t, wv);
        acc[0] = F::Dot(acc[0], wv, t, xr + blk * 256);
        if constexpr (kSwiGLU) {
          F::DecodeSplit(r_up, t, wv);
          acc_up[0] = F::Dot(acc_up[0], wv, t, xr + blk * 256);
        }
      }
    } else
#pragma unroll 2
      for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
        float wv[32];
        F::Decode(base + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          if (kCols == 1 || c < (int)n)
            acc[c] = F::Dot(acc[c], wv, t, xr + c * x_stride + blk * 256);
        if constexpr (kSwiGLU) {
          F::Decode(w_up + offset + (uint64_t)blk * F::kBlockBytes, t, wv);
#pragma unroll
          for (int c = 0; c < kCols; ++c)
            if (kCols == 1 || c < (int)n)
              acc_up[c] =
                  F::Dot(acc_up[c], wv, t, xr + c * x_stride + blk * 256);
        }
      }
  }
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
#pragma unroll
    for (int offset = F::kTasks / 2; offset > 0; offset >>= 1) {
      acc[c] += XorLane(acc[c], offset);
      if constexpr (kSwiGLU)
        acc_up[c] += XorLane(acc_up[c], offset);
    }
  }
  if constexpr (S > 1) {
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
      partial[c][wave][lane] = acc[c];
      if constexpr (kSwiGLU)
        partial_up[c][wave][lane] = acc_up[c];
    }
    __syncthreads();
    if (slice != 0)
      return;
#pragma unroll
    for (int c = 0; c < kCols; ++c) {
#pragma unroll
      for (int s = 1; s < S; ++s) {
        acc[c] += partial[c][wave + s][lane];
        if constexpr (kSwiGLU)
          acc_up[c] += partial_up[c][wave + s][lane];
      }
    }
  }
  if (t != 0 || row >= m)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (kCols > 1 && c >= (int)n)
      break;
    if constexpr (kSwiGLU) {
      float g = acc[c];
      float u = acc_up[c];
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      y[(uint64_t)c * y_stride + row] = g / (1.0f + expf(-g)) * u;
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row - m1] = acc[c];
    } else {
      y[(uint64_t)c * y_stride + row] = acc[c];
    }
  }
}

/* Several tokens over Q5_K rows. The lane layout above re-reads each
 * block's activations in every wave, eight tasks per load, and at 8 tokens
 * those vector loads, not the weights, bound it. Here wave w takes task w of
 * 32 rows (one per lane), so a wave's activations are uniform and come
 * through scalar loads; the vector unit loads only weights. Workgroup
 * (tile, slice) runs blocks slice, slice + S, ... in order, as a slice wave
 * above does, reduces the tasks in its xor-tree order
 * ((a0 + a4) + (a2 + a6)) + ((a1 + a5) + (a3 + a7)) and stores the slice
 * result; the tile's last workgroup (atomic counter) adds the S slice
 * results in wave order. With kSwiGLU, w_up's rows run in the same pass
 * (their slice results follow the gate's in part) and the last workgroup
 * stores the SwiGLU as the kernel above does. Every row and token matches
 * the kernel above bit for bit. */
template<int kType, int S, bool kSwiGLU, int kCols>
__global__ void __launch_bounds__(kWave* kWaves)
    split_gemv_kernel(const uint8_t* __restrict__ w,
                      const uint8_t* __restrict__ w_up, float limit,
                      const float* __restrict__ x, uint64_t x_stride,
                      float* __restrict__ y, uint32_t y_stride, uint32_t m,
                      uint32_t k, uint32_t rows_per_x,
                      const uint8_t* __restrict__ w2, float* __restrict__ y2,
                      uint32_t m1, uint32_t n, float* __restrict__ part,
                      uint32_t* __restrict__ counter) {
  using F = Format<kType>;
  static_assert(F::kTasks == kWaves, "one wave per task");
  constexpr int kMats = kSwiGLU ? 2 : 1;
  __shared__ float red[kWaves / 2][kMats][kCols][kWave];
  const int lane = threadIdx.x % kWave;
  const int t = __builtin_amdgcn_readfirstlane(threadIdx.x / kWave);
  const uint32_t tile = blockIdx.x / S;
  const uint32_t slice = blockIdx.x % S;
  const uint32_t row0 = tile * kWave;
  const uint32_t row = min(row0 + lane, m - 1);
  const uint32_t blocks_per_row = k / 256;
  // m1 is a multiple of 32, so a workgroup's rows come from one matrix.
  const bool second = row0 >= m1;
  const uint64_t offset =
      (uint64_t)(second ? row - m1 : row) * blocks_per_row * F::kBlockBytes;
  const uint8_t* base[kMats];
  base[0] = (second ? w2 : w) + offset;
  if constexpr (kSwiGLU)
    base[kMats - 1] = w_up + offset;
  // rows_per_x is m or a multiple of 32, so a workgroup shares its x row.
  const float* xr = x + (uint64_t)(row0 / rows_per_x) * k;
  float acc[kMats][kCols] = {};
  typename F::SplitRaw next[kMats] = {};
  if (slice < blocks_per_row)
#pragma unroll
    for (int i = 0; i < kMats; ++i)
      next[i] = F::LoadSplit(base[i] + (uint64_t)slice * F::kBlockBytes, t);
  for (uint32_t blk = slice; blk < blocks_per_row; blk += S) {
    typename F::SplitRaw raw[kMats];
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      raw[i] = next[i];
      if (blk + S < blocks_per_row)
        next[i] =
            F::LoadSplit(base[i] + (uint64_t)(blk + S) * F::kBlockBytes, t);
    }
#pragma unroll
    for (int i = 0; i < kMats; ++i) {
      float wv[32];
      F::DecodeSplit(raw[i], t, wv);
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        if (c < (int)n)
          acc[i][c] = F::Dot(acc[i][c], wv, t, xr + c * x_stride + blk * 256);
    }
  }
  /* Xor tree over the tasks: partner offset 4, then 2, then 1. */
#pragma unroll
  for (int offset = kWaves / 2; offset > 0; offset >>= 1) {
    if (t >= offset && t < 2 * offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          red[t - offset][i][c][lane] = acc[i][c];
    __syncthreads();
    if (t < offset)
#pragma unroll
      for (int i = 0; i < kMats; ++i)
#pragma unroll
        for (int c = 0; c < kCols; ++c)
          acc[i][c] += red[t][i][c][lane];
    __syncthreads();
  }
  if (t != 0)
    return;
  const bool valid = row0 + lane < m;  // part rows are exactly m apart
  if constexpr (S > 1) {
#pragma unroll
    for (int i = 0; i < kMats; ++i)
#pragma unroll
      for (int c = 0; c < kCols; ++c)
        if (c < (int)n && valid)
          part[(((uint64_t)i * S + slice) * kCols + c) * m + row0 + lane] =
              acc[i][c];
    __threadfence();
    uint32_t done = 0;
    if (lane == 0)
      done = atomicAdd(&counter[tile], 1u);
    if (__shfl(done, 0, kWave) != S - 1)
      return;
    __threadfence();
    if (lane == 0)
      counter[tile] = 0;  // ready for the next launch
  }
  if (!valid)
    return;
#pragma unroll
  for (int c = 0; c < kCols; ++c) {
    if (c >= (int)n)
      break;
    float total[kMats];
    if constexpr (S > 1) {
#pragma unroll
      for (int i = 0; i < kMats; ++i) {
#pragma unroll
        for (int s = 0; s < S; ++s) {
          const float v = __hip_atomic_load(
              &part[(((uint64_t)i * S + s) * kCols + c) * m + row0 + lane],
              __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_AGENT);
          total[i] = s ? total[i] + v : v;
        }
      }
    } else {
#pragma unroll
      for (int i = 0; i < kMats; ++i)
        total[i] = acc[i][c];
    }
    if constexpr (kSwiGLU) {
      float g = total[0];
      float u = total[1];
      if (limit > 0.0f) {
        u = fminf(fmaxf(u, -limit), limit);
        g = fminf(g, limit);
      }
      y[(uint64_t)c * y_stride + row0 + lane] = g / (1.0f + expf(-g)) * u;
    } else if (second) {
      y2[(uint64_t)c * (m - m1) + row0 + lane - m1] = total[0];
    } else {
      y[(uint64_t)c * y_stride + row0 + lane] = total[0];
    }
  }
}

/* Slice results and per-tile counters of split_gemv_kernel: every launch
 * runs on the null stream, so one buffer serves them in turn. 64 MiB holds
 * the 129,280-row output head's 8 slices for 16 tokens (DSpark verification),
 * which took 43-47% less time than the lane layout there. */
constexpr uint64_t kSplitPartFloats = 16ull * 16 * 65536;
struct SplitScratch {
  float* part = nullptr;
  uint32_t* counter = nullptr;
};
const SplitScratch& split_scratch() {
  static const SplitScratch scratch = [] {
    SplitScratch s;
    const uint64_t tiles = kSplitPartFloats / 32;
    if (hipMalloc(&s.part, kSplitPartFloats * sizeof(float)) != hipSuccess ||
        hipMalloc(&s.counter, tiles * sizeof(uint32_t)) != hipSuccess ||
        hipMemset(s.counter, 0, tiles * sizeof(uint32_t)) != hipSuccess ||
        hipDeviceSynchronize() != hipSuccess) {
      (void)hipGetLastError();
      s = {};
    }
    return s;
  }();
  return scratch;
}

/* The second matrix of a pair (w2, y2 from row m1), or none (m1 = m). */
struct Second {
  const void* w;
  float* y;
  uint32_t m1;
};

/* Tokens of one launch: x rows x_stride floats apart, y rows y_stride apart. */
struct Tokens {
  uint32_t n;
  uint64_t x_stride;
  uint32_t y_stride;
};

template<int kType, int S, int kCols>
void launch(const void* w, const void* w_up, float limit, const float* x,
            float* y, uint32_t m, uint32_t k, uint32_t rows_per_x,
            Second second, Tokens tokens, hipStream_t stream) {
  constexpr uint32_t kRows = (kWave / Format<kType>::kTasks) * (kWaves / S);
  const uint32_t blocks = (m + kRows - 1) / kRows;
  const auto* w2 = static_cast<const uint8_t*>(second.w);
  if constexpr ((kType == 13 || kType == 12 || kType == 8 || kType == 14) &&
                kCols > 1) {
    /* Plain Q5_K and Q4_K rows from 2 tokens, plain and paired Q6_K/Q8_0 rows
     * from 4, the fused SwiGLU from 6; below those the lane layout is as fast
     * or faster. */
    const bool split =
        w_up ? kCols >= 6 : kCols >= (kType == 13 || kType == 12 ? 2 : 4);
    if (split && second.m1 % kWave == 0 &&
        (rows_per_x == m || rows_per_x % kWave == 0) &&
        (uint64_t)m * S * kCols * (w_up ? 2 : 1) <= kSplitPartFloats) {
      const SplitScratch& scratch = split_scratch();
      if (scratch.part) {
        const auto* wu = static_cast<const uint8_t*>(w_up);
        const auto* wg = static_cast<const uint8_t*>(w);
        const uint32_t grid = (m + kWave - 1) / kWave * S;
        if (w_up)
          split_gemv_kernel<kType, S, true, kCols>
              <<<grid, kWave * kWaves, 0, stream>>>(
                  wg, wu, limit, x, tokens.x_stride, y, tokens.y_stride, m, k,
                  rows_per_x, w2, second.y, second.m1, tokens.n, scratch.part,
                  scratch.counter);
        else
          split_gemv_kernel<kType, S, false, kCols>
              <<<grid, kWave * kWaves, 0, stream>>>(
                  wg, nullptr, 0.0f, x, tokens.x_stride, y, tokens.y_stride, m,
                  k, rows_per_x, w2, second.y, second.m1, tokens.n,
                  scratch.part, scratch.counter);
        return;
      }
    }
  }
  if (w_up)
    gemv_kernel<kType, S, true, kCols><<<blocks, kWave * kWaves, 0, stream>>>(
        static_cast<const uint8_t*>(w), static_cast<const uint8_t*>(w_up),
        limit, x, tokens.x_stride, y, tokens.y_stride, m, k, rows_per_x, w2,
        second.y, second.m1, tokens.n);
  else
    gemv_kernel<kType, S, false, kCols><<<blocks, kWave * kWaves, 0, stream>>>(
        static_cast<const uint8_t*>(w), nullptr, 0.0f, x, tokens.x_stride, y,
        tokens.y_stride, m, k, rows_per_x, w2, second.y, second.m1, tokens.n);
}

template<int kType, int kCols>
bool dispatch_slices(const void* w, const void* w_up, float limit,
                     const float* x, float* y, uint32_t m, uint32_t k,
                     uint32_t rows_per_x, int slices, Second second,
                     Tokens tokens, hipStream_t stream) {
  switch (slices) {
    case 1:
      launch<kType, 1, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens, stream);
      return true;
    case 2:
      launch<kType, 2, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens, stream);
      return true;
    case 4:
      launch<kType, 4, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens, stream);
      return true;
    case 8:
      launch<kType, 8, kCols>(w, w_up, limit, x, y, m, k, rows_per_x, second,
                              tokens, stream);
      return true;
    default:
      return false;
  }
}

template<int kType>
int dispatch(const void* w, const void* w_up, float limit, const float* x,
             float* y, uint32_t m, uint32_t k, uint32_t rows_per_x, int slices,
             Second second, Tokens tokens, hipStream_t stream) {
  bool ok = false;
  if (tokens.n == 1)
    ok = dispatch_slices<kType, 1>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n == 2)
    ok = dispatch_slices<kType, 2>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n == 3)
    ok = dispatch_slices<kType, 3>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n == 4)
    ok = dispatch_slices<kType, 4>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n <= 6)
    ok = dispatch_slices<kType, 6>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n <= 8)
    ok = dispatch_slices<kType, 8>(w, w_up, limit, x, y, m, k, rows_per_x,
                                   slices, second, tokens, stream);
  else if (tokens.n <= 16)
    ok = dispatch_slices<kType, 16>(w, w_up, limit, x, y, m, k, rows_per_x,
                                    slices, second, tokens, stream);
  if (!ok)
    return 1;
  const hipError_t err = hipGetLastError();
  if (err == hipSuccess)
    return 0;
  fprintf(stderr, "glm53: gemv launch failed: %s\n", hipGetErrorString(err));
  return 1;
}

}  // namespace

namespace {

int run(int type, const void* w, const void* w_up, float limit, const float* x,
        float* y, uint32_t m, uint32_t k, uint32_t rows_per_x, int slices,
        Second second, Tokens tokens, hipStream_t stream) {
  if (k % 256 != 0 || m == 0 || tokens.n == 0 ||
      tokens.n > GLM53_GEMV_MAX_TOKENS)
    return 1;
  if (rows_per_x == 0)
    rows_per_x = m;
  if (slices <= 0) {
    const uint32_t blocks_per_row = k / 256;
    if (blocks_per_row < 2)
      slices = 1;
    else if (blocks_per_row < 4)
      slices = 2;
    else if (blocks_per_row < 8)
      slices = 4;
    else
      slices = 8;
  }
  if (!second.w)
    second.m1 = m;
  switch (type) {
    case 13:
      return dispatch<13>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens, stream);
    case 8:
      return dispatch<8>(w, w_up, limit, x, y, m, k, rows_per_x, slices, second,
                         tokens, stream);
    case 12:
      return dispatch<12>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens, stream);
    case 14:
      return dispatch<14>(w, w_up, limit, x, y, m, k, rows_per_x, slices,
                          second, tokens, stream);
    default:
      return 1;
  }
}

}  // namespace

extern "C" int glm53_gemv(int type, const void* w, const float* x, float* y,
                          uint32_t m, uint32_t k, uint32_t rows_per_x,
                          int slices, uint32_t n, uint64_t x_stride,
                          uint32_t y_stride, hipStream_t stream) {
  return run(type, w, nullptr, 0.0f, x, y, m, k, rows_per_x, slices,
             Second{nullptr, nullptr, 0}, Tokens{n, x_stride, y_stride},
             stream);
}

extern "C" int glm53_gemv_pair(int type, const void* w1, float* y1, uint32_t m1,
                               const void* w2, float* y2, uint32_t m2,
                               const float* x, uint32_t k, int slices,
                               uint32_t n, hipStream_t stream) {
  if (!w2 || m2 == 0)
    return 1;
  return run(type, w1, nullptr, 0.0f, x, y1, m1 + m2, k, 0, slices,
             Second{w2, y2, m1}, Tokens{n, k, m1}, stream);
}

extern "C" int glm53_gemv_swiglu(int type, const void* gate, const void* up,
                                 const float* x, float* y, uint32_t m,
                                 uint32_t k, float limit, int slices,
                                 uint32_t n, hipStream_t stream) {
  if (!up)
    return 1;
  return run(type, gate, up, limit, x, y, m, k, 0, slices,
             Second{nullptr, nullptr, 0}, Tokens{n, k, m}, stream);
}
