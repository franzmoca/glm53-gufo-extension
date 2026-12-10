// Kernels of the DFlash2 block drafter (runtime/glm53_dflash.cpp). The
// attention, top-k and selector kernels are Gufo's Inkling 2 Mini DFlash2
// kernels (src/models/inkling2/hip/dflash2.hip), whose attention shape (32
// query and 8 key heads of 128, blocks of 8) GLM-5.3's drafter shares. The
// drafter only proposes: verification checks every proposal exactly.
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>

#ifdef __cplusplus
extern "C" {
#endif

enum {
  GLM53_DFLASH_BLOCK = 8,
  GLM53_DFLASH_HEADS = 32,
  GLM53_DFLASH_KV_HEADS = 8,
  GLM53_DFLASH_HEAD = 128,
  GLM53_DFLASH_TOPK = 16,
  GLM53_DFLASH_RANK = 256,
  GLM53_DFLASH_MAX_LAYERS = 8,
  GLM53_DFLASH_ATTN_SPLITS = 32,
};

// out[t * ld + i] = mean over the 4 streams of h [n][4][dim] (a tap).
int glm53_dflash_tap(const float* h, float* out, uint32_t dim, uint32_t n,
                     uint32_t ld, hipStream_t stream);

// The two-tap grouped dynamic convolution of one side over blocks of 8 rows:
// out[t][c] = sum_tap (base[side][tap][c] + coef[t][side][tap][c / gs]) *
// x[t - tap][c], x[t - 1] = 0 at a block's first row; coef rows [2][2][groups].
int glm53_dflash_dynconv(const float* x, const float* coef, const float* base,
                         int side, float* out, uint32_t n, uint32_t dim,
                         uint32_t groups, hipStream_t stream);

// x += DynConv(y, side 1); h = rms_norm(x) * w (dim % 256 == 0).
int glm53_dflash_conv_add_norm(const float* y, const float* coef,
                               const float* base, float* x, const float* w,
                               float* h, uint32_t n, uint32_t dim,
                               uint32_t groups, float eps, hipStream_t stream);

// Per-head RMS norm and NeoX RoPE of the 8 block rows of q [8][32 * 128] and
// k [8][8 * 128] at positions pos + row, in place.
int glm53_dflash_qk(float* q, float* k, const float* qnorm, const float* knorm,
                    int pos, float theta, float eps, hipStream_t stream);

// Context rows of `layers` layers: K (per-head RMS norm, NeoX RoPE at pos0 +
// r) and V of rows [0, n) into F16 rings [cap][8 * 128] at row (pos0 + r) %
// cap.
struct glm53_dflash_kv_args {
  const float* k[GLM53_DFLASH_MAX_LAYERS];
  const float* v[GLM53_DFLASH_MAX_LAYERS];
  const float* knorm[GLM53_DFLASH_MAX_LAYERS];
  _Float16* kc[GLM53_DFLASH_MAX_LAYERS];
  _Float16* vc[GLM53_DFLASH_MAX_LAYERS];
  int layers, cap, ld, pos0, n;
  float theta, eps;
};
int glm53_dflash_kv_store(const struct glm53_dflash_kv_args* a,
                          hipStream_t stream);

// Block attention: every block row attends the ring's context rows [max(first,
// pos - window), pos) and all 8 block rows (q, k, v as glm53_dflash_qk left
// them). ws: heads * splits * 8 * 130 floats; out [8][32 * 128].
struct glm53_dflash_attn_args {
  const float* q;
  const float* k;
  const float* v;
  const _Float16* kc;
  const _Float16* vc;
  int cap, pos, window, first;
  float* ws;
  float* out;
};
int glm53_dflash_attn(const struct glm53_dflash_attn_args* a,
                      hipStream_t stream);

// The 16 largest (value, id) of each of `rows` rows of `ld`-strided logits
// over columns [0, n), largest first (ties: lower id). ws: rows * ((n + 31) /
// 32) floats.
int glm53_dflash_topk(const float* logits, int ld, int n, int rows, float* ws,
                      float* vals, int32_t* ids, hipStream_t stream);

// out[i][0 .. 256) = row ids[i] of a [rows][256] table (F32, Q8_0, Q4_K or
// Q6_K), dequantized.
int glm53_dflash_rows(int type, const void* table, const int32_t* ids,
                      uint32_t count, float* out, hipStream_t stream);

// The selector's scores: out[j][p][c] = vals[j][c] + <P[pred] * hid[j],
// S[ids[j][c]]> for proposal j's 16 candidates c after predecessor p (the
// anchor at j = 0, written as p = 0; candidate p of proposal j - 1 after).
// sf, pf: [n][16][256] successor and predecessor rows of the candidates; pa
// [256]: the anchor's predecessor row. out [n][16][16].
int glm53_dflash_lattice(const float* vals, const float* hid, const float* sf,
                         const float* pf, const float* pa, int n, float* out,
                         hipStream_t stream);

#ifdef __cplusplus
}
#endif
