// DFlash2 block drafter (incoai GLM-5.3-Flash-DFlash2) on the Decoder's
// GEMVs. References: the DFlash2 model (z-lab/dflash, dflash/model.py),
// Gufo's Inkling 2 Mini DFlash2 drafter (src/models/inkling2/dflash2.cpp) for
// the inference layout, and SGLang's GLM-5.3-Flash capture (the stream mean of
// the completed mHC state).
//
// Context: each committed position's features [f5; f14; f24; f33; f42] (the
// stream means after those trunk blocks) become c = rms_norm(fc . f), and
// every drafter layer keeps K = rope(k_norm(W_k c)), V = W_v c in a ring of
// the last 2048 positions. A block [anchor, mask x 7] at positions pos ..
// pos + 7 runs five layers (non-causal attention over the window and the
// block, each sublayer wrapped in a two-tap grouped dynamic convolution over
// the block rows); rows 1 .. n of the normed output give the target head's
// top 16 each, and the selector walks one path through them. Verification
// decides what is emitted, so the drafter only changes how many tokens a pass
// checks.

#include "glm53_dflash.h"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "glm53_gemv.h"
#include "glm53_ops.h"
#include "runtime/glm53_decode.hpp"

namespace gufo::models::glm53 {
namespace {

const float* F32(const DeviceTensor& t) {
  return static_cast<const float*>(t.ptr);
}

bool DflashGemvType(int type) {
  return type == 8 || type == 12 || type == 13 || type == 14;
}

constexpr std::uint32_t kHc = 4;  // mHC streams
constexpr std::uint32_t kQ = GLM53_DFLASH_HEADS * GLM53_DFLASH_HEAD;
constexpr std::uint32_t kKV = GLM53_DFLASH_KV_HEADS * GLM53_DFLASH_HEAD;
constexpr std::uint32_t kB = GLM53_DFLASH_BLOCK;
constexpr std::uint32_t kTopK = GLM53_DFLASH_TOPK;
constexpr std::uint32_t kRank = GLM53_DFLASH_RANK;

// Without a draft-length callback: drafts while the product of their
// probabilities stays at least this.
float DflashMinP() {
  static const float v = [] {
    const char* env = std::getenv("GLM53_DFLASH_MIN_P");
    return env != nullptr ? std::strtof(env, nullptr) : 0.55F;
  }();
  return v;
}

}  // namespace

bool Decoder::AllocDflash() {
  const Config& c = model_.config();
  const DflashWeights& d = *dflash_;
  const std::size_t dm = c.d_model;
  const std::size_t taps = d.taps.size();
  const std::size_t layers = d.layers.size();
  if (layers > GLM53_DFLASH_MAX_LAYERS || d.block_size != kB ||
      kB > kVerifyMax) {
    return false;
  }
  dflash_tap_of_.assign(c.n_layer, -1);
  for (std::size_t i = 0; i < taps; ++i)
    dflash_tap_of_[d.taps[i]] = static_cast<int>(i);
  dflash_feat_cap_ = std::min(max_chunk_, d.window);
  dflash_feat_ = Alloc(static_cast<std::size_t>(dflash_feat_cap_) * taps * dm);
  // F16 rings: half a float per value
  const std::size_t ring = static_cast<std::size_t>(d.window) * kKV / 2;
  for (std::size_t l = 0; l < layers; ++l) {
    dflash_kc_.push_back(reinterpret_cast<std::uint16_t*>(Alloc(ring)));
    dflash_vc_.push_back(reinterpret_cast<std::uint16_t*>(Alloc(ring)));
  }
  constexpr std::size_t inj = kDflashInjectRows;
  dflash_c_ = Alloc(2 * inj * dm);  // fc output, then its norm
  dflash_kraw_ = Alloc(layers * inj * kKV);
  dflash_vraw_ = Alloc(layers * inj * kKV);
  dflash_x_ = Alloc(kB * dm);
  dflash_h_ = Alloc(kB * dm);
  dflash_a_ = Alloc(kB * dm);
  dflash_y_ = Alloc(kB * dm);
  dflash_coef_ = Alloc(kB * 4 * d.groups);
  dflash_q_ = Alloc(kB * kQ);
  dflash_o_ = Alloc(kB * kQ);
  dflash_k_ = Alloc(kB * kKV);
  dflash_v_ = Alloc(kB * kKV);
  dflash_g_ = Alloc(kB * d.d_ff);
  dflash_u_ = Alloc(kB * d.d_ff);
  dflash_ws_ = Alloc(static_cast<std::size_t>(GLM53_DFLASH_HEADS) *
                     GLM53_DFLASH_ATTN_SPLITS * kB * (GLM53_DFLASH_HEAD + 2));
  const auto head_rows = static_cast<std::size_t>(model_.output().dims[1]);
  dflash_logits_ = Alloc((kB - 1) * head_rows);
  dflash_tkws_ = Alloc((kB - 1) * ((c.n_vocab + 31) / 32));
  dflash_vals_ = Alloc((kB - 1) * kTopK);
  dflash_ids_ = reinterpret_cast<std::int32_t*>(Alloc((kB - 1) * kTopK));
  dflash_hid_ = Alloc((kB - 1) * kRank);
  dflash_sf_ = Alloc((kB - 1) * kTopK * kRank);
  dflash_pf_ = Alloc((kB - 1) * kTopK * kRank);
  dflash_pa_ = Alloc(kRank);
  dflash_lat_ = Alloc((kB - 1) * kTopK * kTopK);
  dflash_anchor_ = reinterpret_cast<std::int32_t*>(Alloc(1));
  dflash_mask_dev_ = Alloc((kB - 1) * dm);
  if (scratch_->screen_head != nullptr) {
    const std::size_t s_top = (kB - 1) * glm53_screen_top();
    dflash_screen_x16_ = Alloc(8 * dm);  // 16 * dm FP16 values
    dflash_screen_idx_ = reinterpret_cast<std::int32_t*>(Alloc(s_top));
    dflash_screen_val_ = Alloc(s_top);
  }
  dflash_mask_embd_.resize(dm);
  model_.Embed(d.mask_token, dflash_mask_embd_.data());
  if (!failed_ && dflash_mask_dev_ != nullptr) {
    std::vector<float> masks((kB - 1) * dm);
    for (std::uint32_t i = 0; i < kB - 1; ++i) {
      std::copy(dflash_mask_embd_.begin(), dflash_mask_embd_.end(),
                masks.begin() + static_cast<std::ptrdiff_t>(i) * dm);
    }
    if (hipMemcpy(dflash_mask_dev_, masks.data(), masks.size() * sizeof(float),
                  hipMemcpyHostToDevice) != hipSuccess) {
      failed_ = true;
    }
  }
  return !failed_;
}

bool Decoder::DflashTap(std::uint32_t il, std::uint32_t pass_rows) {
  if (dflash_ == nullptr || il >= dflash_tap_of_.size() ||
      dflash_tap_of_[il] < 0) {
    return true;
  }
  const std::uint32_t dm = model_.config().d_model;
  const auto taps = static_cast<std::uint32_t>(dflash_->taps.size());
  const std::uint32_t rows = std::min(pass_rows, dflash_feat_cap_);
  const std::uint32_t first = pass_rows - rows;
  dflash_feat_pos0_ = pos_ + first;
  dflash_feat_rows_ = rows;
  if (glm53_dflash_tap(
          h_ + static_cast<std::size_t>(first) * kHc * dm,
          dflash_feat_ + static_cast<std::size_t>(dflash_tap_of_[il]) * dm, dm,
          rows, taps * dm, stream_) != 0) {
    failed_ = true;
    return false;
  }
  return true;
}

bool Decoder::DflashInject(std::uint32_t pos0, std::uint32_t n) {
  if (dflash_ == nullptr)
    return true;
  const DflashWeights& d = *dflash_;
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const auto taps = static_cast<std::uint32_t>(d.taps.size());
  const auto layers = static_cast<int>(d.layers.size());
  const std::uint32_t lo = std::max(pos0, dflash_feat_pos0_);
  const std::uint32_t hi =
      std::min(pos0 + n, dflash_feat_pos0_ + dflash_feat_rows_);
  if (lo >= hi)
    return true;
  if (lo != dflash_valid_ || lo < dflash_first_)
    dflash_first_ = lo;  // a gap: the context before lo is missing
  const std::uint32_t saved_n = n_;
  float* cn = dflash_c_ + static_cast<std::size_t>(kDflashInjectRows) * dm;
  bool ok = true;
  for (std::uint32_t p = lo; ok && p < hi; p += kDflashInjectRows) {
    const std::uint32_t m = std::min(hi - p, kDflashInjectRows);
    n_ = m;
    const float* f =
        dflash_feat_ +
        static_cast<std::size_t>(p - dflash_feat_pos0_) * taps * dm;
    ok = Matvec(d.fc, f, dflash_c_) &&
         glm53_rmsnorm(dflash_c_, F32(d.enc_norm), cn, dm, m, d.eps, stream_) ==
             0;
    glm53_dflash_kv_args ka{};
    for (int l = 0; ok && l < layers; ++l) {
      const DflashLayer& L = d.layers[static_cast<std::size_t>(l)];
      float* k =
          dflash_kraw_ + static_cast<std::size_t>(l) * kDflashInjectRows * kKV;
      float* v =
          dflash_vraw_ + static_cast<std::size_t>(l) * kDflashInjectRows * kKV;
      const bool pair_kv = m <= kVerifyMax && L.wk.type == L.wv.type &&
                           DflashGemvType(L.wk.type) && dm % 256 == 0;
      ok = pair_kv ? glm53_gemv_pair(L.wk.type, L.wk.ptr, k, kKV, L.wv.ptr, v,
                                     kKV, cn, dm, 0, m, stream_) == 0
                   : (Matvec(L.wk, cn, k) && Matvec(L.wv, cn, v));
      ka.k[l] = k;
      ka.v[l] = v;
      ka.knorm[l] = F32(L.k_norm);
      ka.kc[l] = reinterpret_cast<_Float16*>(dflash_kc_[l]);
      ka.vc[l] = reinterpret_cast<_Float16*>(dflash_vc_[l]);
    }
    ka.layers = layers;
    ka.cap = static_cast<int>(d.window);
    ka.ld = kKV;
    ka.pos0 = static_cast<int>(p);
    ka.n = static_cast<int>(m);
    ka.theta = d.theta;
    ka.eps = d.eps;
    ok = ok && glm53_dflash_kv_store(&ka, stream_) == 0;
  }
  n_ = saved_n;
  if (!ok) {
    failed_ = true;
    return false;
  }
  dflash_valid_ = hi;
  return true;
}

bool Decoder::DraftDflash(std::int32_t anchor, std::uint32_t max_drafts,
                          std::vector<std::int32_t>* out_drafts,
                          std::string* error, const DraftPicker* pick,
                          const DraftMore* more) {
  out_drafts->clear();
  if (dflash_ == nullptr || pos_ == 0 || max_drafts == 0 || failed_ ||
      dflash_valid_ != pos_ || dflash_first_ >= pos_ ||
      pos_ + 1 >= max_context_) {
    return true;
  }
  const Config& c = model_.config();
  const DflashWeights& d = *dflash_;
  const std::uint32_t dm = c.d_model;
  const std::uint32_t nd = std::min<std::uint32_t>(
      {max_drafts, kB - 1, kVerifyMax - 1, max_context_ - pos_ - 1});
  const auto fail = [&](const char* what) {
    failed_ = true;
    n_ = 1;
    if (error)
      *error = std::string("glm53: DFlash2 draft failed at ") + what;
    return false;
  };
  // The block: the anchor's raw embedding, then the pre-filled mask rows.
  model_.Embed(anchor, embed_host_.data());
  const auto layers = d.layers.size();
  n_ = kB;
  bool ok =
      hipMemcpyAsync(dflash_x_, embed_host_.data(),
                     static_cast<std::size_t>(dm) * sizeof(float),
                     hipMemcpyHostToDevice, stream_) == hipSuccess &&
      hipMemcpyAsync(dflash_x_ + dm, dflash_mask_dev_,
                     static_cast<std::size_t>(kB - 1) * dm * sizeof(float),
                     hipMemcpyDeviceToDevice, stream_) == hipSuccess &&
      hipMemcpyAsync(dflash_anchor_, &anchor, sizeof(anchor),
                     hipMemcpyHostToDevice, stream_) == hipSuccess &&
      glm53_rmsnorm(dflash_x_, F32(d.layers[0].attn_norm), dflash_h_, dm, kB,
                    d.eps, stream_) == 0;
  const int pos = static_cast<int>(pos_);
  for (std::size_t l = 0; ok && l < layers; ++l) {
    const DflashLayer& L = d.layers[l];
    const DeviceTensor& next_norm =
        l + 1 < layers ? d.layers[l + 1].attn_norm : d.output_norm;
    glm53_dflash_attn_args aa{};
    aa.q = dflash_q_;
    aa.k = dflash_k_;
    aa.v = dflash_v_;
    aa.kc = reinterpret_cast<const _Float16*>(dflash_kc_[l]);
    aa.vc = reinterpret_cast<const _Float16*>(dflash_vc_[l]);
    aa.cap = static_cast<int>(d.window);
    aa.pos = pos;
    // block row 0 sees keys within window - 1 positions (q - k < window)
    aa.window = static_cast<int>(d.window) - 1;
    aa.first = static_cast<int>(dflash_first_);
    aa.ws = dflash_ws_;
    aa.out = dflash_o_;
    // attention, wrapped in the attention convolution
    const bool pair_kv =
        L.wk.type == L.wv.type && DflashGemvType(L.wk.type) && dm % 256 == 0;
    ok = Matvec(L.aconv, dflash_h_, dflash_coef_) &&
         glm53_dflash_dynconv(dflash_h_, dflash_coef_, F32(L.aconv_base), 0,
                              dflash_a_, kB, dm, d.groups, stream_) == 0 &&
         Matvec(L.wq, dflash_a_, dflash_q_) &&
         (pair_kv ? glm53_gemv_pair(L.wk.type, L.wk.ptr, dflash_k_, kKV,
                                    L.wv.ptr, dflash_v_, kKV, dflash_a_, dm, 0,
                                    kB, stream_) == 0
                  : (Matvec(L.wk, dflash_a_, dflash_k_) &&
                     Matvec(L.wv, dflash_a_, dflash_v_))) &&
         glm53_dflash_qk(dflash_q_, dflash_k_, F32(L.q_norm), F32(L.k_norm),
                         pos, d.theta, d.eps, stream_) == 0 &&
         glm53_dflash_attn(&aa, stream_) == 0 &&
         Matvec(L.wo, dflash_o_, dflash_y_) &&
         glm53_dflash_conv_add_norm(dflash_y_, dflash_coef_, F32(L.aconv_base),
                                    dflash_x_, F32(L.ffn_norm), dflash_h_, kB,
                                    dm, d.groups, d.eps, stream_) == 0 &&
         // MLP, wrapped in the MLP convolution
         Matvec(L.fconv, dflash_h_, dflash_coef_) &&
         glm53_dflash_dynconv(dflash_h_, dflash_coef_, F32(L.fconv_base), 0,
                              dflash_a_, kB, dm, d.groups, stream_) == 0 &&
         Matvec(L.wg, dflash_a_, dflash_g_) &&
         Matvec(L.wu, dflash_a_, dflash_u_) &&
         glm53_swiglu(dflash_g_, dflash_u_, dflash_g_, kB * d.d_ff, 0.0F,
                      stream_) == 0 &&
         Matvec(L.wd, dflash_g_, dflash_y_) &&
         glm53_dflash_conv_add_norm(dflash_y_, dflash_coef_, F32(L.fconv_base),
                                    dflash_x_, F32(next_norm), dflash_h_, kB,
                                    dm, d.groups, d.eps, stream_) == 0;
  }
  if (!ok)
    return fail("layers");
  // Proposal j comes from block row j + 1: the head's top 16 of rows 1 .. nd,
  // the selector's hidden of them, the codebook rows the walk reads.
  const float* rows = dflash_h_ + dm;
  const auto head_rows = static_cast<int>(model_.output().dims[1]);
  const std::uint32_t cand = nd * kTopK;
  const bool screened =
      scratch_->screen_head != nullptr && dflash_screen_idx_ != nullptr;
  n_ = nd;
  ok = (screened ? glm53_screen_head_topk(
                       scratch_->screen_head, model_.output().ptr, rows, nd,
                       dflash_screen_x16_, dflash_logits_, dflash_screen_idx_,
                       dflash_screen_val_, dflash_vals_, dflash_ids_, kTopK,
                       c.n_vocab, dm, stream_) == 0
                 : (Matvec(model_.output(), rows, dflash_logits_) &&
                    glm53_dflash_topk(
                        dflash_logits_, head_rows, static_cast<int>(c.n_vocab),
                        static_cast<int>(nd), dflash_tkws_, dflash_vals_,
                        dflash_ids_, stream_) == 0)) &&
       Matvec(d.sel_hidden, rows, dflash_hid_) &&
       glm53_dflash_rows(d.sel_succ.type, d.sel_succ.ptr, dflash_ids_, cand,
                         dflash_sf_, stream_) == 0 &&
       glm53_dflash_rows(d.sel_pred.type, d.sel_pred.ptr, dflash_ids_, cand,
                         dflash_pf_, stream_) == 0 &&
       glm53_dflash_rows(d.sel_pred.type, d.sel_pred.ptr, dflash_anchor_, 1,
                         dflash_pa_, stream_) == 0 &&
       glm53_dflash_lattice(dflash_vals_, dflash_hid_, dflash_sf_, dflash_pf_,
                            dflash_pa_, static_cast<int>(nd), dflash_lat_,
                            stream_) == 0;
  std::int32_t ids[kB * kTopK] = {};
  float lat[kB * kTopK * kTopK] = {};
  ok = ok &&
       hipMemcpyAsync(ids, dflash_ids_, cand * sizeof(std::int32_t),
                      hipMemcpyDeviceToHost, stream_) == hipSuccess &&
       hipMemcpyAsync(lat, dflash_lat_, cand * kTopK * sizeof(float),
                      hipMemcpyDeviceToHost, stream_) == hipSuccess &&
       hipStreamSynchronize(stream_) == hipSuccess;
  n_ = 1;
  if (!ok)
    return fail("head");
  // The walk: proposal j chooses among its 16 candidates by their scores
  // after the previous choice; greedy takes the first largest, the picker
  // (sampled or penalized requests) the request's own choice.
  float cum = 1.0F;
  const float min_p = DflashMinP();
  std::uint32_t pred = 0;
  for (std::uint32_t j = 0; j < nd; ++j) {
    const std::int32_t* cid = ids + static_cast<std::size_t>(j) * kTopK;
    const float* sc =
        lat + (static_cast<std::size_t>(j) * kTopK + pred) * kTopK;
    std::int32_t tok = 0;
    float conf = 0.0F;
    std::uint32_t idx = kTopK;
    if (pick != nullptr) {
      tok = (*pick)(cid, sc, kTopK, &conf);
      for (std::uint32_t k = 0; k < kTopK; ++k) {
        if (cid[k] == tok) {
          idx = k;
          break;
        }
      }
    } else {
      idx = 0;
      for (std::uint32_t k = 1; k < kTopK; ++k)
        if (sc[k] > sc[idx])
          idx = k;
      float z = 0.0F;
      for (std::uint32_t k = 0; k < kTopK; ++k)
        z += std::exp(sc[k] - sc[idx]);
      tok = cid[idx];
      conf = 1.0F / z;
    }
    if (tok < 0 || static_cast<std::uint32_t>(tok) >= c.n_vocab)
      break;
    out_drafts->push_back(tok);
    if (more != nullptr) {
      if (!(*more)(conf))
        break;
    } else {
      cum *= conf;
      if (cum < min_p)
        break;
    }
    // A choice outside the candidates has no successor scores.
    if (idx == kTopK)
      break;
    pred = idx;
  }
  return true;
}

}  // namespace gufo::models::glm53
