// DFly2 block drafter (AngelSlim GLM-5.3-Flash-DFly2-B6) on the Decoder's
// kernels. Reference: Jucee's GLM-5.3 DFly2 (ds4/models/glm53/ds4_glm53.c,
// glm_dfly_draft and its helpers, Apache-2.0).
//
// One pass runs the block [anchor, mask x (n - 1)] at positions a .. a + n - 1
// (a = position(), the frontier a - 1) through the drafter's trunk-shaped
// layers: slot 0 first takes eh_proj([enorm(E(anchor)), hnorm(h_{a-1})]),
// the rows enter four mHC streams, and each layer's MLA writes the block's
// latents into its target layer's cache at a .. a + n - 1 (a later pass
// rewrites those rows before reading them) and attends the target indexer's
// selection for the frontier plus the block causally. The streams' mean,
// normed, gives slot k's hidden h_k. Slot k >= 1 then predicts the token at
// a + k from h_k corrected on the token before it (the anchor, then slot
// k - 1's draft): h_k + mlp(c) + attn(c), c = [hidden_norm(h_k),
// embed_norm(E(prev))], where attn reads the frontier's selection of one
// target layer and the slots' latents 0 .. k (kv_in(c) of each), through the
// target's LM head. Drafts are the head's argmax; verification decides what
// is emitted, so the drafter only changes how many tokens a pass checks.

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <string>

#include "glm53_gemv.h"
#include "glm53_mla_wmma.h"
#include "glm53_ops.h"
#include "runtime/glm53_decode.hpp"

namespace gufo::models::glm53 {
namespace {

const float* F32(const DeviceTensor& t) {
  return static_cast<const float*>(t.ptr);
}

bool GemvSwigluType(int type) {
  return type == 8 || type == 12 || type == 13 || type == 14;
}

// Without a draft-length callback: drafts while the product of their
// probabilities stays at least this (Jucee's DS4_GLM_DFLY_CONF default).
float DflyMinP() {
  static const float v = [] {
    const char* env = std::getenv("GLM53_DFLY_MIN_P");
    return env != nullptr ? std::strtof(env, nullptr) : 0.55F;
  }();
  return v;
}

}  // namespace

bool Decoder::AllocDfly() {
  const Config& c = model_.config();
  const DflyWeights& d = *dfly_;
  const std::size_t layers = d.layers.size();
  const std::size_t block = d.block_size;
  const std::size_t dm = c.d_model;
  if (block > kVerifyMax || d.ac_slots < block || block > 16)
    return false;
  dfly_tap_of_.assign(c.n_layer, -1);
  for (std::size_t i = 0; i < layers; ++i) {
    const std::uint32_t il = d.kv_layers[i];
    if (il >= c.n_layer || dfly_tap_of_[il] >= 0)
      return false;  // each drafter layer reads its own target layer
    dfly_tap_of_[il] = static_cast<int>(i);
  }
  const std::size_t stride = max_cells_ + block;
  for (std::size_t i = 0; i < layers; ++i) {
    dfly_tap_cells_.push_back(
        reinterpret_cast<std::int32_t*>(Alloc(kVerifyMax * max_cells_)));
    dfly_tap_n_.push_back(reinterpret_cast<std::uint32_t*>(Alloc(kVerifyMax)));
    dfly_cells_.push_back(
        reinterpret_cast<std::int32_t*>(Alloc(block * stride)));
    dfly_n_.push_back(reinterpret_cast<std::uint32_t*>(Alloc(block)));
  }
  dfly_hid_ = Alloc(block * dm);
  dfly_emb_ = Alloc(dm);
  dfly_cat_ = Alloc(2 * dm);
  dfly_act_ = Alloc(static_cast<std::size_t>(d.corr_down.dims[0]));
  dfly_mlp_ = Alloc(dm);
  dfly_corr_ = Alloc(dm);
  dfly_blocks_ = Alloc(block * c.kv_lora_rank);
  dfly_gates_ = Alloc(c.n_head);
  dfly_mask_embd_.resize(dm);
  model_.Embed(d.mask_token, dfly_mask_embd_.data());
  dfly_emb_host_.resize(dm);
  return !failed_;
}

// After a trunk layer's indexer: the drafter layer reading this layer keeps
// the selection of the pass's last rows (all rows of a verify pass), whose
// last row is the frontier after a decode step and one of them after Keep.
void Decoder::TapSelection(int il) {
  if (dfly_ == nullptr || il < 0 ||
      static_cast<std::size_t>(il) >= dfly_tap_of_.size()) {
    return;
  }
  const int i = dfly_tap_of_[static_cast<std::size_t>(il)];
  if (i < 0)
    return;
  const std::uint32_t rows = std::min(n_, kVerifyMax);
  const std::uint32_t first = n_ - rows;
  const auto layer = static_cast<std::size_t>(i);
  if (hipMemcpyAsync(
          dfly_tap_cells_[layer],
          cells_ + static_cast<std::size_t>(first) * max_cells_,
          static_cast<std::size_t>(rows) * max_cells_ * sizeof(std::int32_t),
          hipMemcpyDeviceToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(dfly_tap_n_[layer], n_cells_ + first,
                     rows * sizeof(std::uint32_t), hipMemcpyDeviceToDevice,
                     stream_) != hipSuccess) {
    failed_ = true;
    return;
  }
  dfly_tap_pos0_ = pos_ + first;
  dfly_tap_rows_ = rows;
}

// Slot k's correction and draft: *best and its head probability *prob.
bool Decoder::DflyCorrect(std::uint32_t k, std::int32_t prev,
                          std::int32_t* best, float* prob) {
  const Config& c = model_.config();
  const DflyWeights& d = *dfly_;
  const std::uint32_t dm = c.d_model;
  const std::uint32_t lat = c.kv_lora_rank;
  const std::uint32_t hd = c.mla_head_dim;
  const std::uint32_t heads = c.n_head;
  const auto ff = static_cast<std::uint32_t>(d.corr_down.dims[0]);
  const std::uint32_t row = (pos_ - 1) - dfly_tap_pos0_;
  const std::size_t ac = d.ac_layer;
  const std::uint32_t ac_slot = slot_[d.kv_layers[ac]];
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
  n_ = 1;
  model_.Embed(prev, dfly_emb_host_.data());
  const float* h_k = dfly_hid_ + static_cast<std::size_t>(k) * dm;
  bool ok =
      hipMemcpyAsync(dfly_emb_, dfly_emb_host_.data(), dm * sizeof(float),
                     hipMemcpyHostToDevice, stream_) == hipSuccess &&
      glm53_concat_norm(h_k, F32(d.corr_hnorm), dfly_emb_, F32(d.corr_enorm),
                        dfly_cat_, dm, 1, c.rms_eps, stream_) == 0;
  // The correction MLP.
  if (d.corr_gate.type == d.corr_up.type && GemvSwigluType(d.corr_gate.type) &&
      (2 * dm) % 256 == 0) {
    ok = ok && glm53_gemv_swiglu(d.corr_gate.type, d.corr_gate.ptr,
                                 d.corr_up.ptr, dfly_cat_, dfly_act_, ff,
                                 2 * dm, 0.0F, 0, 1, stream_) == 0;
  } else {
    ok = ok && Matvec(d.corr_gate, dfly_cat_, gate_) &&
         Matvec(d.corr_up, dfly_cat_, up_) &&
         glm53_swiglu(gate_, up_, dfly_act_, ff, 0.0F, stream_) == 0;
  }
  ok = ok && Matvec(d.corr_down, dfly_act_, dfly_mlp_);
  // The attentive correction: absorbed MLA over the frontier's selection of
  // the target layer, plus the gated read of the slots' latents.
  float* block_k = dfly_blocks_ + static_cast<std::size_t>(k) * lat;
  ok = ok && Matvec(d.ac_q_in, dfly_cat_, lr_) &&
       glm53_rmsnorm(lr_, F32(d.ac_q_a_norm), lr_, c.q_lora_rank, 1, c.rms_eps,
                     stream_) == 0 &&
       Matvec(d.ac_q_b, lr_, qa_) &&
       Grouped(d.ac_k_b, qa_, qabs_, static_cast<int>(lat),
               static_cast<int>(hd), static_cast<int>(heads)) &&
       glm53_mla_attn_wmma_splitk(
           qabs_, mla_cache_f16_[ac_slot],
           dfly_tap_cells_[ac] + static_cast<std::size_t>(row) * max_cells_,
           dfly_tap_n_[ac] + row, max_cells_, scale, lat_, scores_, heads, 1,
           10, stream_) == 0 &&
       Matvec(d.ac_kv_in, dfly_cat_, kv_) &&
       glm53_rmsnorm(kv_, F32(d.ac_kv_a_norm), block_k, lat, 1, c.rms_eps,
                     stream_) == 0 &&
       Matvec(d.ac_block_gate, dfly_cat_, dfly_gates_) &&
       glm53_dfly_block_attn(lat_, qabs_, dfly_blocks_, dfly_gates_,
                             F32(d.ac_gate_bias), F32(d.ac_rel_bias),
                             F32(d.ac_sink), heads, lat, k, d.ac_slots, scale,
                             stream_) == 0 &&
       Grouped(d.ac_v_b, lat_, vout_, static_cast<int>(hd),
               static_cast<int>(lat), static_cast<int>(heads)) &&
       Matvec(d.ac_o, vout_, out_) &&
       glm53_add(h_k, dfly_mlp_, dfly_corr_, dm, stream_) == 0 &&
       glm53_add(dfly_corr_, out_, dfly_corr_, dm, stream_) == 0 &&
       Matvec(model_.output(), dfly_corr_, logits_) &&
       glm53_draft_argmax(logits_, c.n_vocab, 1, argmax_scratch_, argmax_idx_,
                          argmax_prob_, stream_) == 0 &&
       hipMemcpyAsync(best, argmax_idx_, sizeof(*best), hipMemcpyDeviceToHost,
                      stream_) == hipSuccess &&
       hipMemcpyAsync(prob, argmax_prob_, sizeof(*prob), hipMemcpyDeviceToHost,
                      stream_) == hipSuccess &&
       hipStreamSynchronize(stream_) == hipSuccess;
  return ok;
}

bool Decoder::DraftDfly(std::int32_t anchor, std::uint32_t max_drafts,
                        std::vector<std::int32_t>* out_drafts,
                        std::string* error, const DraftMore* more) {
  out_drafts->clear();
  if (dfly_ == nullptr || pos_ == 0 || max_drafts == 0 || failed_)
    return true;
  const std::uint32_t a = pos_;
  // The frontier's taps come from the last pass; a restored session has none.
  if (dfly_tap_rows_ == 0 || a - 1 < dfly_tap_pos0_ ||
      a - 1 >= dfly_tap_pos0_ + dfly_tap_rows_) {
    return true;
  }
  const Config& c = model_.config();
  const DflyWeights& d = *dfly_;
  const std::uint32_t dm = c.d_model;
  std::uint32_t n = std::min<std::uint32_t>(
      {max_drafts + 1, d.block_size, kVerifyMax, max_context_ - a});
  if (n < 2)
    return true;
  const std::uint32_t row = (a - 1) - dfly_tap_pos0_;
  const auto stride = static_cast<std::uint32_t>(max_cells_ + d.block_size);
  const auto fail = [&](const char* what) {
    failed_ = true;
    ext_cells_ = nullptr;
    n_ = 1;
    if (error)
      *error = std::string("glm53: DFly2 draft failed at ") + what;
    return false;
  };

  // Each layer's cells: the frontier's selection, then the block causally.
  for (std::size_t i = 0; i < d.layers.size(); ++i) {
    if (glm53_dfly_cells(
            dfly_tap_cells_[i] + static_cast<std::size_t>(row) * max_cells_,
            dfly_tap_n_[i] + row, a, n, dfly_cells_[i], dfly_n_[i], stride,
            stream_) != 0) {
      return fail("cells");
    }
  }
  // The block's embeddings; slot 0 fuses the frontier's hidden.
  model_.Embed(anchor, embed_host_.data());
  for (std::uint32_t i = 1; i < n; ++i) {
    std::copy(dfly_mask_embd_.begin(), dfly_mask_embd_.end(),
              embed_host_.begin() + static_cast<std::ptrdiff_t>(i) * dm);
  }
  n_ = 1;
  if (hipMemcpyAsync(x_, embed_host_.data(),
                     static_cast<std::size_t>(n) * dm * sizeof(float),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      hipMemcpyAsync(dfly_emb_, embed_host_.data(), dm * sizeof(float),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      glm53_concat_norm(x_, F32(d.fuse_enorm), pending_h_, F32(d.fuse_hnorm),
                        flat_, dm, 1, c.rms_eps, stream_) != 0 ||
      !Matvec(d.fuse_eh, flat_, cur_) ||
      glm53_add(x_, cur_, x_, dm, stream_) != 0) {
    return fail("fusion");
  }

  // The drafter's layers over the block, as the trunk's run.
  n_ = n;
  bool ok = glm53_hc_init(x_, h_, dm, n_, stream_) == 0;
  for (std::size_t i = 0; ok && i < d.layers.size(); ++i) {
    const LayerWeights& L = d.layers[i];
    ext_cells_ = dfly_cells_[i];
    ext_n_cells_ = dfly_n_[i];
    ext_max_cells_ = stride;
    ok = HcPre(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm, -1,
               "dfly_attn_pre", "dfly_attn_norm") &&
         Mla(L, slot_[d.kv_layers[i]], -1) &&
         glm53_hc_post(out_, h_, post_, comb_, h_, dm, n_, stream_) == 0 &&
         HcPre(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm, -1,
               "dfly_ffn_pre", "dfly_ffn_norm") &&
         Ffn(L, -1) &&
         glm53_hc_post(out_, h_, post_, comb_, h_, dm, n_, stream_) == 0;
  }
  ext_cells_ = nullptr;
  ok = ok && glm53_hc_mean(h_, mean_, dm, n_, stream_) == 0 &&
       glm53_rmsnorm(mean_, F32(d.output_norm), dfly_hid_, dm, n_, c.rms_eps,
                     stream_) == 0;
  if (!ok)
    return fail("layers");

  // Slot 0's latent for the block read: kv_in([hidden_norm(h_0),
  // embed_norm(E(anchor))]).
  n_ = 1;
  if (glm53_concat_norm(dfly_hid_, F32(d.corr_hnorm), dfly_emb_,
                        F32(d.corr_enorm), dfly_cat_, dm, 1, c.rms_eps,
                        stream_) != 0 ||
      !Matvec(d.ac_kv_in, dfly_cat_, kv_) ||
      glm53_rmsnorm(kv_, F32(d.ac_kv_a_norm), dfly_blocks_, c.kv_lora_rank, 1,
                    c.rms_eps, stream_) != 0) {
    return fail("slot 0");
  }

  std::int32_t prev = anchor;
  float cum = 1.0F;
  const float min_p = DflyMinP();
  for (std::uint32_t k = 1; k < n; ++k) {
    std::int32_t best = 0;
    float prob = 0.0F;
    if (!DflyCorrect(k, prev, &best, &prob))
      return fail("correction");
    if (best < 0 || static_cast<std::uint32_t>(best) >= c.n_vocab)
      break;
    out_drafts->push_back(best);
    if (more != nullptr) {
      if (!(*more)(prob))
        break;
    } else {
      cum *= prob;
      if (cum < min_p)
        break;
    }
    prev = best;
  }
  n_ = 1;
  return true;
}

}  // namespace gufo::models::glm53
