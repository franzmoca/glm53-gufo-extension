#include "runtime/glm53_decode.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <string>

#include "glm53_mmq.h"
#include "glm53_ops.h"

namespace gufo::models::glm53 {
namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr std::uint32_t kHc = 4;

}  // namespace

Decoder::~Decoder() {
  for (void* p : owned_)
    (void)hipFree(p);
  if (stream_ != nullptr)
    (void)hipStreamDestroy(stream_);
}

float* Decoder::Alloc(std::size_t floats) {
  void* p = nullptr;
  if (hipMalloc(&p, floats * sizeof(float)) != hipSuccess) {
    failed_ = true;
    return nullptr;
  }
  (void)hipMemset(p, 0, floats * sizeof(float));
  owned_.push_back(p);
  return static_cast<float*>(p);
}

std::unique_ptr<Decoder> Decoder::Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error) {
  std::unique_ptr<Decoder> d(new Decoder(model));
  const Config& c = model.config();
  if (glm53_mmq_init(0) != 0 ||
      hipStreamCreateWithFlags(&d->stream_, hipStreamNonBlocking) !=
          hipSuccess) {
    if (error)
      *error = "glm53: HIP initialization failed";
    return nullptr;
  }
  glm53_pool_set_stream(d->stream_);
  d->max_context_ = max_context;
  const std::size_t dm = c.d_model;
  const std::size_t di = c.kda_d_inner();
  const std::size_t heads = c.n_head;
  const std::size_t lat = c.kv_lora_rank;
  const std::size_t ff = std::max<std::size_t>(
      c.d_ff, static_cast<std::size_t>(c.n_expert_used) * c.d_ff_exp);

  d->slot_.resize(c.n_layer);
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (c.is_mla[il]) {
      d->slot_[il] = static_cast<std::uint32_t>(d->mla_cache_.size());
      d->mla_cache_.push_back(d->Alloc(max_context * lat));
      const std::size_t ih = c.indexer_head_dim;
      d->idx_keys_.push_back(d->Alloc(max_context * ih));
      d->idx_gates_.push_back(d->Alloc(max_context * ih));
      d->idx_pooled_.push_back(
          d->Alloc((max_context / c.indexer_kpool + 1) * ih));
    } else {
      d->slot_[il] = static_cast<std::uint32_t>(d->kda_state_.size());
      d->conv_state_.push_back(d->Alloc(3 * 3 * di));
      d->kda_state_.push_back(
          d->Alloc(heads * c.kda_head_dim * c.kda_head_dim));
    }
  }
  d->x_ = d->Alloc(dm);
  d->h_ = d->Alloc(kHc * dm);
  d->flat_ = d->Alloc(kHc * dm);
  d->mixes_ = d->Alloc(64);
  d->pre_ = d->Alloc(kHc);
  d->post_ = d->Alloc(kHc);
  d->comb_ = d->Alloc(kHc * kHc);
  d->cur_ = d->Alloc(dm);
  d->xn_ = d->Alloc(dm);
  d->out_ = d->Alloc(dm);
  d->q_ = d->Alloc(di);
  d->k_ = d->Alloc(di);
  d->v_ = d->Alloc(di);
  d->qc_ = d->Alloc(di);
  d->kc_ = d->Alloc(di);
  d->vc_ = d->Alloc(di);
  d->lr_ = d->Alloc(c.q_lora_rank);
  d->f_ = d->Alloc(di);
  d->g_ = d->Alloc(di);
  d->g2_ = d->Alloc(di);
  d->beta_ = d->Alloc(heads);
  d->o_ = d->Alloc(di);
  d->gated_ = d->Alloc(di);
  d->qa_ = d->Alloc(static_cast<std::size_t>(heads) * c.mla_head_dim);
  d->qabs_ = d->Alloc(heads * lat);
  d->kv_ = d->Alloc(lat);
  // Attended cells: the top pools plus at most kpool - 1 tail cells.
  d->max_cells_ = c.indexer_top_k + c.indexer_kpool;
  d->scores_ = d->Alloc(heads * d->max_cells_);
  d->ik_ = d->Alloc(c.indexer_head_dim);
  d->iq_ =
      d->Alloc(static_cast<std::size_t>(c.indexer_n_head) * c.indexer_head_dim);
  d->iw_ = d->Alloc(c.indexer_n_head);
  d->pool_scores_ = d->Alloc(max_context / c.indexer_kpool + 1);
  d->cells_ = reinterpret_cast<std::int32_t*>(d->Alloc(d->max_cells_));
  d->n_cells_ = reinterpret_cast<std::uint32_t*>(d->Alloc(1));
  d->lat_ = d->Alloc(heads * lat);
  d->vout_ = d->Alloc(static_cast<std::size_t>(heads) * c.mla_head_dim);
  d->router_ = d->Alloc(c.n_expert);
  d->weights_ = d->Alloc(c.n_expert_used);
  d->ids_ = reinterpret_cast<std::int32_t*>(d->Alloc(c.n_expert_used));
  d->gate_ = d->Alloc(ff);
  d->up_ = d->Alloc(ff);
  d->act_ = d->Alloc(ff);
  d->y_ = d->Alloc(static_cast<std::size_t>(c.n_expert_used) * dm);
  d->shared_ = d->Alloc(dm);
  d->mean_ = d->Alloc(dm);
  d->logits_ = d->Alloc(c.n_vocab);
  d->embed_host_.resize(dm);
  if (d->failed_) {
    if (error)
      *error = "glm53: decoder allocation failed";
    return nullptr;
  }
  return d;
}

void Decoder::Emit(const char* name, int layer, const float* p, std::size_t n) {
  if (!tap_ || failed_)
    return;
  (void)hipStreamSynchronize(stream_);
  tap_(name, layer, p, n);
}

bool Decoder::Matvec(const DeviceTensor& w, const float* x, float* y) {
  const auto K = static_cast<std::uint32_t>(w.dims[0]);
  const auto M = static_cast<std::uint32_t>(w.dims[1]);
  int status = 0;
  if (w.type == kTypeF32 || (w.type == kTypeQ8_0 && K % 256 != 0)) {
    status = glm53_matvec_small(w.type, w.ptr, x, y, M, K, stream_);
  } else {
    status = glm53_mmq_dense_vec_typed(w.type, w.ptr, x, y, static_cast<int>(M),
                                       1, static_cast<int>(K), stream_);
  }
  if (status != 0)
    failed_ = true;
  return status == 0;
}

bool Decoder::HcPre(const DeviceTensor& fn, const DeviceTensor& scale,
                    const DeviceTensor& base, const DeviceTensor& norm, int il,
                    const char* pre_name, const char* norm_name) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  bool ok =
      glm53_rmsnorm(h_, nullptr, flat_, kHc * dm, 1, c.rms_eps, stream_) == 0 &&
      Matvec(fn, flat_, mixes_) &&
      glm53_hc_coeffs(mixes_, static_cast<const float*>(scale.ptr),
                      static_cast<const float*>(base.ptr), pre_, post_, comb_,
                      c.hc_eps, c.hc_sinkhorn_iters, stream_) == 0 &&
      glm53_hc_pre(h_, pre_, cur_, dm, stream_) == 0;
  Emit(pre_name, il, cur_, dm);
  ok = ok && glm53_rmsnorm(cur_, static_cast<const float*>(norm.ptr), xn_, dm,
                           1, c.rms_eps, stream_) == 0;
  Emit(norm_name, il, xn_, dm);
  return ok;
}

bool Decoder::Kda(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t di = c.kda_d_inner();
  float* conv = conv_state_[slot];
  const auto f32 = [](const DeviceTensor& t) {
    return static_cast<const float*>(t.ptr);
  };
  bool ok =
      Matvec(L.attn_q, xn_, q_) && Matvec(L.attn_k, xn_, k_) &&
      Matvec(L.attn_v, xn_, v_) &&
      glm53_conv_step(q_, conv, f32(L.conv_q), qc_, di, stream_) == 0 &&
      glm53_conv_step(k_, conv + 3 * di, f32(L.conv_k), kc_, di, stream_) ==
          0 &&
      glm53_conv_step(v_, conv + 6 * di, f32(L.conv_v), vc_, di, stream_) == 0;
  Emit("kda_q_conv", il, qc_, di);
  Emit("kda_k_conv", il, kc_, di);
  Emit("kda_v_conv", il, vc_, di);
  ok = ok && Matvec(L.ssm_f_a, xn_, lr_) && Matvec(L.ssm_f_b, lr_, f_) &&
       Matvec(L.ssm_beta, xn_, beta_) &&
       glm53_kda_prep(qc_, kc_, f_, f32(L.ssm_dt_b), f32(L.ssm_a), g_, beta_,
                      c.n_head, c.kda_gate_lower_bound, stream_) == 0;
  Emit("kda_g1", il, g_, di);
  Emit("kda_beta", il, beta_, c.n_head);
  ok = ok && glm53_kda_step(kda_state_[slot], qc_, kc_, vc_, g_, beta_, o_,
                            c.n_head, stream_) == 0;
  Emit("kda_scan_out", il, o_, di);
  ok = ok && Matvec(L.ssm_g_a, xn_, lr_) && Matvec(L.ssm_g_b, lr_, g2_) &&
       glm53_kda_out(o_, g2_, f32(L.ssm_norm), gated_, c.n_head, c.rms_eps,
                     stream_) == 0 &&
       Matvec(L.attn_output, gated_, out_);
  Emit("kda_out", il, out_, c.d_model);
  return ok;
}

// Writes the cells this token attends: the top indexer_top_k / kpool
// complete pools by indexer score (every complete pool while they fit),
// then the incomplete last pool. Expects lr_ to hold q_resid.
bool Decoder::Indexer(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t ih = c.indexer_head_dim;
  const std::uint32_t kp = c.indexer_kpool;
  const auto f32 = [](const DeviceTensor& t) {
    return static_cast<const float*>(t.ptr);
  };
  float* keys = idx_keys_[slot];
  float* gates = idx_gates_[slot];
  float* pooled = idx_pooled_[slot];
  bool ok =
      Matvec(L.idx_k, xn_, ik_) &&
      glm53_layernorm(ik_, f32(L.idx_k_norm), f32(L.idx_k_norm_b),
                      keys + static_cast<std::size_t>(pos_) * ih, ih, 1,
                      c.norm_eps, stream_) == 0 &&
      Matvec(L.idx_pool_gate, xn_, gates + static_cast<std::size_t>(pos_) * ih);
  if (ok && (pos_ + 1) % kp == 0) {
    ok = glm53_kpool_pool(keys, gates, f32(L.idx_pool_ape), pooled, pos_ / kp,
                          kp, ih, stream_) == 0;
  }
  const std::uint32_t n_pool = (pos_ + 1) / kp;
  const std::uint32_t top = c.indexer_top_k / kp;
  if (ok && n_pool > top) {
    const float scale =
        1.0F / std::sqrt(static_cast<float>(ih * c.indexer_n_head));
    ok = Matvec(L.idx_q_b, lr_, iq_) && Matvec(L.idx_proj, xn_, iw_) &&
         glm53_kpool_scores(iq_, iw_, pooled, n_pool, c.indexer_n_head, ih,
                            scale, pool_scores_, stream_) == 0;
    Emit("indexer_score", il, pool_scores_, n_pool);
  }
  const std::uint32_t tail_begin =
      c.indexer_select_tail ? n_pool * kp : pos_ + 1;
  ok = ok && glm53_kpool_select(pool_scores_, n_pool, top, kp, tail_begin,
                                pos_ + 1, cells_, n_cells_, stream_) == 0;
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::Mla(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t lat = c.kv_lora_rank;
  const std::uint32_t hd = c.mla_head_dim;
  const auto f32 = [](const DeviceTensor& t) {
    return static_cast<const float*>(t.ptr);
  };
  float* cache = mla_cache_[slot];
  bool ok = Matvec(L.attn_q_a, xn_, lr_) &&
            glm53_rmsnorm(lr_, f32(L.attn_q_a_norm), lr_, c.q_lora_rank, 1,
                          c.rms_eps, stream_) == 0;
  Emit("q_resid", il, lr_, c.q_lora_rank);
  ok = ok && Matvec(L.attn_q_b, lr_, qa_) &&
       Matvec(L.attn_kv_a_mqa, xn_, kv_) &&
       glm53_rmsnorm(kv_, f32(L.attn_kv_a_norm),
                     cache + static_cast<std::size_t>(pos_) * lat, lat, 1,
                     c.rms_eps, stream_) == 0;
  Emit("kv_cmpr", il, cache + static_cast<std::size_t>(pos_) * lat, lat);
  ok = ok &&
       glm53_mmq_grouped_vec_typed(
           L.attn_k_b.type, L.attn_k_b.ptr, qa_, qabs_, static_cast<int>(lat),
           1, static_cast<int>(hd), static_cast<int>(c.n_head), stream_) == 0;
  Emit("q_absorbed", il, qabs_, static_cast<std::size_t>(c.n_head) * lat);
  ok = ok && Indexer(L, slot, il);
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
  ok = ok &&
       glm53_mla_attn(qabs_, cache, cells_, n_cells_, max_cells_, scale,
                      scores_, lat_, c.n_head, stream_) == 0 &&
       glm53_mmq_grouped_vec_typed(
           L.attn_v_b.type, L.attn_v_b.ptr, lat_, vout_, static_cast<int>(hd),
           1, static_cast<int>(lat), static_cast<int>(c.n_head), stream_) == 0;
  Emit("kqv_out", il, vout_, static_cast<std::size_t>(c.n_head) * hd);
  ok = ok && Matvec(L.attn_output, vout_, out_);
  Emit("attn_out", il, out_, c.d_model);
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::Ffn(const LayerWeights& L, int il) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  if (L.is_dense_ffn) {
    const std::uint32_t ff = c.d_ff;
    const bool ok =
        Matvec(L.ffn_gate, xn_, gate_) && Matvec(L.ffn_up, xn_, up_) &&
        glm53_swiglu(gate_, up_, act_, ff, L.clamp_shexp, stream_) == 0 &&
        Matvec(L.ffn_down, act_, out_);
    Emit("ffn_out", il, out_, dm);
    return ok;
  }
  const std::uint32_t k = c.n_expert_used;
  const std::uint32_t fe = c.d_ff_exp;
  bool ok =
      Matvec(L.ffn_gate_inp, xn_, router_) &&
      glm53_moe_route(router_, static_cast<const float*>(L.exp_probs_b.ptr),
                      ids_, weights_, c.n_expert, k,
                      c.expert_weights_norm ? 1 : 0, c.expert_weights_scale,
                      stream_) == 0 &&
      glm53_mmq_moe_vec_typed(
          L.ffn_gate_exps.type, L.ffn_gate_exps.ptr, xn_, ids_, gate_,
          static_cast<int>(fe), static_cast<int>(dm), 1,
          static_cast<int>(c.n_expert), static_cast<int>(k), stream_) == 0 &&
      glm53_mmq_moe_vec_typed(L.ffn_up_exps.type, L.ffn_up_exps.ptr, xn_, ids_,
                              up_, static_cast<int>(fe), static_cast<int>(dm),
                              1, static_cast<int>(c.n_expert),
                              static_cast<int>(k), stream_) == 0 &&
      glm53_swiglu(gate_, up_, act_, k * fe, L.clamp_exp, stream_) == 0 &&
      // Each slot is its own token with one expert: the inputs differ.
      glm53_mmq_moe_vec_typed(L.ffn_down_exps.type, L.ffn_down_exps.ptr, act_,
                              ids_, y_, static_cast<int>(dm),
                              static_cast<int>(fe), static_cast<int>(k),
                              static_cast<int>(c.n_expert), 1, stream_) == 0 &&
      glm53_moe_combine(y_, weights_, nullptr, out_, k, dm, stream_) == 0;
  Emit("ffn_moe_out", il, out_, dm);
  ok = ok && Matvec(L.ffn_gate_shexp, xn_, gate_) &&
       Matvec(L.ffn_up_shexp, xn_, up_) &&
       glm53_swiglu(gate_, up_, act_, c.d_ff_shexp, L.clamp_shexp, stream_) ==
           0 &&
       Matvec(L.ffn_down_shexp, act_, shared_);
  Emit("ffn_shexp", il, shared_, dm);
  ok =
      ok && glm53_moe_combine(y_, weights_, shared_, out_, k, dm, stream_) == 0;
  Emit("ffn_out", il, out_, dm);
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::Step(std::int32_t token, std::string* error) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  if (pos_ >= max_context_) {
    if (error)
      *error = "glm53: context full";
    return false;
  }
  model_.Embed(token, embed_host_.data());
  bool ok = hipMemcpyAsync(x_, embed_host_.data(), dm * sizeof(float),
                           hipMemcpyHostToDevice, stream_) == hipSuccess &&
            glm53_hc_init(x_, h_, dm, stream_) == 0;
  Emit("inp_embd", -1, x_, dm);
  for (std::uint32_t il = 0; ok && il < c.n_layer; ++il) {
    const LayerWeights& L = model_.layers()[il];
    const int li = static_cast<int>(il);
    ok = HcPre(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm, li,
               "hc_attn_pre", "attn_norm") &&
         (L.is_mla ? Mla(L, slot_[il], li) : Kda(L, slot_[il], li)) &&
         glm53_hc_post(out_, h_, post_, comb_, h_, dm, stream_) == 0;
    Emit("hc_attn_post", li, h_, kHc * dm);
    ok = ok &&
         HcPre(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm, li,
               "hc_ffn_pre", "ffn_norm") &&
         Ffn(L, li) &&
         glm53_hc_post(out_, h_, post_, comb_, h_, dm, stream_) == 0;
    Emit("l_out", li, h_, kHc * dm);
  }
  ok = ok && glm53_hc_mean(h_, mean_, dm, stream_) == 0;
  Emit("hc_head", -1, mean_, dm);
  ok = ok &&
       glm53_rmsnorm(mean_, static_cast<const float*>(model_.output_norm().ptr),
                     xn_, dm, 1, c.rms_eps, stream_) == 0;
  Emit("result_norm", -1, xn_, dm);
  ok = ok && Matvec(model_.output(), xn_, logits_);
  Emit("result_output", -1, logits_, c.n_vocab);
  ok = ok && !failed_ && hipStreamSynchronize(stream_) == hipSuccess;
  if (!ok) {
    if (error)
      *error = "glm53: decode step failed";
    return false;
  }
  ++pos_;
  return true;
}

bool Decoder::Logits(std::vector<float>* out, std::string* error) const {
  out->resize(model_.config().n_vocab);
  if (hipMemcpy(out->data(), logits_, out->size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error)
      *error = "glm53: logits copy failed";
    return false;
  }
  return true;
}

}  // namespace gufo::models::glm53
