#include "runtime/glm53_decode.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <gufo/ext/component_cache_resources.hpp>
#include <string>
#include <string_view>

#include "glm53_dense_f16.h"
#include "glm53_gemv.h"
#include "glm53_kda_wmma.h"
#include "glm53_mla_wmma.h"
#include "glm53_mmq.h"
#include "glm53_ops.h"
#include "glm53_routed_f16.h"

namespace gufo::models::glm53 {
namespace {

constexpr int kTypeF32 = 0;
constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6_K = 14;
constexpr int kTypeBF16 = 30;
constexpr std::uint32_t kHc = 4;
constexpr std::uint32_t kMixes = (2 + kHc) * kHc;

const float* F32(const DeviceTensor& t) {
  return static_cast<const float*>(t.ptr);
}

// A layer's routed experts and experts per token (the drafter's differ).
std::uint32_t NExpert(const LayerWeights& L, const Config& c) {
  return L.n_expert != 0 ? L.n_expert : c.n_expert;
}
std::uint32_t NUsed(const LayerWeights& L, const Config& c) {
  return L.n_expert_used != 0 ? L.n_expert_used : c.n_expert_used;
}

// Two-stage piece readiness: with a Gufo store that has it, Prepare returns
// once the first `eager_pieces` pieces are in VRAM and WaitDeferred waits for
// the rest before kernels read them. Upstream's store reads every piece
// before Prepare returns, so both reduce to the plain calls there.
bool StorePrepare(expert_stream::Store& store, std::uint32_t layer,
                  const std::int32_t* routes, std::uint32_t n_tokens,
                  const void** tables,
                  bool (*overlap)(void*, const expert_stream::Overlap*),
                  void* overlap_context, hipStream_t stream,
                  std::uint32_t eager_pieces) {
#ifdef GUFO_EXPERT_STORE_EAGER_PIECES
  return store.Prepare(layer, routes, n_tokens, tables, overlap,
                       overlap_context, nullptr, stream, eager_pieces);
#else
  (void)eager_pieces;
  return store.Prepare(layer, routes, n_tokens, tables, overlap,
                       overlap_context, nullptr, stream);
#endif
}
bool StoreWaitDeferred(expert_stream::Store* store, hipStream_t stream) {
#ifdef GUFO_EXPERT_STORE_EAGER_PIECES
  return store == nullptr || store->WaitDeferred(stream);
#else
  (void)store;
  (void)stream;
  return true;
#endif
}

bool AllocPinned(void** p, std::size_t bytes, unsigned flags,
                 gufo::hip::BufferSink* counting) {
  if (counting != nullptr) {
    const bool ok = counting->Pinned(p, bytes, "glm53", flags);
    *p = nullptr;
    return ok;
  }
  return hipHostMalloc(p, bytes, flags) == hipSuccess;
}

bool SideStreamEnabled() {
  return std::getenv("GLM53_NO_SIDE_STREAM") == nullptr;
}

void CountStreams(gufo::hip::BufferSink& counting) {
  void* unused = nullptr;
  const int streams = SideStreamEnabled() ? 2 : 1;
  for (int i = 0; i < streams; ++i)
    (void)counting.Loose(&unused, gufo::hip::kTransferStreamBytes, "glm53");
}

}  // namespace

DecoderScratch::~DecoderScratch() {
  for (void* p : owned)
    (void)hipFree(p);
  for (void* p : owned_host)
    (void)hipHostFree(p);
}

// Counting returns null, so no allocation may depend on an earlier buffer.
float* DecoderScratch::Alloc(std::size_t floats) {
  if (counting != nullptr) {
    (void)counting->Take<float>(floats);
    return nullptr;
  }
  void* p = nullptr;
  if (hipMalloc(&p, floats * sizeof(float)) != hipSuccess) {
    failed = true;
    return nullptr;
  }
  (void)hipMemset(p, 0, floats * sizeof(float));
  owned.push_back(p);
  return static_cast<float*>(p);
}

std::shared_ptr<DecoderScratch> DecoderScratch::Create(
    const Model& model, std::uint32_t max_context, std::uint32_t chunk,
    std::string* error, bool enable_verify, std::uint32_t slice,
    gufo::hip::BufferSink* counting) {
  auto s = std::make_shared<DecoderScratch>();
  s->counting = counting;
  const Config& c = model.config();
  s->max_chunk = std::max<std::uint32_t>(chunk, 1);
  s->slice = slice == 0 ? s->max_chunk : std::min(slice, s->max_chunk);
  // T: rows a whole pass keeps (residual streams, FFN input, routes);
  // S: rows of the per-slice attention and FFN workspaces.
  const std::size_t T = s->max_chunk;
  const std::size_t S = s->slice;
  const std::size_t dm = c.d_model;
  const std::size_t di = c.kda_d_inner();
  const std::size_t heads = c.n_head;
  const std::size_t lat = c.kv_lora_rank;
  const std::size_t ih = c.indexer_head_dim;
  const std::size_t ff = std::max<std::size_t>(
      c.d_ff, static_cast<std::size_t>(c.n_expert_used) * c.d_ff_exp);
  const std::size_t max_pools = max_context / c.indexer_kpool + 1;
  const char* routed_env = std::getenv("GLM53_ROUTED_PASS");
  const bool routed_pass =
      S < T && routed_env != nullptr && std::string_view(routed_env) == "1";
  const std::size_t R = routed_pass ? T : S;
  s->routed_rows = static_cast<std::uint32_t>(R);

  s->x = s->Alloc(T * dm);
  s->h = s->Alloc(T * kHc * dm);
  s->flat = s->Alloc(T * kHc * dm);
  s->mixes = s->Alloc(T * kMixes);
  s->pre = s->Alloc(T * kHc);
  s->post = s->Alloc(T * kHc);
  s->comb = s->Alloc(T * kHc * kHc);
  s->cur = s->Alloc(S * dm);
  s->xn = s->Alloc(T * dm);
  s->out = s->Alloc(S * dm);
  s->lr = s->Alloc(S * std::max<std::size_t>(c.q_lora_rank, 128));
  // Attended cells per query: top pools + at most kpool - 1 tail cells.
  // scores holds either exact FP32 scores or split-K WMMA partial buffers.
  s->max_cells = c.indexer_top_k + c.indexer_kpool;
  const std::size_t scores_floats = std::max<std::size_t>(
      static_cast<std::size_t>(kVerifyMax) * heads * s->max_cells,
      static_cast<std::size_t>(
          glm53_mla_attn_wmma_splitk_scratch_floats(kVerifyMax, 16)));
  s->scores = s->Alloc(scores_floats);
  s->pool_stride = static_cast<std::uint32_t>(max_pools);
  s->router = s->Alloc(T * c.n_expert);
  s->weights = s->Alloc(T * c.n_expert_used);
  const std::size_t ids_bytes = T * c.n_expert_used * sizeof(std::int32_t);
  void* ids_host = nullptr;
  if (model.streams_experts() &&
      AllocPinned(&ids_host, ids_bytes, hipHostMallocCoherent, counting)) {
    if (ids_host != nullptr) {
      std::memset(ids_host, 0, ids_bytes);
      s->owned_host.push_back(ids_host);
      s->ids = static_cast<std::int32_t*>(ids_host);
    }
  } else {
    s->ids = reinterpret_cast<std::int32_t*>(s->Alloc(T * c.n_expert_used));
  }
  // Attention (KDA or MLA) and FFN never run concurrently, so their large
  // per-slice workspaces share one arena (saves ~640 MiB at S=2048).
  {
    struct Part {
      void** dst;
      std::size_t floats;
    };
    const std::size_t kda_wmma =
        S > 1 ? (glm53_kda_wmma_scratch_bytes(static_cast<std::uint32_t>(heads),
                                              static_cast<std::uint32_t>(S)) +
                 sizeof(float) - 1) /
                    sizeof(float)
              : 0;
    void* kda_wmma_ptr = nullptr;
    const std::vector<Part> kda = {
        {reinterpret_cast<void**>(&s->q), S * di},
        {reinterpret_cast<void**>(&s->k), S * di},
        {reinterpret_cast<void**>(&s->v), S * di},
        {reinterpret_cast<void**>(&s->qc), S * di},
        {reinterpret_cast<void**>(&s->kc), S * di},
        {reinterpret_cast<void**>(&s->vc), S * di},
        {reinterpret_cast<void**>(&s->f), S * di},
        {reinterpret_cast<void**>(&s->g2), S * di},
        {reinterpret_cast<void**>(&s->beta), S * heads},
        {&kda_wmma_ptr, kda_wmma},
    };
    const std::size_t mla_buf =
        S * heads * std::max<std::size_t>(lat, c.mla_head_dim);
    const std::vector<Part> mla = {
        {reinterpret_cast<void**>(&s->qabs), mla_buf},
        {reinterpret_cast<void**>(&s->kv), S * lat},
        {reinterpret_cast<void**>(&s->ik), S * ih},
        {reinterpret_cast<void**>(&s->iq), S * c.indexer_n_head * ih},
        {reinterpret_cast<void**>(&s->iw), S * c.indexer_n_head},
        {reinterpret_cast<void**>(&s->pool_scores), S * max_pools},
        {reinterpret_cast<void**>(&s->cells), S * s->max_cells},
        {reinterpret_cast<void**>(&s->n_cells), S},
        {reinterpret_cast<void**>(&s->lat), mla_buf},
    };
    const std::vector<Part> ffn = {
        {reinterpret_cast<void**>(&s->gate), S * ff},
        {reinterpret_cast<void**>(&s->up), S * ff},
        {reinterpret_cast<void**>(&s->y),
         routed_pass ? 0 : S * c.n_expert_used * dm},
    };
    constexpr std::size_t kAlign = 64;  // floats: 256-byte parts
    const auto span = [&](const std::vector<Part>& parts) {
      std::size_t total = 0;
      for (const Part& part : parts)
        total += (part.floats + kAlign - 1) / kAlign * kAlign;
      return total;
    };
    float* arena = s->Alloc(std::max({span(kda), span(mla), span(ffn)}));
    for (const auto* parts : {&kda, &mla, &ffn}) {
      std::size_t at = 0;
      for (const Part& part : *parts) {
        *part.dst = part.floats != 0 && arena != nullptr ? arena + at : nullptr;
        at += (part.floats + kAlign - 1) / kAlign * kAlign;
      }
    }
    // q/k/v are dead after conv_qkv, before g/o/gated are written (-192 MiB);
    // qa is dead before lat is written and qabs is dead before vout is written
    // (-256 MiB); swiglu writes act in-place over gate (-128 MiB).
    s->g = s->q;
    s->o = s->k;
    s->gated = s->v;
    s->qa = s->lat;
    s->vout = s->qabs;
    s->act = s->gate;
    s->kda_scratch = kda_wmma_ptr;
  }
  if (routed_pass)
    s->y = s->Alloc(R * c.n_expert_used * dm);
  s->sh_act = s->Alloc(static_cast<std::size_t>(kVerifyMax) * c.d_ff_shexp);
  s->shared = s->Alloc(S * dm);
  s->mean = s->Alloc(T * dm);
  s->logits = s->Alloc(c.n_vocab);
  s->logits_rows_cap = 1;
  // FP16 buffers sized in uint16_t (2 elements per float).
  const std::size_t slots = R * c.n_expert_used;
  s->x_half = reinterpret_cast<std::uint16_t*>(s->Alloc((T * dm + 1) / 2));
  const std::size_t mid_halves =
      std::max<std::size_t>(slots * c.d_ff_exp, S * c.q_lora_rank);
  s->mid_half =
      reinterpret_cast<std::uint16_t*>(s->Alloc((mid_halves + 1) / 2));
  s->plan_rows = reinterpret_cast<std::int32_t*>(s->Alloc(slots));
  s->plan_bounds = reinterpret_cast<std::int32_t*>(s->Alloc(c.n_expert + 1));
  s->plan_tiles =
      reinterpret_cast<std::int32_t*>(s->Alloc(slots / 64 + c.n_expert));
  const std::size_t verify_slots =
      static_cast<std::size_t>(kVerifyMax) * c.n_expert_used;
  s->expert_plan = reinterpret_cast<std::int32_t*>(
      s->Alloc(GLM53_EXPERT_PLAN_INTS(verify_slots)));
  s->ones = s->Alloc(slots);
  if (s->ones != nullptr) {
    const std::vector<float> ones(slots, 1.0F);
    (void)hipMemcpy(s->ones, ones.data(), slots * sizeof(float),
                    hipMemcpyHostToDevice);
  }
  if (enable_verify) {
    const std::size_t kda_one_floats =
        static_cast<std::size_t>(heads) * c.kda_head_dim * c.kda_head_dim;
    const std::size_t conv_snap_floats =
        static_cast<std::size_t>(kVerifyMax - 1) * 3 * 3 * di;
    for (std::uint32_t il = 0; il < c.n_layer; ++il) {
      if (!c.is_mla[il]) {
        std::array<float*, kVerifyMax - 1> slots{};
        for (std::uint32_t j = 0; j < kVerifyMax - 1; ++j)
          slots[j] = s->Alloc(kda_one_floats);
        s->kda_state_snaps.push_back(slots);
        s->conv_state_snaps.push_back(s->Alloc(conv_snap_floats));
      }
    }
    s->mtp_h = s->Alloc(T * dm);
    s->verify_h = s->Alloc(kVerifyMax * dm);
    s->verify_logits =
        s->Alloc(static_cast<std::size_t>(kVerifyMax) * c.n_vocab);
    // Draft screening head (E43): GLM53_DRAFT_SCREEN=0 drafts from the full
    // head.
    const char* screen_env = std::getenv("GLM53_DRAFT_SCREEN");
    const DeviceTensor& head = model.output();
    const bool screens = head.type == kTypeQ8_0 ||
                         (head.type == kTypeQ6_K && model.dflash() == nullptr);
    s->screens_drafts =
        (model.has_mtp() || model.dflash() != nullptr) && screens &&
        c.d_model % 64 == 0 &&
        (screen_env == nullptr || std::string_view(screen_env) != "0");
    if (s->screens_drafts) {
      const std::uint64_t bytes = glm53_screen_bytes(c.n_vocab, c.d_model);
      s->screen_head = s->Alloc(bytes / sizeof(float) + 1);
      if (s->screen_head != nullptr &&
          (glm53_screen_quantize(head.type, head.ptr, s->screen_head, c.n_vocab,
                                 c.d_model, nullptr) != 0 ||
           hipStreamSynchronize(nullptr) != hipSuccess)) {
        s->failed = true;
      }
    }
  }
  if (s->failed) {
    if (error)
      *error = "glm53: scratch allocation failed";
    return nullptr;
  }
  return s;
}

Decoder::~Decoder() {
  if (pred_pinned_ != nullptr) {
    // The store's thread may still read the pinned ids and wait on events.
    model_.expert_store()->PredictFlush();
    (void)hipHostFree(pred_pinned_);
  }
  for (hipEvent_t event : pred_events_)
    (void)hipEventDestroy(event);
  for (hipEvent_t event : pred_slice_events_)
    if (event != nullptr)
      (void)hipEventDestroy(event);
  if (decode_graph_exec_ != nullptr)
    (void)hipGraphExecDestroy(decode_graph_exec_);
  for (void* p : owned_)
    (void)hipFree(p);
  if (ev_norm_ != nullptr)
    (void)hipEventDestroy(ev_norm_);
  if (ev_shexp_ != nullptr)
    (void)hipEventDestroy(ev_shexp_);
  if (side_stream_ != nullptr)
    (void)hipStreamDestroy(side_stream_);
  if (stream_ != nullptr)
    (void)hipStreamDestroy(stream_);
}

float* Decoder::Alloc(std::size_t floats) {
  if (counting_ != nullptr) {
    (void)counting_->Take<float>(floats);
    return nullptr;
  }
  void* p = nullptr;
  if (hipMalloc(&p, floats * sizeof(float)) != hipSuccess) {
    failed_ = true;
    return nullptr;
  }
  (void)hipMemset(p, 0, floats * sizeof(float));
  owned_.push_back(p);
  return static_cast<float*>(p);
}

bool Decoder::OpenStreams(std::string* error) {
  if (glm53_mmq_init(0) != 0 ||
      hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking) != hipSuccess) {
    if (error)
      *error = "glm53: HIP initialization failed";
    return false;
  }
  (void)glm53_ops_init();
  glm53_pool_set_stream(stream_);
  if (SideStreamEnabled()) {
    if (hipStreamCreateWithFlags(&side_stream_, hipStreamNonBlocking) ==
            hipSuccess &&
        hipEventCreateWithFlags(&ev_norm_, hipEventDisableTiming) ==
            hipSuccess &&
        hipEventCreateWithFlags(&ev_shexp_, hipEventDisableTiming) ==
            hipSuccess) {
      // Ready for shared-expert overlap.
    } else {
      if (ev_norm_ != nullptr)
        (void)hipEventDestroy(ev_norm_);
      if (ev_shexp_ != nullptr)
        (void)hipEventDestroy(ev_shexp_);
      if (side_stream_ != nullptr)
        (void)hipStreamDestroy(side_stream_);
      ev_norm_ = nullptr;
      ev_shexp_ = nullptr;
      side_stream_ = nullptr;
    }
  }
  return true;
}

std::unique_ptr<Decoder> Decoder::Create(
    const Model& model, std::uint32_t max_context, std::string* error,
    std::uint32_t max_chunk, std::shared_ptr<DecoderScratch> shared_scratch,
    bool enable_mtp, std::uint32_t slice, gufo::hip::BufferSink* counting) {
  std::unique_ptr<Decoder> d(new Decoder(model));
  d->counting_ = counting;
  const Config& c = model.config();
  if (counting != nullptr)
    CountStreams(*counting);
  else if (!d->OpenStreams(error))
    return nullptr;
  d->max_context_ = max_context;
  d->max_chunk_ = std::max<std::uint32_t>(max_chunk, 1);
  d->mtp_enabled_ = enable_mtp && model.has_mtp();
  d->dfly_ = enable_mtp ? model.dfly() : nullptr;
  d->dflash_ = enable_mtp ? model.dflash() : nullptr;
  d->spec_enabled_ =
      d->mtp_enabled_ || d->dfly_ != nullptr || d->dflash_ != nullptr;
  if (const char* env = std::getenv("GLM53_DRAFT_MIN_P")) {
    d->draft_min_p_ = std::strtof(env, nullptr);
  }
  if (const char* env = std::getenv("GLM53_NO_GRAPH")) {
    d->use_graph_ = (env[0] == '0' && env[1] == '\0');
  }
  // Streamed experts are prepared on the host between layers, which a
  // captured graph cannot do.
  if (model.streams_experts())
    d->use_graph_ = false;
  if (model.streams_experts() && !model.traces_experts() &&
      std::getenv("GLM53_NO_PREDICT") == nullptr) {
    const std::size_t rows =
        static_cast<std::size_t>(d->max_chunk_) * c.n_expert_used;
    const std::uint32_t layers = c.n_layer - c.leading_dense;
    d->pred_ids_ = reinterpret_cast<std::int32_t*>(d->Alloc(rows));
    d->pred_w_ = d->Alloc(rows);
    const bool pinned = AllocPinned(reinterpret_cast<void**>(&d->pred_pinned_),
                                    layers * rows * sizeof(std::int32_t),
                                    hipHostMallocDefault, counting);
    bool ok = pinned && d->pred_ids_ != nullptr && d->pred_w_ != nullptr;
    for (std::uint32_t l = 0; ok && l < layers; ++l) {
      hipEvent_t event = nullptr;
      ok = hipEventCreateWithFlags(&event, hipEventDisableTiming) == hipSuccess;
      if (ok)
        d->pred_events_.push_back(event);
    }
    for (std::size_t s = 0; ok && s < kPredSliceSlots; ++s) {
      ok = hipEventCreateWithFlags(&d->pred_slice_events_[s],
                                   hipEventDisableTiming) == hipSuccess;
    }
    d->predict_ = ok;  // without its buffers the cache only reads on demand
  }
  d->d_pos_ = reinterpret_cast<std::uint32_t*>(d->Alloc(1));
  if (shared_scratch) {
    d->scratch_ = std::move(shared_scratch);
  } else {
    d->scratch_ =
        DecoderScratch::Create(model, max_context, d->max_chunk_, error,
                               d->spec_enabled_, slice, counting);
    if (!d->scratch_)
      return nullptr;
  }
  const std::size_t T = d->max_chunk_;
  const std::size_t dm = c.d_model;
  const std::size_t di = c.kda_d_inner();
  const std::size_t heads = c.n_head;
  const std::size_t lat = c.kv_lora_rank;
  const std::size_t ih = c.indexer_head_dim;
  const std::size_t max_pools = max_context / c.indexer_kpool + 1;

  const bool need_fp32_mla = c.n_head != 64;
  d->slot_.resize(c.n_layer);
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (c.is_mla[il]) {
      d->slot_[il] = static_cast<std::uint32_t>(d->mla_cache_.size());
      d->mla_cache_.push_back(need_fp32_mla ? d->Alloc(max_context * lat)
                                            : nullptr);
      d->mla_cache_f16_.push_back(reinterpret_cast<std::uint16_t*>(
          d->Alloc((max_context * lat + 1) / 2)));
      d->idx_keys_.push_back(reinterpret_cast<std::uint16_t*>(
          d->Alloc((max_context * ih + 1) / 2)));
      d->idx_gates_.push_back(reinterpret_cast<std::uint16_t*>(
          d->Alloc((max_context * ih + 1) / 2)));
      d->idx_pooled_.push_back(d->Alloc(max_pools * ih));
    } else {
      d->slot_[il] = static_cast<std::uint32_t>(d->kda_state_.size());
      d->conv_state_.push_back(d->Alloc(3 * 3 * di));
      d->kda_state_.push_back(
          d->Alloc(heads * c.kda_head_dim * c.kda_head_dim));
    }
  }
  if (d->mtp_enabled_) {
    d->mtp_slot_ = static_cast<std::uint32_t>(d->mla_cache_.size());
    d->mla_cache_.push_back(need_fp32_mla ? d->Alloc(max_context * lat)
                                          : nullptr);
    d->mla_cache_f16_.push_back(reinterpret_cast<std::uint16_t*>(
        d->Alloc((max_context * lat + 1) / 2)));
    d->idx_keys_.push_back(
        reinterpret_cast<std::uint16_t*>(d->Alloc((max_context * ih + 1) / 2)));
    d->idx_gates_.push_back(
        reinterpret_cast<std::uint16_t*>(d->Alloc((max_context * ih + 1) / 2)));
    d->idx_pooled_.push_back(d->Alloc(max_pools * ih));
  }
  if (d->spec_enabled_) {
    d->pending_h_ = d->Alloc(dm);
    d->argmax_scratch_ = d->Alloc(512);
    d->argmax_idx_ = reinterpret_cast<std::int32_t*>(d->Alloc(1));
    d->argmax_prob_ = d->Alloc(1);
    d->screen_idx_ =
        reinterpret_cast<std::int32_t*>(d->Alloc(glm53_screen_top()));
    d->screen_val_ = d->Alloc(glm53_screen_top());
    const std::size_t nkda = d->kda_state_.size();
    if (nkda > 0 && d->scratch_->kda_state_snaps.size() == nkda &&
        d->scratch_->conv_state_snaps.size() == nkda) {
      const std::size_t ptr_floats =
          (nkda * sizeof(void*) + sizeof(float) - 1) / sizeof(float);
      d->conv_dst_ptrs_ = reinterpret_cast<float**>(d->Alloc(ptr_floats));
      d->conv_src_ptrs_ = reinterpret_cast<const float**>(d->Alloc(ptr_floats));
      if (d->conv_dst_ptrs_ && d->conv_src_ptrs_) {
        std::vector<const float*> csrc(d->scratch_->conv_state_snaps.begin(),
                                       d->scratch_->conv_state_snaps.end());
        (void)hipMemcpy(d->conv_dst_ptrs_, d->conv_state_.data(),
                        nkda * sizeof(void*), hipMemcpyHostToDevice);
        (void)hipMemcpy(d->conv_src_ptrs_, csrc.data(), nkda * sizeof(void*),
                        hipMemcpyHostToDevice);
      }
    }
  }
  DecoderScratch& s = *d->scratch_;
  // A pass longer than the workspaces must be sliced, and a slice must hold
  // a verify batch.
  d->slice_ = std::min(s.slice, d->max_chunk_);
  if (d->slice_ < std::min(d->max_chunk_, kVerifyMax)) {
    if (error)
      *error = "glm53: decoder slice smaller than a verify batch";
    return nullptr;
  }
  d->x_ = s.x;
  d->h_ = s.h;
  d->flat_ = s.flat;
  d->mixes_ = s.mixes;
  d->pre_ = s.pre;
  d->post_ = s.post;
  d->comb_ = s.comb;
  d->cur_ = s.cur;
  d->xn_ = s.xn;
  d->out_ = s.out;
  d->q_ = s.q;
  d->k_ = s.k;
  d->v_ = s.v;
  d->qc_ = s.qc;
  d->kc_ = s.kc;
  d->vc_ = s.vc;
  d->lr_ = s.lr;
  d->f_ = s.f;
  d->g_ = s.g;
  d->g2_ = s.g2;
  d->beta_ = s.beta;
  d->o_ = s.o;
  d->gated_ = s.gated;
  d->kda_scratch_ = s.kda_scratch;
  d->qa_ = s.qa;
  d->qabs_ = s.qabs;
  d->kv_ = s.kv;
  d->max_cells_ = s.max_cells;
  d->scores_ = s.scores;
  d->ik_ = s.ik;
  d->iq_ = s.iq;
  d->iw_ = s.iw;
  d->pool_stride_ = s.pool_stride;
  d->pool_scores_ = s.pool_scores;
  d->cells_ = s.cells;
  d->n_cells_ = s.n_cells;
  d->lat_ = s.lat;
  d->vout_ = s.vout;
  d->router_ = s.router;
  d->weights_ = s.weights;
  d->ids_ = s.ids;
  d->gate_ = s.gate;
  d->up_ = s.up;
  d->act_ = s.act;
  d->sh_act_ = s.sh_act;
  d->y_ = s.y;
  d->shared_ = s.shared;
  d->mean_ = s.mean;
  d->logits_ = s.logits;
  d->x_half_ = s.x_half;
  d->mid_half_ = s.mid_half;
  d->plan_rows_ = s.plan_rows;
  d->plan_bounds_ = s.plan_bounds;
  d->plan_tiles_ = s.plan_tiles;
  d->expert_plan_ = s.expert_plan;
  d->ones_ = s.ones;
  if (counting == nullptr)
    d->embed_host_.resize(T * dm);
  if (d->dfly_ != nullptr && !d->AllocDfly()) {
    if (error)
      *error = "glm53: DFly2 drafter allocation failed";
    return nullptr;
  }
  if (d->dflash_ != nullptr && !d->AllocDflash()) {
    if (error)
      *error = "glm53: DFlash2 drafter allocation failed";
    return nullptr;
  }
  if (d->failed_) {
    if (error)
      *error = "glm53: decoder allocation failed";
    return nullptr;
  }
  return d;
}

void Decoder::Emit(const char* name, int layer, const float* p,
                   std::size_t per_token) {
  if (!tap_ || failed_)
    return;
  (void)hipStreamSynchronize(stream_);
  tap_(name, layer, p, per_token * n_);
}

// Chunks of Q8_0, Q5_K, Q6_K (K % 256 == 0) and BF16 (K % 128 == 0) run on the
// FP16 matrix cores (FP16 activations, more precise than MMQ's 8-bit ones).
static bool DenseF16(int type, std::uint32_t M, std::uint32_t K) {
  return M > 0 && K > 0 &&
         (((type == 8 || type == 13 || type == 14) && K % 256 == 0) ||
          (type == kTypeBF16 && K % 128 == 0));
}

static bool HcFnAcceptsHalf(const DeviceTensor& fn) {
  const auto M = static_cast<std::uint32_t>(fn.dims[1]);
  const auto K = static_cast<std::uint32_t>(fn.dims[0]);
  return DenseF16(fn.type, M, K) ||
         (fn.type == kTypeF32 && M > 0 && M <= 32 && K % 16 == 0);
}

static bool DenseF16Pair(const DeviceTensor& a, const DeviceTensor& b,
                         std::uint32_t K) {
  return a.type == b.type && (a.type == 8 || a.type == 13 || a.type == 14) &&
         a.dims[1] % 256 == 0 && b.dims[1] % 256 == 0 && K % 256 == 0;
}

static bool GemvDenseType(int type) {
  return type == 8 || type == 12 || type == 13 || type == 14;
}

static bool GemvExpertType(int type) {
  return type == 2 || type == 10 || type == 11 || type == 12 || type == 14 ||
         type == 16 || type == 17 || type == 18 || type == 19 || type == 21 ||
         type == 22 || type == 23 || type == 29;
}

// y [n_][M] = x [n_][K] W^T.
bool Decoder::Matvec(const DeviceTensor& w, const float* x, float* y) {
  const auto K = static_cast<std::uint32_t>(w.dims[0]);
  const auto M = static_cast<std::uint32_t>(w.dims[1]);
  int status = 0;
  if (w.type == kTypeF32 || w.type == kTypeBF16 ||
      (w.type == kTypeQ8_0 && K % 256 != 0)) {
    if ((w.type == kTypeQ8_0 || w.type == kTypeBF16) && n_ > kVerifyMax &&
        K > 0 && K % 128 == 0 && M > 0) {
      status = glm53_dense_f16(w.type, w.ptr, x, y, M, n_, K, 1, 0, stream_);
    } else {
      status = glm53_matvec_small(w.type, w.ptr, x, y, M, K, n_, stream_);
    }
  } else if (n_ <= kVerifyMax && GemvDenseType(w.type) && K % 256 == 0) {
    status = glm53_gemv(w.type, w.ptr, x, y, M, K, 0, 0, n_, K, M, stream_);
  } else if (n_ <= kVerifyMax) {
    status = glm53_mmq_dense_vec_typed(w.type, w.ptr, x, y, static_cast<int>(M),
                                       static_cast<int>(n_),
                                       static_cast<int>(K), stream_);
  } else if (DenseF16(w.type, M, K)) {
    status = glm53_dense_f16(w.type, w.ptr, x, y, M, n_, K, 1, 0, stream_);
  } else {
    status = glm53_mmq_dense_typed(w.type, w.ptr, x, y, static_cast<int>(M),
                                   static_cast<int>(n_), static_cast<int>(K),
                                   stream_);
  }
  if (status != 0)
    failed_ = true;
  return status == 0;
}

bool Decoder::MatvecHalf(const DeviceTensor& w, const std::uint16_t* xh,
                         const float* xf, float* y) {
  const auto K = static_cast<std::uint32_t>(w.dims[0]);
  const auto M = static_cast<std::uint32_t>(w.dims[1]);
  if (n_ > kVerifyMax && DenseF16(w.type, M, K)) {
    const int status = glm53_dense_f16(w.type, w.ptr, xh, y, M, n_, K, 1,
                                       GLM53_DENSE_X_HALF, stream_);
    if (status != 0)
      failed_ = true;
    return status == 0;
  }
  if (n_ > kVerifyMax && w.type == kTypeF32 && M > 0 && M <= 32 &&
      K % 16 == 0) {
    const int status =
        glm53_gemm_f32_narrow(F32(w), xh, y, M, K, n_, 1, stream_);
    if (status != 0)
      failed_ = true;
    return status == 0;
  }
  return Matvec(w, xf, y);
}

// Batched routed launches size their grid for the largest real expert
// bucket and pick the column tile from the bucket sizes, instead of assuming
// any expert may receive the whole chunk. The row bound leaves results
// unchanged; the tile width changes the routed sums in the last ulp.
bool Decoder::BoundRoutedGrid() {
  if (n_ == 1)
    return true;
  const Config& c = model_.config();
  const std::size_t count = static_cast<std::size_t>(n_) * c.n_expert_used;
  ids_host_.resize(count);
  if (hipMemcpyAsync(ids_host_.data(), ids_, count * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipStreamSynchronize(stream_) != hipSuccess) {
    failed_ = true;
    return false;
  }
  expert_rows_.assign(c.n_expert, 0);
  for (const std::int32_t id : ids_host_) {
    if (id >= 0 && static_cast<std::uint32_t>(id) < c.n_expert) {
      ++expert_rows_[static_cast<std::size_t>(id)];
    }
  }
  const unsigned max_rows =
      *std::max_element(expert_rows_.begin(), expert_rows_.end());
  glm53_mmq_set_routed_max_expert_rows(static_cast<int>(max_rows));
  glm53_mmq_set_routed_tile_cols(glm53_mmq_routed_tile_cols_for_counts(
      expert_rows_.data(), static_cast<int>(c.n_expert)));
  return true;
}

// Whether a chunk's routed gate/up projections run on the FP16 matrix cores.
bool Decoder::RoutedF16Pair(const LayerWeights& L) const {
  return model_.config().d_model % 256 == 0 &&
         ((L.ffn_gate_exps.type == L.ffn_up_exps.type &&
           glm53_routed_f16_pair_type(L.ffn_gate_exps.type)) ||
          (glm53_routed_f16_single_type(L.ffn_gate_exps.type) &&
           glm53_routed_f16_single_type(L.ffn_up_exps.type)));
}

bool Decoder::RoutedF16SkipsSliceBuffers(const LayerWeights& L) const {
  return RoutedF16Pair(L) && L.ffn_gate_exps.type == L.ffn_up_exps.type &&
         glm53_routed_f16_pair_type(L.ffn_gate_exps.type) &&
         glm53_routed_f16_single_type(L.ffn_down_exps.type) &&
         model_.config().d_ff_exp % 256 == 0;
}

// A layer's routed expert bases: the resident tensors, or with `tables` the
// streamed layer's per-piece device tables (gate, up, down). Kernels given a
// table read every expert through it; the bases then only mark the gate/up
// pair as present and are never dereferenced.
Decoder::ExpertWeights Decoder::Experts(const LayerWeights& L,
                                        const void* const* tables) {
  if (tables == nullptr) {
    return {L.ffn_gate_exps.ptr,
            L.ffn_up_exps.ptr,
            L.ffn_down_exps.ptr,
            nullptr,
            nullptr,
            nullptr};
  }
  const auto table = [](const void* t) {
    return static_cast<const void* const*>(t);
  };
  return {tables[0],        tables[1],        tables[2],
          table(tables[0]), table(tables[1]), table(tables[2])};
}

// Routed experts of a chunk on the FP16 matrix cores: the device-side plan
// groups the slots by expert, the gate/up pair writes
// route_w * silu(min(gate, clamp)) * clamp(up), and the down projection runs
// on those rows (FP16 kernel when it takes the type, else MMQ). y_ receives
// the weighted rows. With `plan_ids` (the routes with other rows -1) only
// those rows are computed and written. `wait_down` false skips the wait for
// a deferred batch's down pieces (the cached experts' pass, inside Prepare).
bool Decoder::RoutedF16(const LayerWeights& L, const void* const* tables,
                        const std::int32_t* plan_ids, bool wait_down) {
  const Config& c = model_.config();
  const std::uint32_t k = c.n_expert_used;
  const std::uint32_t dm = c.d_model;
  const std::uint32_t fe = c.d_ff_exp;
  const std::uint32_t slots = n_ * k;
  const std::uint32_t cap = slots / 64 + c.n_expert;
  const std::uint64_t gate_bytes = L.ffn_gate_exps.bytes / c.n_expert;
  const std::uint64_t up_bytes = L.ffn_up_exps.bytes / c.n_expert;
  const std::uint64_t down_bytes = L.ffn_down_exps.bytes / c.n_expert;
  const bool fused_pair = L.ffn_gate_exps.type == L.ffn_up_exps.type &&
                          glm53_routed_f16_pair_type(L.ffn_gate_exps.type);
  const bool down_f16 =
      glm53_routed_f16_single_type(L.ffn_down_exps.type) && fe % 256 == 0;
  if (tables != nullptr && !down_f16) {
    failed_ = true;  // MMQ reads resident experts only
    return false;
  }
  const ExpertWeights e = Experts(L, tables);
  bool ok = glm53_routed_plan_device(plan_ids != nullptr ? plan_ids : ids_,
                                     slots, c.n_expert, plan_rows_,
                                     plan_bounds_, plan_tiles_, stream_) == 0;
  if (fused_pair) {
    ok =
        ok &&
        glm53_routed_f16(
            L.ffn_gate_exps.type, e.gate, e.up, gate_bytes, x_half_, k,
            plan_rows_, plan_bounds_, plan_tiles_, cap, weights_, L.clamp_exp,
            down_f16 ? static_cast<void*>(mid_half_) : static_cast<void*>(act_),
            down_f16 ? 1 : 0, fe, dm, e.gate_table, e.up_table, stream_) == 0;
  } else {
    ok = ok &&
         glm53_routed_f16(L.ffn_gate_exps.type, e.gate, nullptr, gate_bytes,
                          x_half_, k, plan_rows_, plan_bounds_, plan_tiles_,
                          cap, nullptr, 0.0F, gate_, 0, fe, dm, e.gate_table,
                          nullptr, stream_) == 0 &&
         glm53_routed_f16(L.ffn_up_exps.type, e.up, nullptr, up_bytes, x_half_,
                          k, plan_rows_, plan_bounds_, plan_tiles_, cap,
                          nullptr, 0.0F, up_, 0, fe, dm, e.up_table, nullptr,
                          stream_) == 0 &&
         (down_f16 ? glm53_swiglu_half(gate_, up_, mid_half_, slots * fe,
                                       L.clamp_exp, stream_) == 0
                   : glm53_swiglu(gate_, up_, act_, slots * fe, L.clamp_exp,
                                  stream_) == 0);
  }
  if (tables != nullptr && wait_down) {
    ok = StoreWaitDeferred(model_.expert_store(), stream_) && ok;
  }
  if (down_f16) {
    ok = ok && glm53_routed_f16(
                   L.ffn_down_exps.type, e.down, nullptr, down_bytes, mid_half_,
                   1, plan_rows_, plan_bounds_, plan_tiles_, cap, nullptr, 0.0F,
                   y_, 0, dm, fe, e.down_table, nullptr, stream_) == 0;
  } else {
    ok = ok && BoundRoutedGrid() &&
         Routed(L.ffn_down_exps, act_, ids_, y_, static_cast<int>(dm),
                static_cast<int>(fe), static_cast<int>(slots), 1);
  }
  if (!ok)
    failed_ = true;
  return ok;
}

// `groups` [M, K] weights, each over its own K columns of every x row.
bool Decoder::Grouped(const DeviceTensor& w, const float* x, float* y, int M,
                      int K, int groups) {
  const int n = static_cast<int>(n_);
  int status = 0;
  if (w.type == kTypeBF16) {
    if (n_ > kVerifyMax && K > 0 && K % 128 == 0 && M > 0) {
      status =
          glm53_dense_f16(w.type, w.ptr, x, y, static_cast<std::uint32_t>(M),
                          n_, static_cast<std::uint32_t>(K),
                          static_cast<std::uint32_t>(groups), 0, stream_);
    } else {
      status = glm53_matvec_grouped_bf16(
          w.ptr, x, y, static_cast<std::uint32_t>(M),
          static_cast<std::uint32_t>(K), n_, static_cast<std::uint32_t>(groups),
          stream_);
    }
  } else if (n_ <= kVerifyMax && GemvDenseType(w.type) && K % 256 == 0) {
    status = glm53_gemv(
        w.type, w.ptr, x, y, static_cast<std::uint32_t>(groups * M),
        static_cast<std::uint32_t>(K), static_cast<std::uint32_t>(M), 0, n_,
        static_cast<std::uint64_t>(groups) * static_cast<std::uint64_t>(K),
        static_cast<std::uint32_t>(groups * M), stream_);
  } else if (n_ <= kVerifyMax) {
    status = glm53_mmq_grouped_vec_typed(w.type, w.ptr, x, y, M, n, K, groups,
                                         stream_);
  } else if (DenseF16(w.type, static_cast<std::uint32_t>(M),
                      static_cast<std::uint32_t>(K))) {
    status = glm53_dense_f16(w.type, w.ptr, x, y, static_cast<std::uint32_t>(M),
                             n_, static_cast<std::uint32_t>(K),
                             static_cast<std::uint32_t>(groups), 0, stream_);
  } else {
    status = glm53_mmq_dense_grouped_typed(w.type, w.ptr, x, y, M, n, K, groups,
                                           stream_);
  }
  if (status != 0)
    failed_ = true;
  return status == 0;
}

// y [tokens][used][M]: x row t through the experts ids[t][0 .. used).
bool Decoder::Routed(const DeviceTensor& w, const float* x,
                     const std::int32_t* ids, float* y, int M, int K,
                     int tokens, int used, int n_expert) {
  const int experts =
      n_expert > 0 ? n_expert : static_cast<int>(model_.config().n_expert);
  const int status =
      n_ <= kVerifyMax ? glm53_mmq_moe_vec_typed(w.type, w.ptr, x, ids, y, M, K,
                                                 tokens, experts, used, stream_)
                       : glm53_mmq_moe_typed(w.type, w.ptr, x, ids, y, M, K,
                                             tokens, experts, used, stream_);
  if (status != 0)
    failed_ = true;
  return status == 0;
}

bool Decoder::HcPre(const DeviceTensor& fn, const DeviceTensor& scale,
                    const DeviceTensor& base, const DeviceTensor& norm, int il,
                    const char* pre_name, const char* norm_name,
                    bool flat_ready, bool need_xn) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const bool flat_half =
      flat_ready && n_ > kVerifyMax && !tap_ && HcFnAcceptsHalf(fn);
  bool ok =
      (flat_ready || glm53_rmsnorm(h_, nullptr, flat_, kHc * dm, n_, c.rms_eps,
                                   stream_) == 0) &&
      (flat_half ? MatvecHalf(fn, reinterpret_cast<const std::uint16_t*>(flat_),
                              flat_, mixes_)
                 : Matvec(fn, flat_, mixes_));
  if (!tap_) {
    const bool write_half = n_ > kVerifyMax;
    float* const xn_out = (write_half && !need_xn) ? nullptr : xn_;
    ok = ok &&
         glm53_hc_coeffs_pre_norm_half(
             mixes_, F32(scale), F32(base), pre_, post_, comb_, c.hc_eps,
             c.hc_sinkhorn_iters, h_, F32(norm), xn_out,
             write_half ? x_half_ : nullptr, dm, n_, c.rms_eps, stream_) == 0;
    x_half_ready_ = ok && write_half;
    return ok;
  }
  x_half_ready_ = false;
  ok = ok &&
       glm53_hc_coeffs(mixes_, F32(scale), F32(base), pre_, post_, comb_,
                       c.hc_eps, c.hc_sinkhorn_iters, n_, stream_) == 0 &&
       glm53_hc_pre(h_, pre_, cur_, dm, n_, stream_) == 0;
  Emit(pre_name, il, cur_, dm);
  ok = ok &&
       glm53_rmsnorm(cur_, F32(norm), xn_, dm, n_, c.rms_eps, stream_) == 0;
  Emit(norm_name, il, xn_, dm);
  return ok;
}

bool Decoder::Kda(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t di = c.kda_d_inner();
  float* conv = conv_state_[slot];
  const bool snap = save_snaps_ && n_ > 1;
  float* conv_snap = snap ? scratch_->conv_state_snaps[slot] : nullptr;
  const std::size_t conv_snap_stride =
      static_cast<std::size_t>(kVerifyMax - 1) * 3 * di;
  const bool prefill_half = n_ > kVerifyMax;
  const bool need_x_half = prefill_half && !x_half_ready_;
  x_half_ready_ = false;
  // Prompt batches run the low-rank f, g and beta projections (64 or 128
  // rows: a few workgroups each) on the side stream beside q, k and v; g
  // takes the second half of lr_. Same kernels, so results are unchanged
  // (prefill of 8,458 tokens: streamed UD-Q3_K_XL 366.9 -> 373.6 tok/s,
  // resident UD-Q2_K_XL 495.5 -> 501.0, E21).
  const bool side_lr = prefill_half && !tap_ && side_stream_ != nullptr;
  float* const lr_g = side_lr ? lr_ + static_cast<std::size_t>(n_) * 128 : lr_;
  const auto low_rank = [&] {
    return MatvecHalf(L.ssm_f_a, x_half_, xn_, lr_) &&
           Matvec(L.ssm_f_b, lr_, f_) &&
           MatvecHalf(L.ssm_beta, x_half_, xn_, beta_);
  };
  const auto low_rank_g = [&] {
    return MatvecHalf(L.ssm_g_a, x_half_, xn_, lr_g) &&
           Matvec(L.ssm_g_b, lr_g, g2_);
  };
  bool ok =
      (!need_x_half ||
       glm53_to_half(xn_, x_half_, static_cast<std::uint64_t>(n_) * c.d_model,
                     stream_) == 0);
  if (side_lr && ok) {
    ok = hipEventRecord(ev_norm_, stream_) == hipSuccess &&
         hipStreamWaitEvent(side_stream_, ev_norm_, 0) == hipSuccess;
    std::swap(stream_, side_stream_);
    ok = ok && low_rank() && low_rank_g() &&
         hipEventRecord(ev_shexp_, stream_) == hipSuccess;
    std::swap(stream_, side_stream_);
  }
  ok = ok &&
       (n_ <= kVerifyMax && L.attn_q.type == L.attn_k.type &&
                GemvDenseType(L.attn_q.type) && c.d_model % 256 == 0
            ? glm53_gemv_pair(L.attn_q.type, L.attn_q.ptr, q_, di, L.attn_k.ptr,
                              k_, di, xn_, c.d_model, 0, n_, stream_) == 0
        : prefill_half && DenseF16Pair(L.attn_q, L.attn_k, c.d_model)
            ? glm53_dense_f16_pair(L.attn_q.type, L.attn_q.ptr, q_, di,
                                   L.attn_k.ptr, k_, di, x_half_, n_, c.d_model,
                                   GLM53_DENSE_X_HALF, stream_) == 0
            : MatvecHalf(L.attn_q, x_half_, xn_, q_) &&
                  MatvecHalf(L.attn_k, x_half_, xn_, k_)) &&
       MatvecHalf(L.attn_v, x_half_, xn_, v_) &&
       glm53_conv_qkv(q_, k_, v_, conv, conv_snap, conv_snap_stride,
                      F32(L.conv_q), F32(L.conv_k), F32(L.conv_v), qc_, kc_,
                      vc_, di, n_, stream_) == 0;
  Emit("kda_q_conv", il, qc_, di);
  Emit("kda_k_conv", il, kc_, di);
  Emit("kda_v_conv", il, vc_, di);
  if (n_ <= kVerifyMax && !tap_) {
    const bool fused_bf16 =
        !side_lr && L.ssm_f_a.type == kTypeBF16 &&
        L.ssm_g_a.type == kTypeBF16 && L.ssm_beta.type == kTypeBF16 &&
        L.ssm_f_b.type == kTypeBF16 && L.ssm_g_b.type == kTypeBF16 &&
        L.ssm_f_a.dims[0] == c.d_model && L.ssm_g_a.dims[0] == c.d_model &&
        L.ssm_beta.dims[0] == c.d_model && L.ssm_f_b.dims[1] == di &&
        L.ssm_g_b.dims[1] == di && L.ssm_f_b.dims[0] == L.ssm_g_b.dims[0];
    if (fused_bf16) {
      const auto m_f_a = static_cast<std::uint32_t>(L.ssm_f_a.dims[1]);
      const auto m_g_a = static_cast<std::uint32_t>(L.ssm_g_a.dims[1]);
      const auto m_beta = static_cast<std::uint32_t>(L.ssm_beta.dims[1]);
      float* const lr_g_dec = lr_ + static_cast<std::size_t>(n_) * m_f_a;
      ok = ok &&
           glm53_matvec_bf16_triple(L.ssm_f_a.ptr, lr_, m_f_a, L.ssm_g_a.ptr,
                                    lr_g_dec, m_g_a, L.ssm_beta.ptr, beta_,
                                    m_beta, xn_, c.d_model, n_, stream_) == 0 &&
           glm53_matvec_bf16_dual(
               L.ssm_f_b.ptr, lr_, f_, L.ssm_g_b.ptr, lr_g_dec, g2_, di,
               static_cast<std::uint32_t>(L.ssm_f_b.dims[0]), n_, stream_) == 0;
    } else {
      ok = ok &&
           (side_lr ? hipStreamWaitEvent(stream_, ev_shexp_, 0) == hipSuccess
                    : low_rank()) &&
           MatvecHalf(L.ssm_g_a, x_half_, xn_, lr_) &&
           Matvec(L.ssm_g_b, lr_, g2_);
    }
    ok = ok &&
         glm53_kda_fused_decode_snaps(
             kda_state_[slot],
             snap ? scratch_->kda_state_snaps[slot].data() : nullptr,
             snap ? kVerifyMax - 1 : 0, qc_, kc_, vc_, f_, F32(L.ssm_dt_b),
             F32(L.ssm_a), beta_, g2_, F32(L.ssm_norm), gated_, c.n_head, n_,
             c.kda_gate_lower_bound, c.rms_eps, stream_) == 0 &&
         Matvec(L.attn_output, gated_, out_);
  } else {
    ok = ok &&
         (side_lr ? hipStreamWaitEvent(stream_, ev_shexp_, 0) == hipSuccess
                  : low_rank()) &&
         glm53_kda_prep(qc_, kc_, f_, F32(L.ssm_dt_b), F32(L.ssm_a), g_, beta_,
                        c.n_head, n_, c.kda_gate_lower_bound, stream_) == 0;
    Emit("kda_g1", il, g_, di);
    Emit("kda_beta", il, beta_, c.n_head);
    if (snap) {
      ok = ok && glm53_kda_scan_snap(
                     kda_state_[slot], scratch_->kda_state_snaps[slot][0], qc_,
                     kc_, vc_, g_, beta_, o_, c.n_head, n_, stream_) == 0;
    } else if (n_ > 1) {
      ok = ok && glm53_kda_wmma(kda_state_[slot], qc_, kc_, vc_, g_, beta_, o_,
                                kda_scratch_, c.n_head, n_, stream_) == 0;
    } else {
      ok = ok && glm53_kda_scan(kda_state_[slot], qc_, kc_, vc_, g_, beta_, o_,
                                c.n_head, n_, stream_) == 0;
    }
    Emit("kda_scan_out", il, o_, di);
    const bool out_half =
        prefill_half && !tap_ && DenseF16(L.attn_output.type, c.d_model, di);
    ok = ok && (side_lr || low_rank_g()) &&
         (out_half
              ? glm53_kda_out_half(o_, g2_, F32(L.ssm_norm), mid_half_,
                                   c.n_head * n_, c.rms_eps, stream_) == 0 &&
                    MatvecHalf(L.attn_output, mid_half_, gated_, out_)
              : glm53_kda_out(o_, g2_, F32(L.ssm_norm), gated_, c.n_head * n_,
                              c.rms_eps, stream_) == 0 &&
                    Matvec(L.attn_output, gated_, out_));
  }
  Emit("kda_out", il, out_, c.d_model);
  return ok;
}

// Writes the cells each query attends: the top indexer_top_k / kpool
// complete pools by indexer score (every complete pool while they fit),
// then the incomplete last pool. Expects lr_ to hold q_resid.
bool Decoder::Indexer(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t ih = c.indexer_head_dim;
  const std::uint32_t kp = c.indexer_kpool;
  std::uint16_t* keys = idx_keys_[slot];
  std::uint16_t* gates = idx_gates_[slot];
  float* pooled = idx_pooled_[slot];
  const std::uint32_t top = c.indexer_top_k / kp;
  if (use_d_pos_ && n_ == 1) {
    const float scale =
        1.0F / std::sqrt(static_cast<float>(ih * c.indexer_n_head));
    bool ok =
        Matvec(L.idx_k, xn_, ik_) &&
        glm53_layernorm(ik_, F32(L.idx_k_norm), F32(L.idx_k_norm_b), ik_, ih, 1,
                        c.norm_eps, stream_) == 0 &&
        Matvec(L.idx_pool_gate, xn_, iq_) &&
        glm53_mla_cache_write_pos(kv_, mla_cache_[slot], mla_cache_f16_[slot],
                                  ik_, keys, iq_, gates, F32(L.idx_pool_ape),
                                  pooled, d_pos_, c.kv_lora_rank, ih, kp,
                                  stream_) == 0 &&
        Matvec(L.idx_q_b, lr_, iq_) && Matvec(L.idx_proj, xn_, iw_) &&
        glm53_kpool_scores_pos(iq_, iw_, pooled, d_pos_, kp, top, pool_stride_,
                               c.indexer_n_head, ih, scale, pool_scores_,
                               pool_stride_, stream_) == 0 &&
        glm53_kpool_select_pos(pool_scores_, pool_stride_, d_pos_, top, kp,
                               c.indexer_select_tail ? 1 : 0, cells_,
                               max_cells_, n_cells_, stream_) == 0;
    if (!ok)
      failed_ = true;
    return ok;
  }
  bool ok = MatvecHalf(L.idx_k, x_half_, xn_, ik_) &&
            glm53_layernorm(ik_, F32(L.idx_k_norm), F32(L.idx_k_norm_b), ik_,
                            ih, n_, c.norm_eps, stream_) == 0 &&
            glm53_to_half(ik_, keys + static_cast<std::size_t>(pos_) * ih,
                          static_cast<std::uint64_t>(n_) * ih, stream_) == 0 &&
            MatvecHalf(L.idx_pool_gate, x_half_, xn_, ik_) &&
            glm53_to_half(ik_, gates + static_cast<std::size_t>(pos_) * ih,
                          static_cast<std::uint64_t>(n_) * ih, stream_) == 0;
  // Pools completed by this chunk.
  const std::uint32_t pools_before = pos_ / kp;
  const std::uint32_t pools_after = (pos_ + n_) / kp;
  ok = ok &&
       glm53_kpool_pool(keys, gates, F32(L.idx_pool_ape), pooled, pools_before,
                        pools_after - pools_before, kp, ih, stream_) == 0;
  // Scores up to the last query's pools; earlier queries read fewer.
  if (ok && pools_after > top) {
    const float scale =
        1.0F / std::sqrt(static_cast<float>(ih * c.indexer_n_head));
    ok =
        (n_ <= kVerifyMax ||
         glm53_to_half(lr_, mid_half_,
                       static_cast<std::uint64_t>(n_) * c.q_lora_rank,
                       stream_) == 0) &&
        MatvecHalf(L.idx_q_b, mid_half_, lr_, iq_) &&
        MatvecHalf(L.idx_proj, x_half_, xn_, iw_) &&
        glm53_kpool_scores(iq_, iw_, pooled, pools_after, c.indexer_n_head, ih,
                           scale, pool_scores_, pool_stride_, n_, stream_) == 0;
    if (n_ == 1 && tap_ && !failed_) {
      (void)hipStreamSynchronize(stream_);
      tap_("indexer_score", il, pool_scores_, pools_after);
    }
  }
  ok = ok && glm53_kpool_select(pool_scores_, pool_stride_, pos_, top, kp,
                                c.indexer_select_tail ? 1 : 0, cells_,
                                max_cells_, n_cells_, n_, stream_) == 0;
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::Mla(const LayerWeights& L, std::uint32_t slot, int il) {
  const Config& c = model_.config();
  const std::uint32_t lat = c.kv_lora_rank;
  const std::uint32_t hd = c.mla_head_dim;
  float* cache = mla_cache_[slot];
  std::uint16_t* cache_f16 = mla_cache_f16_[slot];
  const bool prefill_half = n_ > kVerifyMax;
  const bool need_x_half = prefill_half && !x_half_ready_;
  x_half_ready_ = false;
  bool ok =
      (!need_x_half ||
       glm53_to_half(xn_, x_half_, static_cast<std::uint64_t>(n_) * c.d_model,
                     stream_) == 0) &&
      MatvecHalf(L.attn_q_a, x_half_, xn_, lr_) &&
      glm53_rmsnorm(lr_, F32(L.attn_q_a_norm), lr_, c.q_lora_rank, n_,
                    c.rms_eps, stream_) == 0;
  Emit("q_resid", il, lr_, c.q_lora_rank);
  const bool q_b_out_half =
      prefill_half && !tap_ &&
      DenseF16(L.attn_q_b.type, c.n_head * hd, c.q_lora_rank) &&
      DenseF16(L.attn_k_b.type, lat, hd);
  ok = ok &&
       (!prefill_half ||
        glm53_to_half(lr_, mid_half_,
                      static_cast<std::uint64_t>(n_) * c.q_lora_rank,
                      stream_) == 0) &&
       (q_b_out_half
            ? glm53_dense_f16(L.attn_q_b.type, L.attn_q_b.ptr, mid_half_, qa_,
                              c.n_head * hd, n_, c.q_lora_rank, 1,
                              GLM53_DENSE_X_HALF | GLM53_DENSE_OUT_HALF,
                              stream_) == 0
            : MatvecHalf(L.attn_q_b, mid_half_, lr_, qa_)) &&
       MatvecHalf(L.attn_kv_a_mqa, x_half_, xn_, kv_);
  if (use_d_pos_ && n_ == 1) {
    ok = ok && glm53_rmsnorm(kv_, F32(L.attn_kv_a_norm), kv_, lat, 1, c.rms_eps,
                             stream_) == 0;
  } else {
    float* rows =
        cache != nullptr ? cache + static_cast<std::size_t>(pos_) * lat : kv_;
    std::uint16_t* rows_f16 = cache_f16 + static_cast<std::size_t>(pos_) * lat;
    ok = ok &&
         glm53_rmsnorm(kv_, F32(L.attn_kv_a_norm), rows, lat, n_, c.rms_eps,
                       stream_) == 0 &&
         glm53_to_half(rows, rows_f16, static_cast<std::uint64_t>(n_) * lat,
                       stream_) == 0;
    Emit("kv_cmpr", il, rows, lat);
  }
  ok = ok && (q_b_out_half
                  ? glm53_dense_f16(L.attn_k_b.type, L.attn_k_b.ptr, qa_, qabs_,
                                    lat, n_, hd, c.n_head, GLM53_DENSE_X_HALF,
                                    stream_) == 0
                  : Grouped(L.attn_k_b, qa_, qabs_, static_cast<int>(lat),
                            static_cast<int>(hd), static_cast<int>(c.n_head)));
  Emit("q_absorbed", il, qabs_, static_cast<std::size_t>(c.n_head) * lat);
  // The drafter's layers attend cells it chose (ext_cells_) and run no
  // indexer; trunk layers the drafter reads record their selection.
  const std::int32_t* cells = cells_;
  const std::uint32_t* n_cells = n_cells_;
  std::uint32_t max_cells = max_cells_;
  if (ext_cells_ != nullptr) {
    cells = ext_cells_;
    n_cells = ext_n_cells_;
    max_cells = ext_max_cells_;
  } else {
    ok = ok && Indexer(L, slot, il);
    if (ok)
      TapSelection(il);
  }
  const float scale = 1.0F / std::sqrt(static_cast<float>(hd));
  const bool v_b_out_half =
      prefill_half && !tap_ && DenseF16(L.attn_v_b.type, hd, lat) &&
      DenseF16(L.attn_output.type, c.d_model, c.n_head * hd);
  const bool dense_causal =
      n_ > kVerifyMax && ext_cells_ == nullptr &&
      ((pos_ + n_) / c.indexer_kpool <= (c.indexer_top_k / c.indexer_kpool));
  ok =
      ok &&
      (c.n_head == 64
           ? (dense_causal
                  ? glm53_mla_attn_wmma_causal(qabs_, cache_f16, n_cells, scale,
                                               lat_, c.n_head, n_, stream_) == 0
              : n_ > kVerifyMax
                  ? glm53_mla_attn_wmma(qabs_, cache_f16, cells, n_cells,
                                        max_cells, scale, lat_, c.n_head, n_,
                                        stream_) == 0
                  : glm53_mla_attn_wmma_splitk(qabs_, cache_f16, cells, n_cells,
                                               max_cells, scale, lat_, scores_,
                                               c.n_head, n_, 10, stream_) == 0)
           : glm53_mla_attn(qabs_, cache, cells, n_cells, max_cells, scale,
                            scores_, lat_, c.n_head, n_, stream_) == 0) &&
      (v_b_out_half
           ? glm53_dense_f16(L.attn_v_b.type, L.attn_v_b.ptr, lat_, vout_, hd,
                             n_, lat, c.n_head, GLM53_DENSE_OUT_HALF,
                             stream_) == 0
           : Grouped(L.attn_v_b, lat_, vout_, static_cast<int>(hd),
                     static_cast<int>(lat), static_cast<int>(c.n_head)));
  Emit("kqv_out", il, vout_, static_cast<std::size_t>(c.n_head) * hd);
  ok = ok && (v_b_out_half
                  ? glm53_dense_f16(L.attn_output.type, L.attn_output.ptr,
                                    vout_, out_, c.d_model, n_, c.n_head * hd,
                                    1, GLM53_DENSE_X_HALF, stream_) == 0
                  : Matvec(L.attn_output, vout_, out_));
  Emit("attn_out", il, out_, c.d_model);
  if (!ok)
    failed_ = true;
  return ok;
}

// The routed experts of up to kVerifyMax tokens through the expert GEMVs:
// gate/up with SwiGLU into act_, then down into y_, for the route rows of
// `ids` (-1 rows are skipped, or zeroed with zero_dropped). `tables` are a
// streamed layer's per-piece tables, null when resident.
bool Decoder::ExpertGemv(const LayerWeights& L, const void* const* tables,
                         const std::int32_t* ids, int zero_dropped,
                         bool wait_down) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const std::uint32_t k = NUsed(L, c);
  const std::uint32_t slots = n_ * k;
  const std::uint64_t gate_bytes = L.ffn_gate_exps.bytes / NExpert(L, c);
  const std::uint64_t up_bytes = L.ffn_up_exps.bytes / NExpert(L, c);
  const std::uint64_t down_bytes = L.ffn_down_exps.bytes / NExpert(L, c);
  const bool fused_pair = L.ffn_gate_exps.type == L.ffn_up_exps.type;
  const bool down_gemv =
      GemvExpertType(L.ffn_down_exps.type) && c.d_ff_exp % 256 == 0;
  if (!down_gemv && tables != nullptr)
    return false;  // the MMQ fallback reads resident experts only
  const ExpertWeights e = Experts(L, tables);
  const int fe = static_cast<int>(c.d_ff_exp);
  const int idm = static_cast<int>(dm);
  if (n_ == 1) {
    if (fused_pair) {
      if (glm53_gemv_experts_swiglu(
              L.ffn_gate_exps.type, e.gate, e.up, gate_bytes, ids, slots, xn_,
              dm, k, weights_, L.clamp_exp, act_, c.d_ff_exp, dm, e.gate_table,
              e.up_table, zero_dropped, stream_) != 0) {
        return false;
      }
    } else {
      if (glm53_gemv_experts(L.ffn_gate_exps.type, e.gate, gate_bytes, ids,
                             slots, xn_, dm, k, gate_, c.d_ff_exp, dm,
                             e.gate_table, zero_dropped, stream_) != 0 ||
          glm53_gemv_experts(L.ffn_up_exps.type, e.up, up_bytes, ids, slots,
                             xn_, dm, k, up_, c.d_ff_exp, dm, e.up_table,
                             zero_dropped, stream_) != 0 ||
          glm53_swiglu(gate_, up_, act_, slots * c.d_ff_exp, L.clamp_exp,
                       stream_) != 0) {
        return false;
      }
    }
    if (wait_down) {
      if (!StoreWaitDeferred(model_.expert_store(), stream_))
        return false;
    }
    if (down_gemv) {
      return glm53_gemv_experts(L.ffn_down_exps.type, e.down, down_bytes, ids,
                                slots, act_, c.d_ff_exp, 1, y_, dm, c.d_ff_exp,
                                e.down_table, zero_dropped, stream_) == 0;
    }
    return Routed(L.ffn_down_exps, act_, ids, y_, idm, fe,
                  static_cast<int>(slots), 1, static_cast<int>(NExpert(L, c)));
  }
  if (glm53_expert_plan(ids, slots, expert_plan_, stream_) != 0)
    return false;
  if (fused_pair) {
    if (glm53_gemv_experts_grouped(
            L.ffn_gate_exps.type, e.gate, e.up, weights_, L.clamp_exp,
            gate_bytes, expert_plan_, slots, n_, xn_, dm, k, act_, c.d_ff_exp,
            dm, e.gate_table, e.up_table, zero_dropped, stream_) != 0) {
      return false;
    }
  } else {
    if (glm53_gemv_experts_grouped(
            L.ffn_gate_exps.type, e.gate, nullptr, nullptr, 0.0F, gate_bytes,
            expert_plan_, slots, n_, xn_, dm, k, gate_, c.d_ff_exp, dm,
            e.gate_table, nullptr, zero_dropped, stream_) != 0 ||
        glm53_gemv_experts_grouped(L.ffn_up_exps.type, e.up, nullptr, nullptr,
                                   0.0F, up_bytes, expert_plan_, slots, n_, xn_,
                                   dm, k, up_, c.d_ff_exp, dm, e.up_table,
                                   nullptr, zero_dropped, stream_) != 0 ||
        glm53_swiglu(gate_, up_, act_, slots * c.d_ff_exp, L.clamp_exp,
                     stream_) != 0) {
      return false;
    }
  }
  if (wait_down) {
    if (!StoreWaitDeferred(model_.expert_store(), stream_))
      return false;
  }
  if (down_gemv) {
    return glm53_gemv_experts_grouped(
               L.ffn_down_exps.type, e.down, nullptr, nullptr, 0.0F, down_bytes,
               expert_plan_, slots, n_, act_, c.d_ff_exp, 1, y_, dm, c.d_ff_exp,
               e.down_table, nullptr, zero_dropped, stream_) == 0;
  }
  return Routed(L.ffn_down_exps, act_, ids, y_, idm, fe,
                static_cast<int>(slots), 1, static_cast<int>(NExpert(L, c)));
}

// Batches of at least this many tokens send wide (prompt-scale)
// predictions, which only batches as large adopt (Policy::sweep_tokens).
constexpr std::uint32_t kPrefillPredictTokens = 1024;
// Batches up to this size (decode, MTP verify) predict only with tails.
constexpr std::uint32_t kSmallPredictTokens = 16;

// Routes block il on xn_ (another block's FFN input: a stale prediction) and
// records it with the store. A wrong prediction costs background reads,
// never results.
void Decoder::PredictLayer(int il) {
  const int el = model_.expert_layer(il);
  if (el < 0)
    return;
  const Config& c = model_.config();
  const LayerWeights& L = model_.layers()[static_cast<std::size_t>(il)];
  const std::size_t rows = static_cast<std::size_t>(n_) * c.n_expert_used;
  std::int32_t* host = pred_pinned_ + static_cast<std::size_t>(el) *
                                          max_chunk_ * c.n_expert_used;
  const auto event = pred_events_[static_cast<std::size_t>(el)];
  if (!Matvec(L.ffn_gate_inp, xn_, router_) ||
      glm53_moe_route(router_, F32(L.exp_probs_b), pred_ids_, pred_w_,
                      c.n_expert, c.n_expert_used,
                      c.expert_weights_norm ? 1 : 0, c.expert_weights_scale, n_,
                      stream_) != 0 ||
      hipMemcpyAsync(host, pred_ids_, rows * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipEventRecord(event, stream_) != hipSuccess) {
    predict_ = false;
    return;
  }
  (void)model_.expert_store()->Predict(static_cast<std::uint32_t>(el), event,
                                       host, static_cast<std::uint32_t>(rows),
                                       n_ >= kPrefillPredictTokens);
}

// From block il's read overlap: predicts block il + 1. Prompt batches
// predict once a layer of the forward waited on reads (a cache that holds
// every routed expert never pays for the extra router). Decode and verify
// batches predict only when this layer waited on reads (misses cluster in
// neighbouring layers) and the experts' tails come from a second drive:
// mispredictions add about 30% more reads, which only pay when the reads
// are no slower than the GPU work they hide behind (UD-Q3_K_XL, 48 GiB
// cache, decode: one drive 5.39 -> 5.12 tok/s, E14; with tails 6.88 ->
// 7.14 tok/s, E16).
void Decoder::PredictNext(int il, bool misses_now) {
  pass_missed_ = pass_missed_ || misses_now;
  if (!predict_ || il + 1 >= static_cast<int>(model_.config().n_layer))
    return;
  const bool small = n_ <= kSmallPredictTokens;
  // GLM53_PREDICT_ALWAYS=1: small batches predict every layer (E50).
  static const bool always = [] {
    const char* v = std::getenv("GLM53_PREDICT_ALWAYS");
    return v != nullptr && v[0] == '1';
  }();
  if (small ? !((misses_now || always) && model_.expert_tails())
            : !pass_missed_)
    return;
  PredictLayer(il + 1);
}

bool Decoder::Ffn(const LayerWeights& L, int il, FfnPart part) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const bool prefill_half = n_ > kVerifyMax;
  const bool after_route =
      part == FfnPart::kExperts || part == FfnPart::kCombine;
  // The router reads xn_ only; the FP16 copy waits for the experts.
  const bool need_x_half =
      prefill_half && !x_half_ready_ && part != FfnPart::kRoute;
  if (part != FfnPart::kRoute)
    x_half_ready_ = false;
  if (need_x_half &&
      glm53_to_half(xn_, x_half_, static_cast<std::uint64_t>(n_) * dm,
                    stream_) != 0) {
    failed_ = true;
    return false;
  }
  if (L.is_dense_ffn) {
    // A prompt batch's first MoE block has no streamed block before it:
    // route it on the last dense block's FFN input, so its reads overlap
    // that block and the next attention.
    if (predict_ && !sliced_ && n_ >= kPrefillPredictTokens &&
        il + 1 == static_cast<int>(c.leading_dense)) {
      PredictLayer(il + 1);
    }
    const std::uint32_t ff = c.d_ff;
    const bool fused_dense = n_ <= kVerifyMax &&
                             L.ffn_gate.type == L.ffn_up.type &&
                             GemvDenseType(L.ffn_gate.type) && dm % 256 == 0;
    const bool pair_dense =
        prefill_half && DenseF16Pair(L.ffn_gate, L.ffn_up, dm);
    const bool down_half = prefill_half && DenseF16(L.ffn_down.type, dm, ff);
    const bool ok =
        (fused_dense
             ? glm53_gemv_swiglu(L.ffn_gate.type, L.ffn_gate.ptr, L.ffn_up.ptr,
                                 xn_, act_, ff, dm, L.clamp_shexp, 0, n_,
                                 stream_) == 0 &&
                   Matvec(L.ffn_down, act_, out_)
             : (pair_dense ? glm53_dense_f16_pair(
                                 L.ffn_gate.type, L.ffn_gate.ptr, gate_, ff,
                                 L.ffn_up.ptr, up_, ff, x_half_, n_, dm,
                                 GLM53_DENSE_X_HALF, stream_) == 0
                           : MatvecHalf(L.ffn_gate, x_half_, xn_, gate_) &&
                                 MatvecHalf(L.ffn_up, x_half_, xn_, up_)) &&
                   (down_half
                        ? glm53_swiglu_half(gate_, up_, mid_half_, ff * n_,
                                            L.clamp_shexp, stream_) == 0 &&
                              MatvecHalf(L.ffn_down, mid_half_, act_, out_)
                        : glm53_swiglu(gate_, up_, act_, ff * n_, L.clamp_shexp,
                                       stream_) == 0 &&
                              Matvec(L.ffn_down, act_, out_)));
    Emit("ffn_out", il, out_, dm);
    return ok;
  }
  const std::uint32_t k = NUsed(L, c);
  const int experts = static_cast<int>(NExpert(L, c));
  const int fe = static_cast<int>(c.d_ff_exp);
  const int idm = static_cast<int>(dm);
  const int n = static_cast<int>(n_);
  const int ik = static_cast<int>(k);
  const bool fused_sh = n_ <= kVerifyMax &&
                        L.ffn_gate_shexp.type == L.ffn_up_shexp.type &&
                        GemvDenseType(L.ffn_gate_shexp.type) && dm % 256 == 0;
  // Decode and verify batches run the shared expert on the side stream,
  // launched once the routes are on stream_: the router then reads alone,
  // and the shared expert fills the GPU while the host prepares the routed
  // experts (served decode 17.09 -> 17.68 tok/s, E18). Same kernels as on
  // stream_, so results are unchanged.
  const bool side_sh = part == FfnPart::kAll && fused_sh && !tap_ &&
                       side_stream_ != nullptr && sh_act_ != nullptr &&
                       GemvDenseType(L.ffn_down_shexp.type) &&
                       c.d_ff_shexp % 256 == 0;
  bool ok = true;
  const auto launch_sh = [&] {
    return hipEventRecord(ev_norm_, stream_) == hipSuccess &&
           hipStreamWaitEvent(side_stream_, ev_norm_, 0) == hipSuccess &&
           glm53_gemv_swiglu(L.ffn_gate_shexp.type, L.ffn_gate_shexp.ptr,
                             L.ffn_up_shexp.ptr, xn_, sh_act_, c.d_ff_shexp, dm,
                             L.clamp_shexp, 0, n_, side_stream_) == 0 &&
           glm53_gemv(L.ffn_down_shexp.type, L.ffn_down_shexp.ptr, sh_act_,
                      shared_, dm, c.d_ff_shexp, 0, 0, n_, c.d_ff_shexp, dm,
                      side_stream_) == 0 &&
           hipEventRecord(ev_shexp_, side_stream_) == hipSuccess;
  };
  if (!after_route) {
    ok = ok && Matvec(L.ffn_gate_inp, xn_, router_) &&
         glm53_moe_route(router_, F32(L.exp_probs_b), ids_, weights_,
                         static_cast<std::uint32_t>(experts), k,
                         c.expert_weights_norm ? 1 : 0, c.expert_weights_scale,
                         n_, stream_) == 0;
    if (side_sh)
      ok = ok && launch_sh();
    if (part == FfnPart::kRoute) {
      if (!ok)
        failed_ = true;
      return ok;
    }
  }
  const bool down_gemv =
      GemvExpertType(L.ffn_down_exps.type) && c.d_ff_exp % 256 == 0;
  const bool gemv = n_ <= kVerifyMax && GemvExpertType(L.ffn_gate_exps.type) &&
                    GemvExpertType(L.ffn_up_exps.type) && dm % 256 == 0 &&
                    n_ * k <= GLM53_EXPERT_PLAN_SLOTS;
  // A streamed layer's experts: the store reads the routed misses into its
  // cache and returns the layer's per-piece tables, ordered on stream_.
  const void* tables_store[3] = {};
  const void* const* tables = nullptr;
  // Batches whose routes both hit and miss compute the cached experts' rows
  // while the store reads the others (the misses are -1 in hit_ids and
  // skipped), then the read experts' rows: every row sees the arithmetic of
  // a single pass. GEMV batches and FP16 prompt batches alike.
  struct Work {
    Decoder* d;
    const LayerWeights* L;
    int il;
    bool split;
    bool prompt;
    const std::int32_t* miss_ids = nullptr;
  } work{this, &L, il, gemv && down_gemv, n_ > kVerifyMax && RoutedF16Pair(L)};
  if (after_route) {
    // A sliced pass prepared the layer over the whole pass.
    if (model_.expert_layer(il) >= 0)
      tables = layer_tables_;
  } else if (const int el = model_.expert_layer(il); ok && el >= 0) {
    const auto overlap = [](void* context, const expert_stream::Overlap* info) {
      auto& w = *static_cast<Work*>(context);
      // First the next layer's prediction, so its ids land early.
      w.d->PredictNext(w.il, info != nullptr && info->miss_rows > 0);
      if (info == nullptr || info->hit_ids == nullptr)
        return true;
      if (w.prompt) {
        if (info->miss_rows == 0 || info->miss_rows == info->rows)
          return true;
        w.miss_ids = info->miss_ids;
        return w.d->RoutedF16(*w.L, info->table, info->hit_ids,
                              /*wait_down=*/false);
      }
      if (!w.split)
        return true;
      w.miss_ids = info->miss_ids;
      return w.d->ExpertGemv(*w.L, info->table, info->hit_ids, 0);
    };
    const std::uint32_t eager_pieces =
        ((n_ > kVerifyMax && RoutedF16Pair(L)) || (gemv && down_gemv)) ? 2u
                                                                       : 0u;
    ok = StorePrepare(*model_.expert_store(), static_cast<std::uint32_t>(el),
                      ids_, n_, tables_store, overlap, &work, stream_,
                      eager_pieces);
    tables = tables_store;
  }
  // The y_ rows' weights for the combine: fused gate/up kernels apply them.
  const bool fused_pair = L.ffn_gate_exps.type == L.ffn_up_exps.type;
  const float* combine_w = weights_;
  if (ok && n_ > kVerifyMax && RoutedF16Pair(L)) {
    ok = part == FfnPart::kCombine || RoutedF16(L, tables, work.miss_ids);
    if (fused_pair && glm53_routed_f16_pair_type(L.ffn_gate_exps.type))
      combine_w = ones_;
  } else if (ok && gemv) {
    ok = work.miss_ids != nullptr
             ? ExpertGemv(L, tables, work.miss_ids, 0, tables != nullptr)
             : ExpertGemv(L, tables, ids_, 1, tables != nullptr);
    if (fused_pair)
      combine_w = ones_;
  } else {
    // MMQ reads resident experts only.
    ok = ok && tables == nullptr && (n_ <= kVerifyMax || BoundRoutedGrid()) &&
         Routed(L.ffn_gate_exps, xn_, ids_, gate_, fe, idm, n, ik, experts) &&
         Routed(L.ffn_up_exps, xn_, ids_, up_, fe, idm, n, ik, experts) &&
         glm53_swiglu(gate_, up_, act_, k * fe * n_, L.clamp_exp, stream_) ==
             0 &&
         // Each (token, slot) row is its own input with one expert.
         Routed(L.ffn_down_exps, act_, ids_, y_, idm, fe, n * ik, 1, experts);
  }
  if (tap_) {
    ok = ok && glm53_moe_combine(y_, combine_w, nullptr, out_, k, dm, n_,
                                 stream_) == 0;
    Emit("ffn_moe_out", il, out_, dm);
  }
  if (side_sh) {
    ok = ok && hipStreamWaitEvent(stream_, ev_shexp_, 0) == hipSuccess;
  } else {
    const bool pair_sh =
        prefill_half && DenseF16Pair(L.ffn_gate_shexp, L.ffn_up_shexp, dm);
    const bool sh_down_half =
        prefill_half && DenseF16(L.ffn_down_shexp.type, dm, c.d_ff_shexp);
    ok = ok &&
         (fused_sh
              ? glm53_gemv_swiglu(L.ffn_gate_shexp.type, L.ffn_gate_shexp.ptr,
                                  L.ffn_up_shexp.ptr, xn_, act_, c.d_ff_shexp,
                                  dm, L.clamp_shexp, 0, n_, stream_) == 0 &&
                    Matvec(L.ffn_down_shexp, act_, shared_)
              : (pair_sh
                     ? glm53_dense_f16_pair(
                           L.ffn_gate_shexp.type, L.ffn_gate_shexp.ptr, gate_,
                           c.d_ff_shexp, L.ffn_up_shexp.ptr, up_, c.d_ff_shexp,
                           x_half_, n_, dm, GLM53_DENSE_X_HALF, stream_) == 0
                     : MatvecHalf(L.ffn_gate_shexp, x_half_, xn_, gate_) &&
                           MatvecHalf(L.ffn_up_shexp, x_half_, xn_, up_)) &&
                    (sh_down_half
                         ? glm53_swiglu_half(gate_, up_, mid_half_,
                                             c.d_ff_shexp * n_, L.clamp_shexp,
                                             stream_) == 0 &&
                               MatvecHalf(L.ffn_down_shexp, mid_half_, act_,
                                          shared_)
                         : glm53_swiglu(gate_, up_, act_, c.d_ff_shexp * n_,
                                        L.clamp_shexp, stream_) == 0 &&
                               Matvec(L.ffn_down_shexp, act_, shared_)));
  }
  Emit("ffn_shexp", il, shared_, dm);
  ok = ok &&
       glm53_moe_combine(y_, combine_w, shared_, out_, k, dm, n_, stream_) == 0;
  Emit("ffn_out", il, out_, dm);
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::RunTrunkDeviceX(std::uint32_t n, bool save_snaps) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  if (n > slice_) {
    // Taps record whole-pass tensors: a tapped pass must fit one slice.
    if (tap_ || save_snaps) {
      failed_ = true;
      return false;
    }
    return RunTrunkSliced(n);
  }
  n_ = n;
  save_snaps_ = save_snaps;
  // A forward that failed part way left the store expecting a later layer.
  if (auto* store = model_.expert_store())
    store->Expect(0);
  pass_missed_ = false;
  bool ok = glm53_hc_init(x_, h_, dm, n_, stream_) == 0;
  Emit("inp_embd", -1, x_, dm);
  bool flat_ready = false;
  for (std::uint32_t il = 0; ok && il < c.n_layer; ++il) {
    const LayerWeights& L = model_.layers()[il];
    const int li = static_cast<int>(il);
    const bool fuse = !tap_;
    const bool post_half_attn =
        fuse && n_ > kVerifyMax && HcFnAcceptsHalf(L.hc_ffn_fn);
    const auto is_f16 = [](const DeviceTensor& t) {
      return DenseF16(t.type, static_cast<std::uint32_t>(t.dims[1]),
                      static_cast<std::uint32_t>(t.dims[0]));
    };
    const bool attn_need_xn =
        L.is_mla ||
        !(is_f16(L.ssm_f_a) && is_f16(L.ssm_beta) && is_f16(L.ssm_g_a) &&
          is_f16(L.attn_q) && is_f16(L.attn_k) && is_f16(L.attn_v));
    ok = HcPre(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm, li,
               "hc_attn_pre", "attn_norm", flat_ready, attn_need_xn) &&
         (L.is_mla ? Mla(L, slot_[il], li) : Kda(L, slot_[il], li)) &&
         (post_half_attn
              ? glm53_hc_post_norm_half(out_, h_, post_, comb_, h_,
                                        reinterpret_cast<std::uint16_t*>(flat_),
                                        dm, n_, c.rms_eps, stream_) == 0
          : fuse ? glm53_hc_post_norm(out_, h_, post_, comb_, h_, flat_, dm, n_,
                                      c.rms_eps, stream_) == 0
                 : glm53_hc_post(out_, h_, post_, comb_, h_, dm, n_, stream_) ==
                       0);
    Emit("hc_attn_post", li, h_, kHc * dm);
    const bool fuse_next = fuse && (il + 1 < c.n_layer);
    const bool post_half_ffn =
        fuse_next && n_ > kVerifyMax &&
        HcFnAcceptsHalf(model_.layers()[il + 1].hc_attn_fn);
    const bool ffn_need_xn =
        !L.is_dense_ffn || !(is_f16(L.ffn_gate) && is_f16(L.ffn_up));
    ok = ok &&
         HcPre(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm, li,
               "hc_ffn_pre", "ffn_norm", fuse, ffn_need_xn) &&
         Ffn(L, li) &&
         (post_half_ffn
              ? glm53_hc_post_norm_half(out_, h_, post_, comb_, h_,
                                        reinterpret_cast<std::uint16_t*>(flat_),
                                        dm, n_, c.rms_eps, stream_) == 0
          : fuse_next ? glm53_hc_post_norm(out_, h_, post_, comb_, h_, flat_,
                                           dm, n_, c.rms_eps, stream_) == 0
                      : glm53_hc_post(out_, h_, post_, comb_, h_, dm, n_,
                                      stream_) == 0);
    flat_ready = fuse_next;
    Emit("l_out", li, h_, kHc * dm);
    ok = ok && DflashTap(il, n_);
  }
  save_snaps_ = false;
  ok = ok && glm53_hc_mean(h_, mean_, dm, n_, stream_) == 0;
  Emit("hc_head", -1, mean_, dm);
  ok = ok && glm53_rmsnorm(mean_, F32(model_.output_norm()), xn_, dm, n_,
                           c.rms_eps, stream_) == 0;
  Emit("result_norm", -1, xn_, dm);
  return ok;
}

// Records the current slice's routes of block il as the prediction of the
// pass's Prepare for it: a sliced pass knows its first slice's true routes
// while the later slices' attention runs.
void Decoder::PredictRoutes(int il, std::uint32_t off) {
  const int el = model_.expert_layer(il);
  if (el < 0)
    return;
  const Config& c = model_.config();
  const std::size_t rows = static_cast<std::size_t>(n_) * c.n_expert_used;
  std::int32_t* host =
      pred_pinned_ +
      (static_cast<std::size_t>(el) * max_chunk_ + off) * c.n_expert_used;
  const std::size_t slot =
      slice_ ? (static_cast<std::size_t>(off / slice_) % kPredSliceSlots) : 0;
  const auto event = pred_slice_events_[slot];
  if (hipMemcpyAsync(host, ids_, rows * sizeof(std::int32_t),
                     hipMemcpyDeviceToHost, stream_) != hipSuccess ||
      hipEventRecord(event, stream_) != hipSuccess) {
    predict_ = false;
    return;
  }
  (void)model_.expert_store()->Predict(static_cast<std::uint32_t>(el), event,
                                       host, static_cast<std::uint32_t>(rows),
                                       true);
}

// A sliced pass's streamed layer: one Prepare over every row of the pass,
// so each missing expert is read once however many slices route it.
bool Decoder::PrepareExperts(int il) {
  const int el = model_.expert_layer(il);
  if (el < 0)
    return true;
  const LayerWeights& L = model_.layers()[static_cast<std::size_t>(il)];
  const std::uint32_t eager_pieces = RoutedF16Pair(L) ? 2u : 0u;
  // Phase A predicted the block from its first slice's routes.
  if (!StorePrepare(*model_.expert_store(), static_cast<std::uint32_t>(el),
                    ids_, n_, layer_tables_, nullptr, nullptr, stream_,
                    eager_pieces)) {
    failed_ = true;
    return false;
  }
  return true;
}

// A pass longer than the workspaces (n > slice_), layer by layer: phase A
// runs each slice's attention and router in order (positions advance, so
// the recurrent state and the latent cache carry over as between passes),
// phase B prepares the streamed experts once over the whole pass, phase C
// runs each slice's experts, shared expert and residual update. The
// residual streams, FFN inputs and routes cover the pass; every other
// workspace holds one slice, so a sliced pass computes exactly what one
// unsliced pass would. A streamed pass reads its misses once per
// layer instead of once per slice-sized pass.
bool Decoder::RunTrunkSliced(std::uint32_t n) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const std::uint32_t k = c.n_expert_used;
  const std::uint32_t pos0 = pos_;
  struct Rows {
    float *h, *flat, *mixes, *pre, *post, *comb, *xn;
    std::uint16_t* x_half;
    std::int32_t* ids;
    float *weights, *y;
  } const full{h_,  flat_,   mixes_, pre_,     post_, comb_,
               xn_, x_half_, ids_,   weights_, y_};
  const bool y_spans_pass = scratch_->routed_rows > slice_;
  const std::uint32_t tail = n % slice_;
  const bool tail_is_prefill = tail == 0 || tail > kVerifyMax;
  const auto at = [&](std::uint32_t off, std::uint32_t len) {
    h_ = full.h + static_cast<std::size_t>(off) * kHc * dm;
    flat_ = full.flat + static_cast<std::size_t>(off) * kHc * dm;
    mixes_ = full.mixes + static_cast<std::size_t>(off) * kMixes;
    pre_ = full.pre + static_cast<std::size_t>(off) * kHc;
    post_ = full.post + static_cast<std::size_t>(off) * kHc;
    comb_ = full.comb + static_cast<std::size_t>(off) * kHc * kHc;
    xn_ = full.xn + static_cast<std::size_t>(off) * dm;
    x_half_ = full.x_half + static_cast<std::size_t>(off) * dm;
    ids_ = full.ids + static_cast<std::size_t>(off) * k;
    weights_ = full.weights + static_cast<std::size_t>(off) * k;
    y_ =
        y_spans_pass ? full.y + static_cast<std::size_t>(off) * k * dm : full.y;
    n_ = len;
    pos_ = pos0 + off;
  };
  const auto whole = [&] { at(0, n); };
  n_ = n;
  save_snaps_ = false;
  sliced_ = true;
  if (auto* store = model_.expert_store())
    store->Expect(0);
  pass_missed_ = false;
  bool ok = glm53_hc_init(x_, h_, dm, n_, stream_) == 0;
  bool flat_ready = false;
  for (std::uint32_t il = 0; ok && il < c.n_layer; ++il) {
    const LayerWeights& L = model_.layers()[il];
    const int li = static_cast<int>(il);
    const bool fuse_next = il + 1 < c.n_layer;
    for (std::uint32_t off = 0; ok && off < n; off += slice_) {
      at(off, std::min(slice_, n - off));
      const bool post_half_attn =
          n_ > kVerifyMax && HcFnAcceptsHalf(L.hc_ffn_fn);
      const auto is_f16 = [](const DeviceTensor& t) {
        return DenseF16(t.type, static_cast<std::uint32_t>(t.dims[1]),
                        static_cast<std::uint32_t>(t.dims[0]));
      };
      const bool attn_need_xn =
          L.is_mla ||
          !(is_f16(L.ssm_f_a) && is_f16(L.ssm_beta) && is_f16(L.ssm_g_a) &&
            is_f16(L.attn_q) && is_f16(L.attn_k) && is_f16(L.attn_v));
      const bool ffn_need_xn =
          !L.is_dense_ffn || !(is_f16(L.ffn_gate) && is_f16(L.ffn_up));
      ok = HcPre(L.hc_attn_fn, L.hc_attn_scale, L.hc_attn_base, L.attn_norm, li,
                 "hc_attn_pre", "attn_norm", flat_ready, attn_need_xn) &&
           (L.is_mla ? Mla(L, slot_[il], li) : Kda(L, slot_[il], li)) &&
           (post_half_attn
                ? glm53_hc_post_norm_half(
                      out_, h_, post_, comb_, h_,
                      reinterpret_cast<std::uint16_t*>(flat_), dm, n_,
                      c.rms_eps, stream_) == 0
                : glm53_hc_post_norm(out_, h_, post_, comb_, h_, flat_, dm, n_,
                                     c.rms_eps, stream_) == 0) &&
           HcPre(L.hc_ffn_fn, L.hc_ffn_scale, L.hc_ffn_base, L.ffn_norm, li,
                 "hc_ffn_pre", "ffn_norm", true, ffn_need_xn) &&
           (L.is_dense_ffn || Ffn(L, li, FfnPart::kRoute));
      // Predict the pass's reads incrementally from every slice before the
      // last: slice 0 starts the prefetch job and subsequent slices append
      // newly seen misses while later slices' attention runs (E20, E62).
      if (ok && off + slice_ < n && !L.is_dense_ffn && predict_ &&
          n >= kPrefillPredictTokens)
        PredictRoutes(li, off);
    }
    whole();
    ok = ok && (L.is_dense_ffn || PrepareExperts(li));
    const bool route_whole_pass = ok && y_spans_pass && tail_is_prefill &&
                                  !L.is_dense_ffn &&
                                  RoutedF16SkipsSliceBuffers(L);
    if (route_whole_pass) {
      ok = RoutedF16(L, model_.expert_layer(li) >= 0 ? layer_tables_ : nullptr,
                     nullptr);
    }
    const FfnPart ffn_part = L.is_dense_ffn     ? FfnPart::kAll
                             : route_whole_pass ? FfnPart::kCombine
                                                : FfnPart::kExperts;
    for (std::uint32_t off = 0; ok && off < n; off += slice_) {
      at(off, std::min(slice_, n - off));
      // HcPre wrote this slice's FP16 FFN input in phase A.
      x_half_ready_ = n_ > kVerifyMax;
      const bool post_half_ffn =
          fuse_next && n_ > kVerifyMax &&
          HcFnAcceptsHalf(model_.layers()[il + 1].hc_attn_fn);
      ok = Ffn(L, li, ffn_part) &&
           (post_half_ffn ? glm53_hc_post_norm_half(
                                out_, h_, post_, comb_, h_,
                                reinterpret_cast<std::uint16_t*>(flat_), dm, n_,
                                c.rms_eps, stream_) == 0
            : fuse_next ? glm53_hc_post_norm(out_, h_, post_, comb_, h_, flat_,
                                             dm, n_, c.rms_eps, stream_) == 0
                        : glm53_hc_post(out_, h_, post_, comb_, h_, dm, n_,
                                        stream_) == 0);
    }
    if (ok && dflash_ != nullptr && dflash_tap_of_[il] >= 0) {
      whole();
      ok = DflashTap(il, n);
    }
    flat_ready = fuse_next;
  }
  whole();
  sliced_ = false;
  ok = ok && glm53_hc_mean(h_, mean_, dm, n_, stream_) == 0 &&
       glm53_rmsnorm(mean_, F32(model_.output_norm()), xn_, dm, n_, c.rms_eps,
                     stream_) == 0;
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::RunTrunk(const std::int32_t* tokens, std::uint32_t n,
                       bool save_snaps) {
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  for (std::uint32_t i = 0; i < n; ++i) {
    model_.Embed(tokens[i],
                 embed_host_.data() + static_cast<std::size_t>(i) * dm);
  }
  if (hipMemcpyAsync(x_, embed_host_.data(),
                     static_cast<std::size_t>(n) * dm * sizeof(float),
                     hipMemcpyHostToDevice, stream_) != hipSuccess ||
      !ApplyInputRows(n)) {
    failed_ = true;
    return false;
  }
  return RunTrunkDeviceX(n, save_snaps);
}

bool Decoder::ApplyInputRows(std::uint32_t n) {
  const std::size_t dm = model_.config().d_model;
  for (const InputRows& rows : input_rows_) {
    const std::uint32_t begin = std::max(rows.position, pos_);
    const std::uint32_t end = std::min(rows.position + rows.count, pos_ + n);
    if (begin >= end)
      continue;
    if (hipMemcpyAsync(x_ + (begin - pos_) * dm,
                       rows.data + (begin - rows.position) * dm,
                       (end - begin) * dm * sizeof(float),
                       hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      return false;
    }
  }
  return true;
}

bool Decoder::RunMtp(const std::int32_t* tokens, const float* h_in,
                     std::uint32_t pos_start, std::uint32_t n,
                     bool compute_logits, float* h_out) {
  const Config& c = model_.config();
  const LayerWeights& L = model_.mtp();
  const std::uint32_t dm = c.d_model;
  const std::uint32_t saved_pos = pos_;
  const std::uint32_t saved_n = n_;
  pos_ = pos_start;
  n_ = n;
  for (std::uint32_t i = 0; i < n; ++i) {
    model_.Embed(tokens[i],
                 embed_host_.data() + static_cast<std::size_t>(i) * dm);
  }
  bool ok = hipMemcpyAsync(x_, embed_host_.data(),
                           static_cast<std::size_t>(n) * dm * sizeof(float),
                           hipMemcpyHostToDevice, stream_) == hipSuccess &&
            glm53_concat_norm(x_, F32(L.enorm), h_in, F32(L.hnorm), flat_, dm,
                              n, c.rms_eps, stream_) == 0 &&
            Matvec(L.eh_proj, flat_, cur_) &&
            glm53_rmsnorm(cur_, F32(L.attn_norm), xn_, dm, n, c.rms_eps,
                          stream_) == 0;
  if (!compute_logits && !tap_) {
    // Only the KV latent cache and indexer key/pool caches are read by later
    // DraftMtp calls; Q, attention, FFN and h_out are unused.
    const std::uint32_t lat = c.kv_lora_rank;
    const std::uint32_t ih = c.indexer_head_dim;
    const std::uint32_t kp = c.indexer_kpool;
    const bool prefill_half = n > kVerifyMax;
    float* rows =
        mla_cache_[mtp_slot_] != nullptr
            ? mla_cache_[mtp_slot_] + static_cast<std::size_t>(pos_) * lat
            : kv_;
    std::uint16_t* rows_f16 =
        mla_cache_f16_[mtp_slot_] + static_cast<std::size_t>(pos_) * lat;
    std::uint16_t* keys = idx_keys_[mtp_slot_];
    std::uint16_t* gates = idx_gates_[mtp_slot_];
    float* pooled = idx_pooled_[mtp_slot_];
    const std::uint32_t pools_before = pos_ / kp;
    const std::uint32_t pools_after = (pos_ + n) / kp;
    x_half_ready_ = false;
    ok =
        ok &&
        (!prefill_half ||
         glm53_to_half(xn_, x_half_, static_cast<std::uint64_t>(n) * dm,
                       stream_) == 0) &&
        MatvecHalf(L.attn_kv_a_mqa, x_half_, xn_, kv_) &&
        glm53_rmsnorm(kv_, F32(L.attn_kv_a_norm), rows, lat, n, c.rms_eps,
                      stream_) == 0 &&
        glm53_to_half(rows, rows_f16, static_cast<std::uint64_t>(n) * lat,
                      stream_) == 0 &&
        MatvecHalf(L.idx_k, x_half_, xn_, ik_) &&
        glm53_layernorm(ik_, F32(L.idx_k_norm), F32(L.idx_k_norm_b), ik_, ih, n,
                        c.norm_eps, stream_) == 0 &&
        glm53_to_half(ik_, keys + static_cast<std::size_t>(pos_) * ih,
                      static_cast<std::uint64_t>(n) * ih, stream_) == 0 &&
        MatvecHalf(L.idx_pool_gate, x_half_, xn_, ik_) &&
        glm53_to_half(ik_, gates + static_cast<std::size_t>(pos_) * ih,
                      static_cast<std::uint64_t>(n) * ih, stream_) == 0 &&
        glm53_kpool_pool(keys, gates, F32(L.idx_pool_ape), pooled, pools_before,
                         pools_after - pools_before, kp, ih, stream_) == 0;
  } else {
    const DeviceTensor& head_norm = L.shared_head_norm.ptr != nullptr
                                        ? L.shared_head_norm
                                        : model_.output_norm();
    const int mtp_il = static_cast<int>(c.n_layer);
    if (const int el = model_.expert_layer(mtp_il); el >= 0) {
      model_.expert_store()->Expect(static_cast<std::uint32_t>(el));
    }
    ok = ok && Mla(L, mtp_slot_, -1) &&
         glm53_add(out_, cur_, cur_, n * dm, stream_) == 0 &&
         glm53_rmsnorm(cur_, F32(L.ffn_norm), xn_, dm, n, c.rms_eps, stream_) ==
             0 &&
         Ffn(L, mtp_il) && glm53_add(out_, cur_, cur_, n * dm, stream_) == 0 &&
         glm53_rmsnorm(cur_, F32(head_norm), h_out, dm, n, c.rms_eps,
                       stream_) == 0;
    if (ok && compute_logits) {
      ok = scratch_->screen_head != nullptr
               ? glm53_screen_head(model_.output().type, scratch_->screen_head,
                                   model_.output().ptr, h_out, logits_,
                                   screen_idx_, screen_val_, c.n_vocab, dm,
                                   stream_) == 0
               : Matvec(model_.output(), h_out, logits_);
    }
  }
  pos_ = saved_pos;
  n_ = saved_n;
  if (!ok)
    failed_ = true;
  return ok;
}

bool Decoder::Forward(const std::int32_t* tokens, std::uint32_t n) {
  if (write_hook_ != nullptr && n > 0)
    write_hook_(write_hook_data_, pos_, pos_ + n);
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const bool can_graph = n == 1 && use_graph_ && !tap_ && !all_logits_;
  bool ok = true;
  if (can_graph) {
    model_.Embed(tokens[0], embed_host_.data());
    ok = hipMemcpyAsync(x_, embed_host_.data(), dm * sizeof(float),
                        hipMemcpyHostToDevice, stream_) == hipSuccess &&
         ApplyInputRows(1) &&
         hipMemcpyAsync(d_pos_, &pos_, sizeof(std::uint32_t),
                        hipMemcpyHostToDevice, stream_) == hipSuccess;
    if (ok && decode_graph_exec_ != nullptr) {
      ok = hipGraphLaunch(decode_graph_exec_, stream_) == hipSuccess;
      logit_rows_ = 1;
      // The replayed graph copies the selections; its host side did not run.
      if (dfly_ != nullptr) {
        dfly_tap_pos0_ = pos_;
        dfly_tap_rows_ = 1;
      }
      if (dflash_ != nullptr) {
        dflash_feat_pos0_ = pos_;
        dflash_feat_rows_ = 1;
      }
    } else if (ok && !graph_warmed_) {
      // Warmup token: ensures MMQ pool buffers are allocated before capture.
      use_d_pos_ = true;
      ok = RunTrunkDeviceX(1, false) && Matvec(model_.output(), xn_, logits_);
      use_d_pos_ = false;
      logit_rows_ = 1;
      if (ok && hipStreamSynchronize(stream_) == hipSuccess)
        graph_warmed_ = true;
    } else if (ok) {
      // Capture entire 45-layer trunk + LM head into one HIP graph.
      use_d_pos_ = true;
      hipGraph_t graph = nullptr;
      if (hipStreamBeginCapture(stream_, hipStreamCaptureModeThreadLocal) ==
          hipSuccess) {
        const bool cap_ok =
            RunTrunkDeviceX(1, false) && Matvec(model_.output(), xn_, logits_);
        if (hipStreamEndCapture(stream_, &graph) == hipSuccess && cap_ok &&
            graph != nullptr &&
            hipGraphInstantiate(&decode_graph_exec_, graph, nullptr, nullptr,
                                0) == hipSuccess) {
          (void)hipGraphDestroy(graph);
          ok = hipGraphLaunch(decode_graph_exec_, stream_) == hipSuccess;
        } else {
          if (graph != nullptr)
            (void)hipGraphDestroy(graph);
          use_graph_ = false;
          ok = RunTrunkDeviceX(1, false) &&
               Matvec(model_.output(), xn_, logits_);
        }
      } else {
        use_graph_ = false;
        ok = RunTrunkDeviceX(1, false) && Matvec(model_.output(), xn_, logits_);
      }
      use_d_pos_ = false;
      logit_rows_ = 1;
    }
  } else {
    ok = RunTrunk(tokens, n, /*save_snaps=*/false);
    // The LM head over every row, or the last one only.
    const std::uint32_t rows = all_logits_ ? n : 1;
    if (rows > scratch_->logits_rows_cap) {
      scratch_->logits =
          scratch_->Alloc(static_cast<std::size_t>(max_chunk_) * c.n_vocab);
      if (scratch_->logits == nullptr) {
        failed_ = true;
        return false;
      }
      scratch_->logits_rows_cap = max_chunk_;
      logits_ = scratch_->logits;
    }
    n_ = rows;
    ok = ok && Matvec(model_.output(),
                      xn_ + static_cast<std::size_t>(n - rows) * dm, logits_);
    Emit("result_output", -1, logits_, c.n_vocab);
    n_ = n;
    logit_rows_ = rows;
  }
  if (ok && mtp_enabled_) {
    const std::size_t row_bytes = static_cast<std::size_t>(dm) * sizeof(float);
    // The MTP block over the pass's rows, a slice at a time (its workspaces
    // hold one slice); its latent cache carries over between slices.
    const auto mtp = [&](const std::int32_t* t, std::uint32_t start,
                         std::uint32_t rows) {
      bool done = true;
      for (std::uint32_t off = 0; done && off < rows; off += slice_) {
        done = RunMtp(t + off,
                      scratch_->mtp_h + static_cast<std::size_t>(off) * dm,
                      start + off, std::min(slice_, rows - off),
                      /*compute_logits=*/false,
                      mean_ + static_cast<std::size_t>(off) * dm);
      }
      return done;
    };
    if (pos_ == 0) {
      if (n > 1) {
        ok = hipMemcpyAsync(scratch_->mtp_h, xn_,
                            static_cast<std::size_t>(n - 1) * row_bytes,
                            hipMemcpyDeviceToDevice, stream_) == hipSuccess &&
             mtp(tokens + 1, 0, n - 1);
      }
    } else {
      ok = hipMemcpyAsync(scratch_->mtp_h, pending_h_, row_bytes,
                          hipMemcpyDeviceToDevice, stream_) == hipSuccess;
      if (ok && n > 1) {
        ok = hipMemcpyAsync(scratch_->mtp_h + dm, xn_,
                            static_cast<std::size_t>(n - 1) * row_bytes,
                            hipMemcpyDeviceToDevice, stream_) == hipSuccess;
      }
      ok = ok && mtp(tokens, pos_ - 1, n);
    }
  }
  if (ok && spec_enabled_) {
    ok = hipMemcpyAsync(pending_h_, xn_ + static_cast<std::size_t>(n - 1) * dm,
                        static_cast<std::size_t>(dm) * sizeof(float),
                        hipMemcpyDeviceToDevice, stream_) == hipSuccess;
  }
  ok = ok && DflashInject(pos_, n);
  ok = ok && !failed_ && hipStreamSynchronize(stream_) == hipSuccess;
  if (ok) {
    mtp_drafted_step0_ = false;
    pos_ += n;
    history_.insert(history_.end(), tokens, tokens + n);
    last_logits_.resize(c.n_vocab);
    const float* last_row =
        logits_ + static_cast<std::size_t>(logit_rows_ - 1) * c.n_vocab;
    if (hipMemcpy(last_logits_.data(), last_row, c.n_vocab * sizeof(float),
                  hipMemcpyDeviceToHost) != hipSuccess) {
      failed_ = true;
      return false;
    }
  }
  return ok;
}

bool Decoder::DraftMtp(std::int32_t anchor, std::uint32_t max_drafts,
                       std::vector<std::int32_t>* out_drafts,
                       std::string* error, const DraftPicker* pick,
                       const DraftMore* more) {
  out_drafts->clear();
  mtp_drafted_step0_ = false;
  if (!mtp_enabled_ || pos_ == 0 || max_drafts == 0)
    return true;
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  float* h_cur = pending_h_;
  std::int32_t tok = anchor;
  float cum_p = 1.0F;
  for (std::uint32_t step = 0; step < max_drafts; ++step) {
    const std::uint32_t mtp_pos = pos_ - 1 + step;
    if (mtp_pos >= max_context_)
      break;
    float* h_next = (step & 1U) == 0 ? scratch_->mtp_h : scratch_->mtp_h + dm;
    const int need_prob =
        more != nullptr || (step + 1 < max_drafts && draft_min_p_ > 0.0F) ? 1
                                                                          : 0;
    std::int32_t best = 0;
    float prob = 1.0F;
    const bool screened = scratch_->screen_head != nullptr;
    if (screened || pick != nullptr) {
      const std::uint32_t top = glm53_screen_top();
      bool ok =
          RunMtp(&tok, h_cur, mtp_pos, 1, /*compute_logits=*/true, h_next);
      if (screened) {
        screen_ids_host_.resize(top);
        screen_vals_host_.resize(top);
        ok = ok &&
             hipMemcpyAsync(screen_ids_host_.data(), screen_idx_,
                            top * sizeof(std::int32_t), hipMemcpyDeviceToHost,
                            stream_) == hipSuccess &&
             hipMemcpyAsync(screen_vals_host_.data(), screen_val_,
                            top * sizeof(float), hipMemcpyDeviceToHost,
                            stream_) == hipSuccess;
      } else {
        draft_logits_.resize(c.n_vocab);
        ok = ok && hipMemcpyAsync(draft_logits_.data(), logits_,
                                  c.n_vocab * sizeof(float),
                                  hipMemcpyDeviceToHost, stream_) == hipSuccess;
      }
      if (!ok || hipStreamSynchronize(stream_) != hipSuccess) {
        if (error)
          *error = "glm53: MTP draft forward failed";
        return false;
      }
      if (!screened) {
        // The full row's largest logits, as the screen would give them.
        constexpr std::size_t kHostTop = 64;
        std::vector<std::pair<float, std::int32_t>> top_rows(kHostTop);
        std::vector<std::pair<float, std::int32_t>> all(c.n_vocab);
        for (std::uint32_t i = 0; i < c.n_vocab; ++i)
          all[i] = {draft_logits_[i], static_cast<std::int32_t>(i)};
        std::partial_sort_copy(all.begin(), all.end(), top_rows.begin(),
                               top_rows.end(), std::greater<>());
        screen_ids_host_.resize(kHostTop);
        screen_vals_host_.resize(kHostTop);
        for (std::size_t i = 0; i < kHostTop; ++i) {
          screen_vals_host_[i] = top_rows[i].first;
          screen_ids_host_[i] = top_rows[i].second;
        }
      }
      const std::size_t n = screen_ids_host_.size();
      if (pick != nullptr) {
        best = (*pick)(screen_ids_host_.data(), screen_vals_host_.data(), n,
                       &prob);
      } else {
        // Argmax of the exactly re-scored candidates; confidence is its
        // softmax probability among them.
        std::size_t arg = 0;
        for (std::size_t i = 1; i < n; ++i) {
          if (screen_vals_host_[i] > screen_vals_host_[arg])
            arg = i;
        }
        best = screen_ids_host_[arg];
        double total = 0.0;
        for (std::size_t i = 0; i < n; ++i) {
          total += std::exp(static_cast<double>(screen_vals_host_[i] -
                                                screen_vals_host_[arg]));
        }
        prob = static_cast<float>(1.0 / total);
      }
    } else if (!RunMtp(&tok, h_cur, mtp_pos, 1, /*compute_logits=*/true,
                       h_next) ||
               glm53_draft_argmax(logits_, c.n_vocab, need_prob,
                                  argmax_scratch_, argmax_idx_, argmax_prob_,
                                  stream_) != 0 ||
               hipMemcpyAsync(&best, argmax_idx_, sizeof(best),
                              hipMemcpyDeviceToHost, stream_) != hipSuccess ||
               (need_prob &&
                hipMemcpyAsync(&prob, argmax_prob_, sizeof(prob),
                               hipMemcpyDeviceToHost, stream_) != hipSuccess) ||
               hipStreamSynchronize(stream_) != hipSuccess) {
      if (error)
        *error = "glm53: MTP draft forward failed";
      return false;
    }
    if (step == 0) {
      mtp_drafted_step0_ = true;
      mtp_drafted_tok0_ = anchor;
      mtp_drafted_pos0_ = mtp_pos;
    }
    out_drafts->push_back(best);
    if (more != nullptr) {
      if (!(*more)(prob))
        break;
    } else if (need_prob) {
      cum_p *= prob;
      if (cum_p < draft_min_p_)
        break;
    }
    tok = best;
    h_cur = h_next;
  }
  return true;
}

bool Decoder::VerifyTokens(const std::int32_t* tokens, std::size_t count,
                           std::string* error) {
  if (count == 0 || count > kVerifyMax || pos_ + count > max_context_) {
    if (error)
      *error = "glm53: invalid verify token count";
    return false;
  }
  if (scratch_->verify_logits == nullptr) {
    if (error)
      *error = "glm53: verify scratch not allocated";
    return false;
  }
  if (write_hook_ != nullptr)
    write_hook_(write_hook_data_, pos_,
                pos_ + static_cast<std::uint32_t>(count));
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const auto n = static_cast<std::uint32_t>(count);
  bool ok = RunTrunk(tokens, n, /*save_snaps=*/true);
  if (ok && spec_enabled_) {
    ok = hipMemcpyAsync(scratch_->verify_h, xn_,
                        static_cast<std::size_t>(n) * dm * sizeof(float),
                        hipMemcpyDeviceToDevice, stream_) == hipSuccess;
  }
  n_ = n;
  ok = ok && Matvec(model_.output(), xn_, scratch_->verify_logits);
  pass_logits_.resize(static_cast<std::size_t>(n) * c.n_vocab);
  ok = ok &&
       hipMemcpyAsync(pass_logits_.data(), scratch_->verify_logits,
                      pass_logits_.size() * sizeof(float),
                      hipMemcpyDeviceToHost, stream_) == hipSuccess &&
       hipStreamSynchronize(stream_) == hipSuccess;
  if (!ok) {
    failed_ = true;
    if (error)
      *error = "glm53: verify forward failed";
    return false;
  }
  pending_verify_tokens_.assign(tokens, tokens + count);
  return true;
}

const float* Decoder::PassLogits(std::uint32_t index) const {
  return pass_logits_.data() +
         static_cast<std::size_t>(index) * model_.config().n_vocab;
}

bool Decoder::Keep(std::uint32_t kept, std::string* error) {
  const auto k = static_cast<std::uint32_t>(pending_verify_tokens_.size());
  if (kept == 0 || kept > k) {
    if (error)
      *error = "glm53: invalid Keep count";
    return false;
  }
  const Config& c = model_.config();
  const std::uint32_t dm = c.d_model;
  const std::uint32_t di = c.kda_d_inner();
  if (kept < k) {
    const std::uint64_t kda_floats =
        static_cast<std::uint64_t>(c.n_head) * c.kda_head_dim * c.kda_head_dim;
    const std::uint64_t conv_1_floats = static_cast<std::uint64_t>(3) * di;
    const std::uint64_t conv_snap_stride =
        static_cast<std::uint64_t>(kVerifyMax - 1) * 3 * di;
    const std::uint32_t snap_idx = kept - 1;
    // Exclusive scratch: swap the 34 x 4 MiB KDA state pointers in O(1)
    // instead of copying 136 MiB on the GPU, then roll back only conv_state.
    if (scratch_.use_count() == 1 && !tap_) {
      for (std::size_t s = 0; s < kda_state_.size(); ++s) {
        std::swap(kda_state_[s], scratch_->kda_state_snaps[s][snap_idx]);
      }
      if (decode_graph_exec_ != nullptr) {
        (void)hipGraphExecDestroy(decode_graph_exec_);
        decode_graph_exec_ = nullptr;
      }
    } else {
      const std::size_t kda_bytes = kda_floats * sizeof(float);
      for (std::size_t s = 0; s < kda_state_.size(); ++s) {
        if (hipMemcpyAsync(kda_state_[s],
                           scratch_->kda_state_snaps[s][snap_idx], kda_bytes,
                           hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
          if (error)
            *error = "glm53: KDA rollback copy failed";
          return false;
        }
      }
    }
    if (conv_dst_ptrs_ != nullptr && conv_src_ptrs_ != nullptr) {
      if (glm53_kda_rollback(nullptr, nullptr, 0, conv_dst_ptrs_,
                             conv_src_ptrs_, conv_1_floats, conv_snap_stride,
                             static_cast<std::uint32_t>(kda_state_.size()),
                             snap_idx, stream_) != 0) {
        if (error)
          *error = "glm53: conv rollback kernel failed";
        return false;
      }
    } else {
      const std::size_t conv_1_bytes = conv_1_floats * sizeof(float);
      for (std::size_t s = 0; s < kda_state_.size(); ++s) {
        const float* cs = scratch_->conv_state_snaps[s];
        for (std::size_t qkv = 0; qkv < 3; ++qkv) {
          const float* src =
              cs + qkv * conv_snap_stride + snap_idx * conv_1_floats;
          float* dst = conv_state_[s] + qkv * conv_1_floats;
          if (hipMemcpyAsync(dst, src, conv_1_bytes, hipMemcpyDeviceToDevice,
                             stream_) != hipSuccess) {
            if (error)
              *error = "glm53: conv rollback copy failed";
            return false;
          }
        }
      }
    }
  }
  if (spec_enabled_ && !mtp_enabled_) {
    if (hipMemcpyAsync(
            pending_h_,
            scratch_->verify_h + static_cast<std::size_t>(kept - 1) * dm,
            static_cast<std::size_t>(dm) * sizeof(float),
            hipMemcpyDeviceToDevice, stream_) != hipSuccess) {
      if (error)
        *error = "glm53: frontier copy after Keep failed";
      return false;
    }
  }
  if (mtp_enabled_) {
    const std::size_t row_bytes = static_cast<std::size_t>(dm) * sizeof(float);
    const bool skip_step0 = mtp_drafted_step0_ &&
                            mtp_drafted_tok0_ == pending_verify_tokens_[0] &&
                            mtp_drafted_pos0_ == pos_ - 1;
    mtp_drafted_step0_ = false;
    bool ok = true;
    if (skip_step0) {
      if (kept > 1) {
        ok = RunMtp(pending_verify_tokens_.data() + 1, scratch_->verify_h, pos_,
                    kept - 1, /*compute_logits=*/false, mean_);
      }
    } else {
      ok = hipMemcpyAsync(scratch_->mtp_h, pending_h_, row_bytes,
                          hipMemcpyDeviceToDevice, stream_) == hipSuccess;
      if (ok && kept > 1) {
        ok = hipMemcpyAsync(scratch_->mtp_h + dm, scratch_->verify_h,
                            static_cast<std::size_t>(kept - 1) * row_bytes,
                            hipMemcpyDeviceToDevice, stream_) == hipSuccess;
      }
      ok = ok && RunMtp(pending_verify_tokens_.data(), scratch_->mtp_h,
                        pos_ - 1, kept, /*compute_logits=*/false, mean_);
    }
    ok = ok && hipMemcpyAsync(
                   pending_h_,
                   scratch_->verify_h + static_cast<std::size_t>(kept - 1) * dm,
                   row_bytes, hipMemcpyDeviceToDevice, stream_) == hipSuccess;
    if (!ok) {
      if (error)
        *error = "glm53: MTP sync after Keep failed";
      return false;
    }
  }
  // The kept rows' features enter the drafter's context (the rejected rows'
  // ring slots still hold positions inside the window).
  if (!DflashInject(pos_, kept)) {
    if (error)
      *error = "glm53: DFlash2 context after Keep failed";
    return false;
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error)
      *error = "glm53: Keep stream sync failed";
    return false;
  }
  history_.insert(history_.end(), pending_verify_tokens_.begin(),
                  pending_verify_tokens_.begin() + kept);
  last_logits_.assign(PassLogits(kept - 1), PassLogits(kept - 1) + c.n_vocab);
  pos_ += kept;
  pending_verify_tokens_.clear();
  return true;
}

bool Decoder::Reset(std::string* error) {
  const Config& c = model_.config();
  const std::size_t conv_bytes =
      static_cast<std::size_t>(3) * 3 * c.kda_d_inner() * sizeof(float);
  const std::size_t state_bytes = static_cast<std::size_t>(c.n_head) *
                                  c.kda_head_dim * c.kda_head_dim *
                                  sizeof(float);
  for (float* p : conv_state_) {
    if (hipMemsetAsync(p, 0, conv_bytes, stream_) != hipSuccess) {
      if (error)
        *error = "glm53: failed to clear conv state";
      return false;
    }
  }
  for (float* p : kda_state_) {
    if (hipMemsetAsync(p, 0, state_bytes, stream_) != hipSuccess) {
      if (error)
        *error = "glm53: failed to clear KDA state";
      return false;
    }
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error)
      *error = "glm53: reset stream sync failed";
    return false;
  }
  pos_ = 0;
  failed_ = false;
  mtp_drafted_step0_ = false;
  dfly_tap_rows_ = 0;
  dflash_feat_rows_ = 0;
  dflash_first_ = dflash_valid_ = 0;
  history_.clear();
  last_logits_.clear();
  return true;
}

std::int32_t* Decoder::BeginRestore(std::uint32_t n) {
  history_.assign(n, 0);
  pos_ = n;
  failed_ = false;
  mtp_drafted_step0_ = false;
  dfly_tap_rows_ = 0;
  dflash_feat_rows_ = 0;
  dflash_first_ = dflash_valid_ = 0;
  return history_.data();
}

bool Decoder::FinishRestore(std::string* error) {
  const Config& c = model_.config();
  const std::uint32_t lat = c.kv_lora_rank;
  const std::uint32_t ih = c.indexer_head_dim;
  const std::uint32_t kp = c.indexer_kpool;
  const std::uint32_t n_pools = pos_ / kp;
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (!c.is_mla[il])
      continue;
    const std::uint32_t slot = slot_[il];
    const LayerWeights& L = model_.layers()[il];
    if (pos_ > 0 && mla_cache_[slot] != nullptr &&
        glm53_to_half(mla_cache_[slot], mla_cache_f16_[slot],
                      static_cast<std::uint64_t>(pos_) * lat, stream_) != 0) {
      if (error)
        *error = "glm53: restore FP16 MLA cache rebuild failed";
      return false;
    }
    if (n_pools > 0 &&
        glm53_kpool_pool(idx_keys_[slot], idx_gates_[slot], F32(L.idx_pool_ape),
                         idx_pooled_[slot], 0, n_pools, kp, ih, stream_) != 0) {
      if (error)
        *error = "glm53: restore indexer pool rebuild failed";
      return false;
    }
  }
  if (mtp_enabled_ && pos_ > 1) {
    const std::uint32_t mtp_rows = pos_ - 1;
    const std::uint32_t mtp_pools = mtp_rows / kp;
    const LayerWeights& L = model_.mtp();
    if (mla_cache_[mtp_slot_] != nullptr &&
        glm53_to_half(mla_cache_[mtp_slot_], mla_cache_f16_[mtp_slot_],
                      static_cast<std::uint64_t>(mtp_rows) * lat,
                      stream_) != 0) {
      if (error)
        *error = "glm53: restore MTP FP16 cache rebuild failed";
      return false;
    }
    if (mtp_pools > 0 &&
        glm53_kpool_pool(idx_keys_[mtp_slot_], idx_gates_[mtp_slot_],
                         F32(L.idx_pool_ape), idx_pooled_[mtp_slot_], 0,
                         mtp_pools, kp, ih, stream_) != 0) {
      if (error)
        *error = "glm53: restore MTP indexer pool rebuild failed";
      return false;
    }
  }
  if (hipStreamSynchronize(stream_) != hipSuccess) {
    if (error)
      *error = "glm53: restore stream sync failed";
    return false;
  }
  return true;
}

bool Decoder::Step(std::int32_t token, std::string* error) {
  return Prefill(&token, 1, error);
}

bool Decoder::Prefill(const std::int32_t* tokens, std::size_t count,
                      std::string* error) {
  if (pos_ + count > max_context_) {
    if (error)
      *error = "glm53: context full";
    return false;
  }
  for (std::size_t done = 0; done < count;) {
    const auto n = static_cast<std::uint32_t>(
        std::min<std::size_t>(count - done, max_chunk_));
    if (!Forward(tokens + done, n)) {
      if (error)
        *error = "glm53: forward failed";
      return false;
    }
    done += n;
  }
  return true;
}

bool Decoder::Logits(std::vector<float>* out, std::string* error) const {
  out->resize(static_cast<std::size_t>(logit_rows_) * model_.config().n_vocab);
  if (hipMemcpy(out->data(), logits_, out->size() * sizeof(float),
                hipMemcpyDeviceToHost) != hipSuccess) {
    if (error)
      *error = "glm53: logits copy failed";
    return false;
  }
  return true;
}

}  // namespace gufo::models::glm53
