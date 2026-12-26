#ifndef GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_
#define GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_

// Single-sequence forward of the GLM-5.3 Flash trunk over resident weights,
// one token (decode) or a chunk of consecutive tokens (prefill) at a time.
// MLA layers attend the k-pool indexer's selection: the top indexer_top_k /
// kpool complete pools and the incomplete last one.

#include <hip/hip_runtime_api.h>

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <memory>
#include <string>
#include <vector>

#include "runtime/glm53_model.hpp"

namespace gufo::models::glm53 {

struct DecoderScratch {
  static constexpr std::uint32_t kVerifyMax = 8;

  ~DecoderScratch();
  static std::shared_ptr<DecoderScratch> Create(
      const Model& model, std::uint32_t max_context, std::uint32_t max_chunk,
      std::string* error, bool enable_verify = false, std::uint32_t slice = 0,
      gufo::hip::BufferSink* counting = nullptr);

  float* Alloc(std::size_t floats);

  gufo::hip::BufferSink* counting = nullptr;

  std::uint32_t max_chunk = 1;
  // Tokens the attention and FFN workspaces hold: a longer pass runs each
  // layer in slices of this size (Decoder::RunTrunkSliced). max_chunk when
  // Create's slice is 0 or larger.
  std::uint32_t slice = 1;
  std::uint32_t routed_rows = 1;
  std::uint32_t pool_stride = 0;
  std::uint32_t max_cells = 0;
  bool failed = false;
  std::vector<void*> owned;
  std::vector<void*> owned_host;

  float *x = nullptr, *h = nullptr, *flat = nullptr, *mixes = nullptr;
  float *pre = nullptr, *post = nullptr, *comb = nullptr;
  float *cur = nullptr, *xn = nullptr, *out = nullptr;
  float *q = nullptr, *k = nullptr, *v = nullptr;
  float *qc = nullptr, *kc = nullptr, *vc = nullptr;
  float *lr = nullptr, *f = nullptr, *g = nullptr, *g2 = nullptr;
  float *beta = nullptr, *o = nullptr, *gated = nullptr;
  void* kda_scratch = nullptr;
  float *qa = nullptr, *qabs = nullptr, *kv = nullptr, *scores = nullptr;
  float *lat = nullptr, *vout = nullptr;
  float *ik = nullptr, *iq = nullptr, *iw = nullptr, *pool_scores = nullptr;
  std::int32_t* cells = nullptr;
  std::uint32_t* n_cells = nullptr;
  float *router = nullptr, *weights = nullptr;
  std::int32_t* ids = nullptr;
  float *gate = nullptr, *up = nullptr, *act = nullptr, *sh_act = nullptr,
        *y = nullptr;
  float *shared = nullptr, *mean = nullptr, *logits = nullptr;
  std::size_t logits_rows_cap = 0;
  std::uint16_t *x_half = nullptr, *mid_half = nullptr;
  std::int32_t *plan_rows = nullptr, *plan_bounds = nullptr;
  std::int32_t* plan_tiles = nullptr;
  std::int32_t* expert_plan = nullptr;
  float* ones = nullptr;

  // Verify / MTP scratch (allocated when enable_verify is true).
  std::vector<std::array<float*, kVerifyMax - 1>>
      kda_state_snaps;                   // [n_kda][kVerifyMax-1] x [64*128*128]
  std::vector<float*> conv_state_snaps;  // [n_kda] x [(kVerifyMax-1)*3*3*di]
  float* mtp_h = nullptr;                // [max_chunk][d_model]
  float* verify_h = nullptr;             // [kVerifyMax][d_model]
  float* verify_logits = nullptr;        // [kVerifyMax][n_vocab]
  // Draft screening copy of the output head (E43); null when disabled.
  void* screen_head = nullptr;
  // Decided from the model alone, so a counted load sees the same answer.
  bool screens_drafts = false;
};

class Decoder {
public:
  /// Called with a device pointer to `count` floats after each named step;
  /// `layer` is -1 outside the trunk layers. The stream is synchronized.
  using Tap = std::function<void(const char* name, int layer,
                                 const float* device, std::size_t count)>;

  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static constexpr std::uint32_t kVerifyMax = DecoderScratch::kVerifyMax;

  /// `max_chunk` bounds the tokens per forward (scratch scales with it).
  /// `shared_scratch` may be shared across serial sessions to avoid
  /// duplicating prefill buffers. `enable_mtp` turns speculative decoding on:
  /// verify passes and rollback, drafted by blk.45 when the model loaded it
  /// and by the model's DFly2 drafter when it has one.
  static std::unique_ptr<Decoder> Create(
      const Model& model, std::uint32_t max_context, std::string* error,
      std::uint32_t max_chunk = 256,
      std::shared_ptr<DecoderScratch> shared_scratch = nullptr,
      bool enable_mtp = false, std::uint32_t slice = 0,
      gufo::hip::BufferSink* counting = nullptr);

  /// Runs `token` at the next position; the logits stay on the device.
  bool Step(std::int32_t token, std::string* error);
  /// Runs `count` tokens at the next positions, in chunks of max_chunk.
  bool Prefill(const std::int32_t* tokens, std::size_t count,
               std::string* error);

  // Speculative decoding (MTP blk.45 + KDA verify/rollback).
  /// Chooses a draft token from the MTP head's largest logits (`count`
  /// candidates, in no particular order); returns the token and sets
  /// *confidence for the draft-length rule.
  using DraftPicker =
      std::function<std::int32_t(const std::int32_t* ids, const float* logits,
                                 std::size_t count, float* confidence)>;
  /// After each draft, with its confidence: whether to draft another.
  using DraftMore = std::function<bool(float confidence)>;
  /// Drafts up to max_drafts tokens after `anchor`: the MTP argmax, or the
  /// picker's choice from the host logits when `pick` is set. Stops early by
  /// `more`, or else by GLM53_DRAFT_MIN_P on the cumulative confidence.
  bool DraftMtp(std::int32_t anchor, std::uint32_t max_drafts,
                std::vector<std::int32_t>* out_drafts, std::string* error,
                const DraftPicker* pick = nullptr,
                const DraftMore* more = nullptr);
  /// DFly2 block drafts after `anchor` (the token at position()): up to
  /// max_drafts argmax tokens, each with its probability passed to `more`
  /// (or, without it, while their product stays at least GLM53_DFLY_MIN_P).
  /// Drafts nothing when the taps of the frontier are missing (a restored
  /// session's first step).
  bool DraftDfly(std::int32_t anchor, std::uint32_t max_drafts,
                 std::vector<std::int32_t>* out_drafts, std::string* error,
                 const DraftMore* more = nullptr);
  /// DFlash2 block drafts after `anchor` (the token at position()): up to
  /// max_drafts (at most 7) tokens on a path through the selector's
  /// candidates, the first-largest score of each or the picker's choice
  /// among them (the 16 candidates and their scores after the previous
  /// choice). Each confidence goes to `more` (or, without it, drafting stops
  /// once their product falls below GLM53_DFLASH_MIN_P). The context is every
  /// committed position since the last reset or restore, within the
  /// drafter's window.
  bool DraftDflash(std::int32_t anchor, std::uint32_t max_drafts,
                   std::vector<std::int32_t>* out_drafts, std::string* error,
                   const DraftPicker* pick = nullptr,
                   const DraftMore* more = nullptr);
  bool VerifyTokens(const std::int32_t* tokens, std::size_t count,
                    std::string* error);
  [[nodiscard]] const float* PassLogits(std::uint32_t index) const;
  bool Keep(std::uint32_t kept, std::string* error);
  [[nodiscard]] bool mtp_enabled() const noexcept { return mtp_enabled_; }
  [[nodiscard]] bool dfly_enabled() const noexcept { return dfly_ != nullptr; }
  [[nodiscard]] bool dflash_enabled() const noexcept {
    return dflash_ != nullptr;
  }
  [[nodiscard]] bool spec_enabled() const noexcept { return spec_enabled_; }
  [[nodiscard]] void* MtpKvRows() const {
    if (!mtp_enabled_)
      return nullptr;
    return mla_cache_.at(mtp_slot_) != nullptr
               ? static_cast<void*>(mla_cache_.at(mtp_slot_))
               : static_cast<void*>(mla_cache_f16_.at(mtp_slot_));
  }
  [[nodiscard]] void* MtpIdxKeyRows() const {
    return mtp_enabled_ ? idx_keys_.at(mtp_slot_) : nullptr;
  }
  [[nodiscard]] void* MtpIdxGateRows() const {
    return mtp_enabled_ ? idx_gates_.at(mtp_slot_) : nullptr;
  }
  [[nodiscard]] void* PendingH() const noexcept { return pending_h_; }
  /// Called after a restore: the frontier's indexer taps are not part of the
  /// saved state, so DFly2 waits for the next pass.
  void ForgetTaps() noexcept {
    dfly_tap_rows_ = 0;
    dflash_feat_rows_ = 0;
    dflash_first_ = dflash_valid_ = pos_;
  }
  /// Copies the logits of the last token run, or of every token of the last
  /// chunk when all_logits is set (token-major, n_vocab floats each).
  bool Logits(std::vector<float>* out, std::string* error) const;

  /// Device rows [count][d_model] which replace the token embeddings of
  /// positions [position, position + count) in the trunk; the MTP layer
  /// keeps the token embeddings. The caller keeps `data` alive while set.
  struct InputRows {
    std::uint32_t position{0};
    std::uint32_t count{0};
    const float* data{nullptr};
  };
  void set_input_rows(std::vector<InputRows> rows) {
    input_rows_ = std::move(rows);
  }

  /// Taps receive token-major data for every token of the chunk.
  void set_tap(Tap tap) { tap_ = std::move(tap); }
  void set_all_logits(bool all) { all_logits_ = all; }
  [[nodiscard]] std::uint32_t position() const noexcept { return pos_; }
  [[nodiscard]] hipStream_t stream() const noexcept { return stream_; }

  // Session & continuation cache support.
  using WriteHook = void (*)(void* data, std::uint32_t first,
                             std::uint32_t end);
  void SetWriteHook(WriteHook hook, void* data) noexcept {
    write_hook_ = hook;
    write_hook_data_ = data;
  }
  bool Reset(std::string* error);
  std::int32_t* BeginRestore(std::uint32_t n);
  bool FinishRestore(std::string* error);

  [[nodiscard]] const std::vector<std::int32_t>& History() const noexcept {
    return history_;
  }
  [[nodiscard]] std::vector<float>& LastLogits() noexcept {
    return last_logits_;
  }
  [[nodiscard]] const std::vector<float>& LastLogits() const noexcept {
    return last_logits_;
  }
  [[nodiscard]] std::uint32_t n_mla_layers() const noexcept {
    return static_cast<std::uint32_t>(mla_cache_.size());
  }
  [[nodiscard]] std::uint32_t n_kda_layers() const noexcept {
    return static_cast<std::uint32_t>(kda_state_.size());
  }
  [[nodiscard]] void* MlaKvRows(std::uint32_t mla_idx) const {
    return mla_cache_.at(mla_idx) != nullptr
               ? static_cast<void*>(mla_cache_.at(mla_idx))
               : static_cast<void*>(mla_cache_f16_.at(mla_idx));
  }
  [[nodiscard]] void* IdxKeyRows(std::uint32_t mla_idx) const {
    return idx_keys_.at(mla_idx);
  }
  [[nodiscard]] void* IdxGateRows(std::uint32_t mla_idx) const {
    return idx_gates_.at(mla_idx);
  }
  [[nodiscard]] void* KdaState(std::uint32_t kda_idx) const {
    return kda_state_.at(kda_idx);
  }
  [[nodiscard]] void* KdaConv(std::uint32_t kda_idx) const {
    return conv_state_.at(kda_idx);
  }

private:
  explicit Decoder(const Model& model) : model_(model) {}

  float* Alloc(std::size_t floats);
  bool OpenStreams(std::string* error);
  bool Forward(const std::int32_t* tokens, std::uint32_t n);
  bool RunTrunk(const std::int32_t* tokens, std::uint32_t n, bool save_snaps);
  bool ApplyInputRows(std::uint32_t n);
  bool RunTrunkDeviceX(std::uint32_t n, bool save_snaps);
  bool RunTrunkSliced(std::uint32_t n);
  bool AllocDflash();
  /// After trunk block il of a pass of n_ rows (h_ holding all of them): the
  /// stream mean of the rows the drafter's context can still read.
  bool DflashTap(std::uint32_t il, std::uint32_t pass_rows);
  /// Injects the tapped features of pass rows [0, n) at positions pos0 + r.
  bool DflashInject(std::uint32_t pos0, std::uint32_t n);
  bool RunMtp(const std::int32_t* tokens, const float* h_in,
              std::uint32_t pos_start, std::uint32_t n, bool compute_logits,
              float* h_out);
  bool Matvec(const DeviceTensor& w, const float* x, float* y);
  bool MatvecHalf(const DeviceTensor& w, const std::uint16_t* xh,
                  const float* xf, float* y);
  bool Grouped(const DeviceTensor& w, const float* x, float* y, int M, int K,
               int groups);
  bool BoundRoutedGrid();
  bool RoutedF16Pair(const LayerWeights& L) const;
  bool RoutedF16SkipsSliceBuffers(const LayerWeights& L) const;
  struct ExpertWeights {
    const void *gate, *up, *down;
    const void* const* gate_table;
    const void* const* up_table;
    const void* const* down_table;
  };
  static ExpertWeights Experts(const LayerWeights& L,
                               const void* const* tables);
  bool RoutedF16(const LayerWeights& L, const void* const* tables,
                 const std::int32_t* plan_ids = nullptr, bool wait_down = true);
  bool Routed(const DeviceTensor& w, const float* x, const std::int32_t* ids,
              float* y, int M, int K, int tokens, int used, int n_expert = 0);
  bool HcPre(const DeviceTensor& fn, const DeviceTensor& scale,
             const DeviceTensor& base, const DeviceTensor& norm, int il,
             const char* pre_name, const char* norm_name,
             bool flat_ready = false, bool need_xn = true);
  bool Kda(const LayerWeights& L, std::uint32_t slot, int il);
  bool Mla(const LayerWeights& L, std::uint32_t slot, int il);
  bool Indexer(const LayerWeights& L, std::uint32_t slot, int il);
  void TapSelection(int il);
  bool AllocDfly();
  bool DflyCorrect(std::uint32_t k, std::int32_t prev, std::int32_t* best,
                   float* prob);
  // Ffn runs the whole block; a sliced pass runs kRoute per slice, then
  // PrepareExperts once over the pass, then kExperts per slice (kCombine
  // when RoutedF16 already ran over the whole pass).
  enum class FfnPart { kAll, kRoute, kExperts, kCombine };
  bool Ffn(const LayerWeights& L, int il, FfnPart part = FfnPart::kAll);
  bool PrepareExperts(int il);
  void PredictRoutes(int il, std::uint32_t off);
  bool ExpertGemv(const LayerWeights& L, const void* const* tables,
                  const std::int32_t* ids, int zero_dropped,
                  bool wait_down = false);
  void PredictNext(int il, bool misses_now);
  void PredictLayer(int il);
  void Emit(const char* name, int layer, const float* p, std::size_t n);

  const Model& model_;
  hipStream_t stream_ = nullptr;
  hipStream_t side_stream_ = nullptr;
  hipEvent_t ev_norm_ = nullptr;
  hipEvent_t ev_shexp_ = nullptr;
  std::uint32_t max_context_ = 0;
  std::uint32_t pos_ = 0;
  std::uint32_t max_chunk_ = 1;
  std::uint32_t slice_ = 1;        // workspace rows (DecoderScratch::slice)
  std::uint32_t n_ = 1;            // tokens in the current chunk
  std::uint32_t logit_rows_ = 1;   // rows held in logits_
  std::uint32_t pool_stride_ = 0;  // pool_scores_ row stride
  bool all_logits_ = false;
  std::vector<InputRows> input_rows_;
  Tap tap_;
  bool failed_ = false;
  gufo::hip::BufferSink* counting_ = nullptr;
  std::vector<void*> owned_;

  // Per-layer state: KDA layers own conv windows and the recurrent state,
  // MLA layers a latent cache.
  std::vector<std::uint32_t> slot_;
  std::vector<float*> conv_state_;             // [3 (q, k, v)][3][d_inner]
  std::vector<float*> kda_state_;              // [heads][128][128]
  std::vector<float*> mla_cache_;              // [max_context][kv_lora_rank]
  std::vector<std::uint16_t*> mla_cache_f16_;  // FP16 copy for WMMA prefill
  // k-pool indexer per MLA layer: normalized keys and gate logits per token,
  // pooled keys per complete pool.
  std::vector<std::uint16_t*>
      idx_keys_;  // [max_context][indexer_head_dim] FP16
  std::vector<std::uint16_t*>
      idx_gates_;                   // [max_context][indexer_head_dim] FP16
  std::vector<float*> idx_pooled_;  // [max_context / kpool][indexer_head_dim]

  std::shared_ptr<DecoderScratch> scratch_;
  // Convenience aliases into scratch_ (owned by scratch_).
  float *x_ = nullptr, *h_ = nullptr, *flat_ = nullptr, *mixes_ = nullptr;
  float *pre_ = nullptr, *post_ = nullptr, *comb_ = nullptr;
  float *cur_ = nullptr, *xn_ = nullptr, *out_ = nullptr;
  float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;
  float *qc_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
  float *lr_ = nullptr, *f_ = nullptr, *g_ = nullptr, *g2_ = nullptr;
  float *beta_ = nullptr, *o_ = nullptr, *gated_ = nullptr;
  void* kda_scratch_ = nullptr;
  float *qa_ = nullptr, *qabs_ = nullptr, *kv_ = nullptr, *scores_ = nullptr;
  float *lat_ = nullptr, *vout_ = nullptr;
  float *ik_ = nullptr, *iq_ = nullptr, *iw_ = nullptr, *pool_scores_ = nullptr;
  std::int32_t* cells_ = nullptr;
  std::uint32_t* n_cells_ = nullptr;
  std::uint32_t max_cells_ = 0;
  float *router_ = nullptr, *weights_ = nullptr;
  std::int32_t* ids_ = nullptr;
  float *gate_ = nullptr, *up_ = nullptr, *act_ = nullptr, *sh_act_ = nullptr,
        *y_ = nullptr;
  float *shared_ = nullptr, *mean_ = nullptr, *logits_ = nullptr;
  std::uint16_t *x_half_ = nullptr, *mid_half_ = nullptr;
  std::int32_t *plan_rows_ = nullptr, *plan_bounds_ = nullptr;
  std::int32_t* plan_tiles_ = nullptr;
  std::int32_t* expert_plan_ = nullptr;
  float* ones_ = nullptr;  // unit combine weights, max_chunk_ * k
  std::vector<float> embed_host_;
  std::vector<std::int32_t> ids_host_;
  std::vector<unsigned> expert_rows_;
  bool mtp_enabled_ = false;
  bool spec_enabled_ = false;  // verify passes, rollback and pending_h_
  bool save_snaps_ = false;
  bool x_half_ready_ = false;
  bool sliced_ = false;  // inside RunTrunkSliced
  // A sliced pass's streamed tables for the layer, from PrepareExperts.
  const void* layer_tables_[3] = {};
  bool use_d_pos_ = false;
  bool use_graph_ = true;
  bool graph_warmed_ = false;
  hipGraphExec_t decode_graph_exec_ = nullptr;
  std::uint32_t* d_pos_ = nullptr;
  std::uint32_t mtp_slot_ = 0;
  float* pending_h_ = nullptr;  // [d_model], post-output_norm h_{pos - 1}
  float** kda_dst_ptrs_ = nullptr;
  const float** kda_src_ptrs_ = nullptr;
  float** conv_dst_ptrs_ = nullptr;
  const float** conv_src_ptrs_ = nullptr;
  void* argmax_scratch_ = nullptr;
  std::int32_t* argmax_idx_ = nullptr;
  float* argmax_prob_ = nullptr;
  std::int32_t* screen_idx_ = nullptr;  // [glm53_screen_top()]
  float* screen_val_ = nullptr;         // [glm53_screen_top()]
  std::vector<std::int32_t> screen_ids_host_;
  std::vector<float> screen_vals_host_;
  bool mtp_drafted_step0_ = false;
  std::int32_t mtp_drafted_tok0_ = -1;
  std::uint32_t mtp_drafted_pos0_ = 0;
  float draft_min_p_ = 0.7F;
  std::vector<std::int32_t> pending_verify_tokens_;
  std::vector<float> pass_logits_;
  std::vector<float> draft_logits_;
  std::vector<std::int32_t> history_;
  std::vector<float> last_logits_;
  // Streamed-expert prefetch (see PredictNext): block il + 1's router runs
  // on block il's FFN input while the store reads il's misses; the store's
  // thread reads the predicted uncached experts once the ids land in pinned
  // memory (GLM53_NO_PREDICT turns it off).
  bool predict_ = false;
  bool pass_missed_ = false;          // a layer of this forward waited on reads
  std::int32_t* pred_ids_ = nullptr;  // device [max_chunk][k]
  float* pred_w_ = nullptr;           // device [max_chunk][k]
  std::int32_t* pred_pinned_ = nullptr;  // pinned [moe layers][max_chunk][k]
  std::vector<hipEvent_t> pred_events_;  // per store layer
  static constexpr std::size_t kPredSliceSlots = 4;
  std::array<hipEvent_t, kPredSliceSlots> pred_slice_events_{};
  WriteHook write_hook_ = nullptr;
  void* write_hook_data_ = nullptr;

  // DFly2 (null without a drafter). Taps: each drafter layer's target
  // indexer cells of the last rows of every pass (all rows of a verify
  // pass), rows [dfly_tap_pos0_, dfly_tap_pos0_ + dfly_tap_rows_).
  const DflyWeights* dfly_ = nullptr;
  std::vector<int> dfly_tap_of_;  // per trunk block: drafter layer or -1
  std::vector<std::int32_t*> dfly_tap_cells_;  // [layer][kVerifyMax][cells]
  std::vector<std::uint32_t*> dfly_tap_n_;     // [layer][kVerifyMax]
  std::uint32_t dfly_tap_pos0_ = 0;
  std::uint32_t dfly_tap_rows_ = 0;
  // Attention cells MLA reads instead of running the indexer (drafter).
  const std::int32_t* ext_cells_ = nullptr;
  const std::uint32_t* ext_n_cells_ = nullptr;
  std::uint32_t ext_max_cells_ = 0;
  // Drafter scratch.
  std::vector<std::int32_t*> dfly_cells_;  // [layer][block][cells + block]
  std::vector<std::uint32_t*> dfly_n_;     // [layer][block]
  std::int32_t* dfly_ac_cells_ = nullptr;  // [cells] frontier's selection
  std::uint32_t* dfly_ac_n_ = nullptr;
  float* dfly_hid_ = nullptr;     // [block][d_model] normed block hiddens
  float* dfly_emb_ = nullptr;     // [d_model] E(prev)
  float* dfly_cat_ = nullptr;     // [2 d_model]
  float* dfly_act_ = nullptr;     // [d_model] correction MLP activation
  float* dfly_mlp_ = nullptr;     // [d_model]
  float* dfly_corr_ = nullptr;    // [d_model] corrected hidden
  float* dfly_blocks_ = nullptr;  // [block][kv_lora] block latents
  float* dfly_gates_ = nullptr;   // [heads] block gate logits
  std::vector<float> dfly_mask_embd_;
  std::vector<float> dfly_emb_host_;

  // DFlash2: context rings of the drafter's layers ([window][8 * 128] F16 K
  // and V each), holding positions [dflash_first_, dflash_valid_); the last
  // pass's taps ([dflash_feat_cap_][taps * d_model], rows of positions
  // dflash_feat_pos0_ ..); the block's scratch.
  const DflashWeights* dflash_ = nullptr;
  std::vector<int> dflash_tap_of_;  // per trunk block: tap index or -1
  std::vector<std::uint16_t*> dflash_kc_, dflash_vc_;  // F16 bits
  std::uint32_t dflash_first_ = 0, dflash_valid_ = 0;
  float* dflash_feat_ = nullptr;
  std::uint32_t dflash_feat_cap_ = 0, dflash_feat_pos0_ = 0;
  std::uint32_t dflash_feat_rows_ = 0;
  // injection: chunks of kDflashInjectRows rows
  static constexpr std::uint32_t kDflashInjectRows = 256;
  float *dflash_c_ = nullptr, *dflash_kraw_ = nullptr, *dflash_vraw_ = nullptr;
  float *dflash_x_ = nullptr, *dflash_h_ = nullptr, *dflash_a_ = nullptr;
  float *dflash_y_ = nullptr, *dflash_coef_ = nullptr, *dflash_q_ = nullptr;
  float *dflash_k_ = nullptr, *dflash_v_ = nullptr, *dflash_o_ = nullptr;
  float *dflash_g_ = nullptr, *dflash_u_ = nullptr, *dflash_ws_ = nullptr;
  float *dflash_logits_ = nullptr, *dflash_tkws_ = nullptr;
  float *dflash_vals_ = nullptr, *dflash_hid_ = nullptr;
  float *dflash_sf_ = nullptr, *dflash_pf_ = nullptr, *dflash_pa_ = nullptr;
  float* dflash_lat_ = nullptr;  // [7][16][16] selector scores
  std::int32_t* dflash_ids_ = nullptr;
  std::int32_t* dflash_anchor_ = nullptr;
  float* dflash_mask_dev_ = nullptr;  // [7][d_model] pre-filled mask rows
  void* dflash_screen_x16_ = nullptr;
  std::int32_t* dflash_screen_idx_ = nullptr;
  float* dflash_screen_val_ = nullptr;
  std::vector<float> dflash_mask_embd_;
};

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_
