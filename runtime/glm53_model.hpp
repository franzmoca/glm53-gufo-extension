#ifndef GLM53FLASH_RUNTIME_GLM53_MODEL_HPP_
#define GLM53FLASH_RUNTIME_GLM53_MODEL_HPP_

// Multi-shard GGUF loader for GLM-5.3 Flash (`glm5-next`). Every weight is
// resident on the GPU, except, with LoadOptions::stream_experts, the trunk's
// routed experts: Gufo's experimental expert store reads those from the shard
// files into a bounded cache. Weight types are ggml type codes, which the
// vendored matvecs dispatch on.

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/experimental/expert_stream.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <memory>
#include <string>
#include <vector>

#include "runtime/tokenizer.hpp"

namespace gufo::models::glm53 {

struct Config {
  std::uint32_t n_layer = 45;      // trunk layers
  std::uint32_t nextn_layers = 1;  // blk.45
  std::uint32_t context_length = 1048576;
  std::uint32_t d_model = 4096;
  std::uint32_t n_vocab = 154880;
  std::uint32_t leading_dense = 3;
  std::uint32_t d_ff = 12288;
  float rms_eps = 1e-5F;
  float norm_eps = 1e-6F;  // indexer key LayerNorm

  // mHC residual streams
  std::uint32_t hc_mult = 4;
  std::uint32_t hc_sinkhorn_iters = 20;
  float hc_eps = 1e-6F;

  // KDA
  std::uint32_t n_head = 64;
  std::uint32_t kda_head_dim = 128;
  std::uint32_t ssm_d_conv = 4;
  float kda_gate_lower_bound = -5.0F;

  // MLA (no RoPE) and the k-pool indexer
  std::uint32_t q_lora_rank = 1536;
  std::uint32_t kv_lora_rank = 512;
  std::uint32_t mla_head_dim = 256;  // qk and v
  std::uint32_t indexer_n_head = 32;
  std::uint32_t indexer_head_dim = 128;
  std::uint32_t indexer_top_k = 2048;
  std::uint32_t indexer_kpool = 4;
  // The incomplete last pool is always attended (the reference config's
  // index_kpool_always_select_tail).
  bool indexer_select_tail = true;

  // MoE
  std::uint32_t n_expert = 288;
  std::uint32_t n_expert_used = 8;
  std::uint32_t d_ff_exp = 2048;
  std::uint32_t d_ff_shexp = 2048;
  bool expert_weights_norm = true;
  float expert_weights_scale = 2.5F;

  std::vector<bool> is_mla;  // per block, MTP included
  std::vector<float> swiglu_clamp_exp;
  std::vector<float> swiglu_clamp_shexp;

  [[nodiscard]] std::uint32_t kda_d_inner() const noexcept {
    return n_head * kda_head_dim;
  }
};

struct DeviceTensor {
  void* ptr = nullptr;  // null for streamed expert tensors
  int type = -1;  // ggml type code
  std::size_t bytes = 0;
  std::vector<std::uint64_t> dims;
};

struct LayerWeights {
  bool is_mla = false;
  bool is_dense_ffn = false;
  bool is_mtp = false;
  float clamp_exp = 0.0F;
  float clamp_shexp = 0.0F;
  // Routed experts and experts per token when they differ from the trunk's
  // (the DFly2 drafter's layers); 0 takes Config's.
  std::uint32_t n_expert = 0;
  std::uint32_t n_expert_used = 0;

  // mHC mixers: fn [hc*d][(2+hc)*hc], base [(2+hc)*hc], scale [3]
  DeviceTensor hc_attn_fn, hc_attn_base, hc_attn_scale;
  DeviceTensor hc_ffn_fn, hc_ffn_base, hc_ffn_scale;

  DeviceTensor attn_norm;
  DeviceTensor attn_output;

  // KDA
  DeviceTensor attn_q, attn_k, attn_v;
  DeviceTensor conv_q, conv_k, conv_v;  // F32 [4][8192]
  DeviceTensor ssm_a, ssm_dt_b, ssm_beta;
  DeviceTensor ssm_f_a, ssm_f_b, ssm_g_a, ssm_g_b, ssm_norm;

  // MLA
  DeviceTensor attn_q_a, attn_q_a_norm, attn_q_b;
  DeviceTensor attn_kv_a_mqa, attn_kv_a_norm, attn_k_b, attn_v_b;
  // k-pool indexer
  DeviceTensor idx_q_b, idx_k, idx_k_norm, idx_k_norm_b, idx_proj;
  DeviceTensor idx_pool_gate, idx_pool_ape;

  // FFN
  DeviceTensor ffn_norm;
  DeviceTensor ffn_gate, ffn_up, ffn_down;  // dense layers
  DeviceTensor ffn_gate_inp, exp_probs_b;
  DeviceTensor ffn_gate_exps, ffn_up_exps, ffn_down_exps;
  DeviceTensor ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp;

  // nextn (MTP)
  DeviceTensor eh_proj, enorm, hnorm, shared_head_norm;
};

// The DFly2 block drafter (AngelSlim GLM-5.3-Flash-DFly2-B6, a `dfly2` GGUF):
// trunk-shaped layers (mHC, MLA without an indexer, MoE) over a block of the
// anchor and mask tokens, reading the target's latent cache and indexer
// selection at kv_layers, then a per-slot hidden correction (an MLP and an
// attentive read of the target and of the block) before the target's head.
struct DflyWeights {
  std::vector<LayerWeights> layers;
  std::vector<std::uint32_t> kv_layers;  // target block per drafter layer
  std::uint32_t ac_layer = 0;            // drafter layer the correction reads
  std::uint32_t block_size = 6;          // anchor + drafts
  std::int32_t mask_token = 0;
  DeviceTensor output_norm;
  // Slot-0 fusion: x0 += eh_proj([enorm(x0), hnorm(h)]) (gate folded in).
  DeviceTensor fuse_enorm, fuse_hnorm, fuse_eh;
  // Correction MLP over [hidden_norm(h_k), embed_norm(E(prev))].
  DeviceTensor corr_hnorm, corr_enorm, corr_gate, corr_up, corr_down;
  // Attentive correction.
  DeviceTensor ac_q_in, ac_q_a_norm, ac_q_b, ac_kv_in, ac_kv_a_norm;
  DeviceTensor ac_k_b, ac_v_b, ac_o, ac_block_gate;
  DeviceTensor ac_gate_bias, ac_rel_bias, ac_sink;  // [heads][16], [heads]
  std::uint32_t ac_slots = 16;                      // bias row stride
  std::uint64_t bytes = 0;
};

// The DFlash2 block drafter (incoai GLM-5.3-Flash-DFlash2, a `dflash` GGUF):
// five Qwen3-shaped layers over [anchor, mask x 7], attending (non-causal) a
// 2048-position window of context rows made from the target's hidden states
// (the stream mean after target layers 5, 14, 24, 33, 42) and wrapping every
// sublayer in a two-tap grouped dynamic convolution; the target's head gives
// each row's top 16 and a candidate selector walks one path through them.
struct DflashLayer {
  DeviceTensor attn_norm, ffn_norm, q_norm, k_norm, aconv_base, fconv_base;
  DeviceTensor wq, wk, wv, wo, wg, wu, wd, aconv, fconv;
};
struct DflashWeights {
  std::vector<DflashLayer> layers;
  std::vector<std::uint32_t> taps;  // target layers whose output feeds fc
  std::uint32_t block_size = 8, window = 2048, rank = 256, top_k = 16;
  std::uint32_t d_ff = 0, groups = 0;  // conv groups (channels / group size)
  std::int32_t mask_token = 0;
  float theta = 1e4F, eps = 1e-6F;
  DeviceTensor fc, enc_norm, output_norm, sel_hidden, sel_pred, sel_succ;
  std::uint64_t bytes = 0;
};

bool ReadConfig(const core::GgufReader& r, Config* c, std::string* error);

class Model;

/// What Load puts on the device beside the sessions, from the headers alone.
struct LoadPlan {
  /// hip::DeviceHeapBytes over the resident tensors and the drafter's.
  std::uint64_t weight_bytes = 0;
  /// expert_stream::StageBytes of the store; 0 for a resident load.
  std::uint64_t stage_bytes = 0;
};

struct LoadOptions {
  /// Streams the routed experts (blk.3 to blk.44, and blk.45 when MTP is
  /// loaded and any attached .expert-tails file includes it) instead of
  /// uploading them.
  bool stream_experts = false;
  /// Loads the blk.45 MTP layer (set false when speculative MTP is disabled to
  /// avoid uploading 2.6-3.4 GiB of unused weights).
  bool load_mtp = true;
  /// Bounds the streamed expert cache when nonzero.
  std::uint64_t expert_cache_bytes = 0;
  /// Most tokens one forward routes at once (the decoder's max_chunk).
  std::uint32_t max_batch_tokens = 4096;
  /// A DFly2 or DFlash2 drafter GGUF to load with the model.
  std::filesystem::path dfly_path;
  std::filesystem::path dflash_path;
  /// Called once, after every header is read and before the first device
  /// allocation.  `planned` holds no device memory, so only its shape queries
  /// are valid.
  std::function<void(const Model& planned, const LoadPlan& plan)> on_planned;
};

class Model {
public:
  ~Model();
  Model(const Model&) = delete;
  Model& operator=(const Model&) = delete;

  /// `gguf_path` is the first shard; the others are found beside it.
  static std::unique_ptr<Model> Load(const std::filesystem::path& gguf_path,
                                     std::string* error,
                                     const LoadOptions& options = {});

  [[nodiscard]] const Config& config() const noexcept { return config_; }
  [[nodiscard]] const Tokenizer& tokenizer() const noexcept {
    return *tokenizer_;
  }
  [[nodiscard]] std::uint64_t weight_bytes() const noexcept {
    return weight_bytes_;
  }
  [[nodiscard]] const std::vector<LayerWeights>& layers() const noexcept {
    return layers_;
  }
  [[nodiscard]] const LayerWeights& mtp() const noexcept { return mtp_; }
  [[nodiscard]] bool has_mtp() const noexcept {
    return mtp_.is_mtp && mtp_.eh_proj.bytes != 0;
  }
  [[nodiscard]] const DeviceTensor& output_norm() const noexcept {
    return output_norm_;
  }
  [[nodiscard]] const DeviceTensor& output() const noexcept { return output_; }

  /// The streamed expert store; null when every expert is resident.
  [[nodiscard]] expert_stream::Store* expert_store() const noexcept {
    return expert_store_.get();
  }
  /// The store layer of block `il`, or -1 when its experts are resident
  /// (dense blocks, resident builds, or blk.45 with a 42-layer tails file).
  [[nodiscard]] int expert_layer(int il) const noexcept {
    if (!expert_store_)
      return -1;
    if (il >= static_cast<int>(config_.leading_dense) &&
        il < static_cast<int>(config_.n_layer)) {
      return il - static_cast<int>(config_.leading_dense);
    }
    if (stream_mtp_experts_ && il == static_cast<int>(config_.n_layer)) {
      return static_cast<int>(config_.n_layer - config_.leading_dense);
    }
    return -1;
  }
  /// Whether the routed experts stream; set before the store exists.
  [[nodiscard]] bool streams_experts() const noexcept {
    return streams_experts_;
  }
  /// Whether GLM53_EXPERT_TRACE asks the store for a routing trace.
  [[nodiscard]] bool traces_experts() const noexcept { return traces_experts_; }
  /// Whether a second drive serves the experts' tails (.expert-tails).
  [[nodiscard]] bool expert_tails() const noexcept { return expert_tails_; }
  /// Sizes the streamed expert cache to the host's available memory less
  /// `headroom_bytes`, for tools that run without the server's claim. True
  /// without streaming.
  bool FitExpertCache(std::uint64_t headroom_bytes);

  /// Dequantizes token `id`'s embedding row on the host (the table stays in
  /// the mapped GGUF).
  void Embed(std::int32_t id, float* out) const;

  [[nodiscard]] const DflyWeights* dfly() const noexcept { return dfly_.get(); }
  [[nodiscard]] const DflashWeights* dflash() const noexcept {
    return dflash_.get();
  }

private:
  Model() = default;

  Config config_;
  std::unique_ptr<core::GgufReader> reader_;
  std::unique_ptr<Tokenizer> tokenizer_;
  const core::GgufTensorInfo* token_embd_ = nullptr;
  DeviceTensor output_norm_;
  DeviceTensor output_;
  std::vector<LayerWeights> layers_;
  LayerWeights mtp_;
  std::uint64_t weight_bytes_ = 0;
  std::vector<void*> owned_;
  // Reads through reader_'s shard handles, so it is destroyed first.
  std::unique_ptr<expert_stream::Store> expert_store_;
  bool expert_tails_ = false;
  bool stream_mtp_experts_ = false;
  bool streams_experts_ = false;
  bool traces_experts_ = false;
  std::unique_ptr<DflyWeights> dfly_;
  std::unique_ptr<DflashWeights> dflash_;
};

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_RUNTIME_GLM53_MODEL_HPP_
