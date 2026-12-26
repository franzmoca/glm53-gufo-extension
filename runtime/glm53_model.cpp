#include "runtime/glm53_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/heap_placement.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/host_budget.hpp>
#include <optional>
#include <sstream>
#include <string>
#include <string_view>
#include <system_error>
#include <variant>
#include <vector>

namespace gufo::models::glm53 {
namespace {

constexpr std::string_view kArch = "glm5-next";

std::string Key(std::string_view suffix) {
  return std::string(kArch) + "." + std::string(suffix);
}

template<typename T>
std::vector<T> NumberArray(const core::GgufReader& r, std::string_view key,
                           std::size_t count, T fallback) {
  std::vector<T> out(count, fallback);
  const auto* mv = r.FindMetadata(key);
  if (mv == nullptr)
    return out;
  std::visit(
      [&](const auto& v) {
        using V = std::decay_t<decltype(v)>;
        if constexpr (std::is_same_v<V, std::vector<std::uint64_t>> ||
                      std::is_same_v<V, std::vector<std::int64_t>> ||
                      std::is_same_v<V, std::vector<double>>) {
          for (std::size_t i = 0; i < std::min(count, v.size()); ++i) {
            out[i] = static_cast<T>(v[i]);
          }
        } else if constexpr (std::is_same_v<V, std::uint64_t> ||
                             std::is_same_v<V, std::int64_t> ||
                             std::is_same_v<V, double>) {
          std::fill(out.begin(), out.end(), static_cast<T>(v));
        }
      },
      mv->value);
  return out;
}

}  // namespace

bool ReadConfig(const core::GgufReader& r, Config* c, std::string* error) {
  if (r.GetMetadataString("general.architecture").value_or("") != kArch) {
    if (error)
      *error = "glm53: GGUF architecture is not glm5-next";
    return false;
  }
  const auto u32 = [&](std::string_view k, std::uint32_t d) {
    return r.GetMetadataUint32(Key(k)).value_or(d);
  };
  const auto f32 = [&](std::string_view k, float d) {
    return r.GetMetadataFloat32(Key(k)).value_or(d);
  };
  const std::uint32_t blocks = u32("block_count", 46);
  c->nextn_layers = u32("nextn_predict_layers", 1);
  c->n_layer = blocks - c->nextn_layers;
  c->context_length = u32("context_length", 1048576);
  c->d_model = u32("embedding_length", 4096);
  c->n_vocab = u32("vocab_size", 154880);
  c->leading_dense = u32("leading_dense_block_count", 3);
  c->d_ff = u32("feed_forward_length", 12288);
  c->rms_eps = f32("attention.layer_norm_rms_epsilon", 1e-5F);
  c->norm_eps = f32("attention.layer_norm_epsilon", 1e-6F);
  c->hc_mult = u32("hyper_connection.count", 4);
  c->hc_sinkhorn_iters = u32("hyper_connection.sinkhorn_iterations", 20);
  c->hc_eps = f32("hyper_connection.epsilon", 1e-6F);
  c->n_head = u32("attention.head_count", 64);
  c->kda_head_dim = u32("kda.head_dim", 128);
  c->ssm_d_conv = u32("ssm.conv_kernel", 4);
  c->kda_gate_lower_bound = f32("kda.gate_lower_bound", -5.0F);
  c->q_lora_rank = u32("attention.q_lora_rank", 1536);
  c->kv_lora_rank = u32("attention.kv_lora_rank", 512);
  c->mla_head_dim = u32("attention.key_length_mla", 256);
  c->indexer_n_head = u32("attention.indexer.head_count", 32);
  c->indexer_head_dim = u32("attention.indexer.key_length", 128);
  c->indexer_top_k = u32("attention.indexer.top_k", 2048);
  c->indexer_kpool = u32("attention.indexer.kpool", 4);
  c->indexer_select_tail =
      r.GetMetadataBool(Key("attention.indexer.kpool_select_tail"))
          .value_or(true);  // GGUFs converted before the key default to the
                            // reference behavior
  c->n_expert = u32("expert_count", 288);
  c->n_expert_used = u32("expert_used_count", 8);
  c->d_ff_exp = u32("expert_feed_forward_length", 2048);
  c->d_ff_shexp = u32("expert_shared_feed_forward_length", c->d_ff_exp);
  c->expert_weights_norm =
      r.GetMetadataBool(Key("expert_weights_norm")).value_or(true);
  c->expert_weights_scale = f32("expert_weights_scale", 2.5F);

  if (c->hc_mult != 4 || c->kda_head_dim != 128 || c->ssm_d_conv != 4 ||
      c->kv_lora_rank != 512 || c->mla_head_dim != 256 ||
      u32("rope.dimension_count", 0) != 0 ||
      u32("expert_group_count", 1) != 1 || u32("expert_gating_func", 2) != 2) {
    if (error)
      *error = "glm53: unsupported glm5-next hyperparameters";
    return false;
  }
  const auto kv_heads =
      NumberArray<std::uint64_t>(r, Key("attention.head_count_kv"), blocks, 0);
  c->is_mla.resize(blocks);
  for (std::uint32_t i = 0; i < blocks; ++i) {
    c->is_mla[i] = i >= c->n_layer || kv_heads[i] != 0;
  }
  c->swiglu_clamp_exp =
      NumberArray<float>(r, Key("swiglu_clamp_exp"), blocks, 0.0F);
  // The shared-expert (and dense FFN) clamp defaults to the routed one.
  c->swiglu_clamp_shexp =
      r.FindMetadata(Key("swiglu_clamp_shexp")) != nullptr
          ? NumberArray<float>(r, Key("swiglu_clamp_shexp"), blocks, 0.0F)
          : c->swiglu_clamp_exp;
  return true;
}

namespace {

struct Pending {
  const core::GgufTensorInfo* info = nullptr;
  DeviceTensor* dst = nullptr;
};

class Queue {
public:
  Queue(const core::GgufReader& r, std::string* error) : r_(r), error_(error) {}

  bool Add(const std::string& name, DeviceTensor* dst, bool required = true) {
    const auto* t = r_.FindTensor(name);
    if (t == nullptr) {
      if (required && error_)
        *error_ = "glm53: missing tensor " + name;
      return !required;
    }
    dst->type = static_cast<int>(t->type);
    dst->bytes = t->size_bytes;
    dst->dims = t->dimensions;
    list_.push_back({t, dst});
    return true;
  }

  std::vector<Pending>& list() { return list_; }

private:
  const core::GgufReader& r_;
  std::string* error_;
  std::vector<Pending> list_;
};

bool QueueLayer(Queue& q, const Config& c, std::uint32_t il, LayerWeights* L) {
  const std::string p = "blk." + std::to_string(il) + ".";
  L->is_mtp = il >= c.n_layer;
  L->is_mla = c.is_mla[il];
  L->is_dense_ffn = il < c.leading_dense;
  L->clamp_exp = c.swiglu_clamp_exp[il];
  L->clamp_shexp = c.swiglu_clamp_shexp[il];
  bool ok = q.Add(p + "attn_norm.weight", &L->attn_norm) &&
            q.Add(p + "attn_output.weight", &L->attn_output) &&
            q.Add(p + "ffn_norm.weight", &L->ffn_norm);
  if (!L->is_mtp) {
    ok = ok && q.Add(p + "hc_attn_fn.weight", &L->hc_attn_fn) &&
         q.Add(p + "hc_attn_base.weight", &L->hc_attn_base) &&
         q.Add(p + "hc_attn_scale.weight", &L->hc_attn_scale) &&
         q.Add(p + "hc_ffn_fn.weight", &L->hc_ffn_fn) &&
         q.Add(p + "hc_ffn_base.weight", &L->hc_ffn_base) &&
         q.Add(p + "hc_ffn_scale.weight", &L->hc_ffn_scale);
  }
  if (L->is_mla) {
    ok = ok && q.Add(p + "attn_q_a.weight", &L->attn_q_a) &&
         q.Add(p + "attn_q_a_norm.weight", &L->attn_q_a_norm) &&
         q.Add(p + "attn_q_b.weight", &L->attn_q_b) &&
         q.Add(p + "attn_kv_a_mqa.weight", &L->attn_kv_a_mqa) &&
         q.Add(p + "attn_kv_a_norm.weight", &L->attn_kv_a_norm) &&
         q.Add(p + "attn_k_b.weight", &L->attn_k_b) &&
         q.Add(p + "attn_v_b.weight", &L->attn_v_b) &&
         q.Add(p + "indexer.attn_q_b.weight", &L->idx_q_b) &&
         q.Add(p + "indexer.attn_k.weight", &L->idx_k) &&
         q.Add(p + "indexer.k_norm.weight", &L->idx_k_norm) &&
         q.Add(p + "indexer.k_norm.bias", &L->idx_k_norm_b) &&
         q.Add(p + "indexer.proj.weight", &L->idx_proj) &&
         q.Add(p + "indexer_compressor_gate.weight", &L->idx_pool_gate) &&
         q.Add(p + "indexer_compressor_ape.weight", &L->idx_pool_ape);
  } else {
    ok = ok && q.Add(p + "attn_q.weight", &L->attn_q) &&
         q.Add(p + "attn_k.weight", &L->attn_k) &&
         q.Add(p + "attn_v.weight", &L->attn_v) &&
         q.Add(p + "ssm_conv1d_q.weight", &L->conv_q) &&
         q.Add(p + "ssm_conv1d_k.weight", &L->conv_k) &&
         q.Add(p + "ssm_conv1d_v.weight", &L->conv_v) &&
         q.Add(p + "ssm_a", &L->ssm_a) &&
         q.Add(p + "ssm_dt.bias", &L->ssm_dt_b) &&
         q.Add(p + "ssm_beta.weight", &L->ssm_beta) &&
         q.Add(p + "ssm_f_a.weight", &L->ssm_f_a) &&
         q.Add(p + "ssm_f_b.weight", &L->ssm_f_b) &&
         q.Add(p + "ssm_g_a.weight", &L->ssm_g_a) &&
         q.Add(p + "ssm_g_b.weight", &L->ssm_g_b) &&
         q.Add(p + "ssm_norm.weight", &L->ssm_norm);
  }
  if (L->is_dense_ffn) {
    ok = ok && q.Add(p + "ffn_gate.weight", &L->ffn_gate) &&
         q.Add(p + "ffn_up.weight", &L->ffn_up) &&
         q.Add(p + "ffn_down.weight", &L->ffn_down);
  } else {
    ok = ok && q.Add(p + "ffn_gate_inp.weight", &L->ffn_gate_inp) &&
         q.Add(p + "exp_probs_b.bias", &L->exp_probs_b) &&
         q.Add(p + "ffn_gate_exps.weight", &L->ffn_gate_exps) &&
         q.Add(p + "ffn_up_exps.weight", &L->ffn_up_exps) &&
         q.Add(p + "ffn_down_exps.weight", &L->ffn_down_exps) &&
         q.Add(p + "ffn_gate_shexp.weight", &L->ffn_gate_shexp) &&
         q.Add(p + "ffn_up_shexp.weight", &L->ffn_up_shexp) &&
         q.Add(p + "ffn_down_shexp.weight", &L->ffn_down_shexp);
  }
  if (L->is_mtp) {
    ok = ok && q.Add(p + "nextn.eh_proj.weight", &L->eh_proj) &&
         q.Add(p + "nextn.enorm.weight", &L->enorm) &&
         q.Add(p + "nextn.hnorm.weight", &L->hnorm) &&
         q.Add(p + "nextn.shared_head_norm.weight", &L->shared_head_norm,
               /*required=*/false);
  }
  return ok;
}

// Bytes the routed kernels may read past an expert's last block: the FP16
// routed kernel loads whole 4-byte words, so a 210-byte Q6_K block reads 2
// bytes beyond it.
constexpr std::uint32_t kExpertReadMargin = 256;

// The cache's seed: a GLM53_EXPERT_HISTOGRAM_V1 file ("block expert count"
// lines, tools/glm53/expert_rank.py) when `histogram` parses, else none (the
// store interleaves every expert across layers). There is no built-in
// ranking: the public calibration imatrices' counts did not predict routing
// on our own text (E11). Lines of blocks the store does not stream (blk.45
// when its experts stay resident) are skipped. Sets `source` for the store's
// log.
std::vector<expert_stream::Ranked> SeedRanking(const Config& c,
                                               const std::string& histogram,
                                               std::uint32_t moe_layers,
                                               std::string* source) {
  std::vector<expert_stream::Ranked> ranked;
  if (std::ifstream in(histogram); in) {
    std::string line;
    bool ok = std::getline(in, line) && line == "GLM53_EXPERT_HISTOGRAM_V1";
    std::vector<bool> seen(static_cast<std::size_t>(moe_layers) * c.n_expert);
    while (ok && std::getline(in, line)) {
      std::istringstream row(line);
      std::uint32_t block = 0, expert = 0;
      std::uint64_t count = 0;
      std::string extra;
      ok = (row >> block >> expert >> count) && !(row >> extra) &&
           block >= c.leading_dense && block <= c.n_layer &&
           expert < c.n_expert && count > 0;
      if (!ok)
        break;
      const std::uint32_t layer = block - c.leading_dense;
      if (layer >= moe_layers)
        continue;
      const std::size_t index =
          static_cast<std::size_t>(layer) * c.n_expert + expert;
      ok = !seen[index];
      seen[index] = true;
      ranked.push_back({layer, expert, count});
    }
    if (ok) {
      std::stable_sort(
          ranked.begin(), ranked.end(),
          [](const auto& a, const auto& b) { return a.count > b.count; });
      *source = histogram;
      return ranked;
    }
    std::fprintf(stderr, "glm53: ignoring malformed expert histogram %s\n",
                 histogram.c_str());
    ranked.clear();
  }
  *source = "no ranking";
  return ranked;
}

// Reads the layer count from a GUFOETL1 .expert-tails header, or 0 if absent /
// unreadable.
std::uint32_t PeekTailsLayers(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in)
    return 0;
  std::uint8_t h[16] = {};
  if (!in.read(reinterpret_cast<char*>(h), sizeof(h)))
    return 0;
  if (std::memcmp(h, "GUFOETL1", 8) != 0)
    return 0;
  return static_cast<std::uint32_t>(h[12]) |
         (static_cast<std::uint32_t>(h[13]) << 8) |
         (static_cast<std::uint32_t>(h[14]) << 16) |
         (static_cast<std::uint32_t>(h[15]) << 24);
}

// Where tensor `t` is in the shard files: its shard's handle and the offset
// of its data in that file (each region maps a whole shard from byte 0).
bool TensorFile(const core::GgufReader& r, const core::GgufTensorInfo& t,
                expert_stream::Piece* piece) {
  const auto* data = static_cast<const std::uint8_t*>(t.data);
  for (const auto& region : r.GetMappedRegions()) {
    const auto* base = static_cast<const std::uint8_t*>(region.data);
    if (region.file_descriptor == platform::kInvalidFile || data < base ||
        data >= base + region.size ||
        t.size_bytes > region.size - static_cast<std::size_t>(data - base)) {
      continue;
    }
    piece->file = region.file_descriptor;
    piece->offset = static_cast<std::uint64_t>(data - base);
    return true;
  }
  return false;
}

std::uint64_t HeapBytes(const std::vector<Pending>& list) {
  std::uint64_t bytes = 0;
  for (const auto& u : list)
    bytes += gufo::hip::DeviceHeapBytes(u.info->size_bytes);
  return bytes;
}

// Allocates and uploads every queued tensor (one allocator for all of them).
bool UploadQueued(Queue& q, const core::GgufReader& r,
                  std::vector<void*>* owned, std::uint64_t* total,
                  std::string* error) {
  *total = 0;
  for (const auto& u : q.list())
    *total += u.info->size_bytes;
  gufo::hip::WeightAllocator alloc(*total);
  auto uploader = gufo::hip::WeightUpload::Create(r.GetMappedRegions(), error);
  if (uploader == nullptr)
    return false;
  for (auto& u : q.list()) {
    void* dev = nullptr;
    if (const hipError_t e = alloc.Allocate(&dev, u.info->size_bytes);
        e != hipSuccess) {
      if (error)
        *error = "glm53: allocation failed for " + std::string(u.info->name) +
                 ": " + hipGetErrorString(e);
      return false;
    }
    owned->push_back(dev);
    u.dst->ptr = dev;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error))
      return false;
  }
  return uploader->Finish(error);
}

struct StagedDrafter {
  std::unique_ptr<core::GgufReader> reader;
  Queue queue;
  std::uint64_t* bytes;
};

std::optional<StagedDrafter> StageDfly(const std::filesystem::path& path,
                                       const Config& c,
                                       std::unique_ptr<DflyWeights>* out,
                                       std::string* error);

std::optional<StagedDrafter> StageDflash(const std::filesystem::path& path,
                                         const Config& c,
                                         std::unique_ptr<DflashWeights>* out,
                                         std::string* error);

}  // namespace

Model::~Model() {
  for (void* p : owned_)
    (void)hipFree(p);
}

std::unique_ptr<Model> Model::Load(const std::filesystem::path& gguf_path,
                                   std::string* error,
                                   const LoadOptions& options) {
  std::unique_ptr<Model> m(new Model());
  m->reader_ = core::GgufReader::OpenFile(gguf_path, error);
  if (m->reader_ == nullptr)
    return nullptr;
  const core::GgufReader& r = *m->reader_;
  if (!ReadConfig(r, &m->config_, error))
    return nullptr;
  m->tokenizer_ = Tokenizer::Load(r, error);
  if (m->tokenizer_ == nullptr)
    return nullptr;
  m->token_embd_ = r.FindTensor("token_embd.weight");
  if (m->token_embd_ == nullptr) {
    if (error)
      *error = "glm53: missing tensor token_embd.weight";
    return nullptr;
  }

  const Config& c = m->config_;
  Queue q(r, error);
  if (!q.Add("output_norm.weight", &m->output_norm_) ||
      !q.Add("output.weight", &m->output_)) {
    return nullptr;
  }
  m->layers_.resize(c.n_layer);
  for (std::uint32_t il = 0; il < c.n_layer; ++il) {
    if (!QueueLayer(q, c, il, &m->layers_[il]))
      return nullptr;
  }
  if (options.load_mtp && c.nextn_layers > 0 &&
      !QueueLayer(q, c, c.n_layer, &m->mtp_)) {
    return nullptr;
  }
  std::optional<StagedDrafter> drafter;
  if (!options.dfly_path.empty() || !options.dflash_path.empty()) {
    auto staged = !options.dfly_path.empty()
                      ? StageDfly(options.dfly_path, c, &m->dfly_, error)
                      : StageDflash(options.dflash_path, c, &m->dflash_, error);
    if (!staged)
      return nullptr;
    drafter.emplace(std::move(*staged));
  }

  expert_stream::Layout layout;
  expert_stream::Policy policy;
  const std::string tails = gguf_path.string() + ".expert-tails";
  if (options.stream_experts) {
    // Stream the trunk's routed experts (blk.3 to blk.44). blk.45's routed
    // experts stream only with a 43-layer .expert-tails file: drafting runs
    // them at every step, serially, so their misses stall each draft (E51:
    // resident, greedy +1.9% for a 3.5 GiB smaller cache).
    const std::uint32_t trunk_moe_layers = c.n_layer - c.leading_dense;
    const std::uint32_t tails_layers = PeekTailsLayers(tails);
    const bool has_mtp_tensors =
        c.nextn_layers > 0 && r.FindTensor("blk." + std::to_string(c.n_layer) +
                                           ".ffn_gate_exps.weight") != nullptr;
    const bool include_mtp_layer =
        has_mtp_tensors && tails_layers == trunk_moe_layers + 1;
    const std::uint32_t moe_layers =
        trunk_moe_layers + (include_mtp_layer ? 1 : 0);
    m->stream_mtp_experts_ = include_mtp_layer && options.load_mtp;

    layout.experts = c.n_expert;
    layout.top_k = c.n_expert_used;
    layout.pieces = 3;
    layout.max_batch_tokens =
        std::max<std::uint32_t>(options.max_batch_tokens, 1);
    layout.table_experts = c.n_expert;
    layout.read_margin_bytes = kExpertReadMargin;
    layout.layers.resize(moe_layers);
    std::vector<const DeviceTensor*> streamed;
    auto add_layer = [&](std::uint32_t store_l, std::uint32_t blk_idx,
                         LayerWeights* L) -> bool {
      if (L != nullptr) {
        for (const DeviceTensor* t :
             {&L->ffn_gate_exps, &L->ffn_up_exps, &L->ffn_down_exps}) {
          const auto it =
              std::find_if(q.list().begin(), q.list().end(),
                           [&](const Pending& u) { return u.dst == t; });
          expert_stream::Piece piece;
          if (it == q.list().end() || t->bytes % c.n_expert != 0 ||
              !TensorFile(r, *it->info, &piece)) {
            if (error) {
              *error = "glm53: cannot stream the experts of blk." +
                       std::to_string(blk_idx);
            }
            return false;
          }
          piece.bytes = t->bytes / c.n_expert;
          layout.layers[store_l].push_back(piece);
          streamed.push_back(t);
        }
        return true;
      }
      // AR mode with a 43-layer tails file: declare blk.45's pieces from GGUF
      // metadata so AttachTails matches the 43-layer header without uploading
      // blk.45's dense weights.
      const std::string p = "blk." + std::to_string(blk_idx) + ".";
      for (const char* suffix : {"ffn_gate_exps.weight", "ffn_up_exps.weight",
                                 "ffn_down_exps.weight"}) {
        const auto* info = r.FindTensor(p + suffix);
        expert_stream::Piece piece;
        if (info == nullptr || info->size_bytes % c.n_expert != 0 ||
            !TensorFile(r, *info, &piece)) {
          if (error) {
            *error = "glm53: cannot stream the experts of blk." +
                     std::to_string(blk_idx);
          }
          return false;
        }
        piece.bytes = info->size_bytes / c.n_expert;
        layout.layers[store_l].push_back(piece);
      }
      return true;
    };
    for (std::uint32_t l = 0; l < trunk_moe_layers; ++l) {
      if (!add_layer(l, c.leading_dense + l, &m->layers_[c.leading_dense + l]))
        return nullptr;
    }
    if (include_mtp_layer) {
      if (!add_layer(trunk_moe_layers, c.n_layer,
                     options.load_mtp ? &m->mtp_ : nullptr)) {
        return nullptr;
      }
    }
    auto& list = q.list();
    list.erase(std::remove_if(list.begin(), list.end(),
                              [&](const Pending& u) {
                                return std::find(streamed.begin(),
                                                 streamed.end(),
                                                 u.dst) != streamed.end();
                              }),
               list.end());
    policy.cache_limit_bytes = options.expert_cache_bytes;
    policy.ranking = SeedRanking(c, gguf_path.string() + ".expert-histogram",
                                 moe_layers, &policy.ranking_source);
    if (const char* path = std::getenv("GLM53_EXPERT_TRACE");
        path != nullptr && *path != '\0') {
      policy.trace_path = path;
    }
    policy.log_tag = "glm53";
    // A prompt pass counts up to use_cap uses per expert. 256 lets an
    // 8,192-token pass rank its experts by their use like 2,048-token
    // passes did: decode after an 8,458-token prompt starts at 94.9% route
    // hits instead of 92.5%, 11.58 -> 12.14 tok/s (E22). Decode and verify
    // batches never reach the cap.
    policy.use_cap = 256;
    m->traces_experts_ = !policy.trace_path.empty();
  }
  m->streams_experts_ = options.stream_experts;
  if (options.on_planned) {
    options.on_planned(
        *m, {.weight_bytes = HeapBytes(q.list()) +
                             (drafter ? HeapBytes(drafter->queue.list()) : 0),
             .stage_bytes = options.stream_experts
                                ? expert_stream::StageBytes(layout, policy)
                                : 0});
  }
  if (options.stream_experts) {
    m->expert_store_ = expert_stream::Store::Create(layout, policy);
    if (m->expert_store_ == nullptr) {
      if (error)
        *error = "glm53: cannot create the streamed expert store";
      return nullptr;
    }
    // MODEL.gguf.expert-tails (tools/glm53/pack_expert_tails.py), usually a
    // symlink to a second drive, serves the back part of every read; the
    // store checks it against the layout and otherwise reads only the GGUF.
    if (std::error_code ec; std::filesystem::exists(tails, ec))
      m->expert_tails_ = m->expert_store_->AttachTails(tails.c_str());
  }

  m->owned_.reserve(q.list().size());
  if (!UploadQueued(q, r, &m->owned_, &m->weight_bytes_, error))
    return nullptr;
  if (drafter) {
    std::uint64_t total = 0;
    if (!UploadQueued(drafter->queue, *drafter->reader, &m->owned_, &total,
                      error)) {
      return nullptr;
    }
    *drafter->bytes = total;
    m->weight_bytes_ += total;
  }
  return m;
}

namespace {

std::optional<StagedDrafter> StageDfly(const std::filesystem::path& path,
                                       const Config& c,
                                       std::unique_ptr<DflyWeights>* out,
                                       std::string* error) {
  const auto fail = [&](const std::string& what) {
    if (error)
      *error = "glm53 dfly2: " + what;
    return std::nullopt;
  };
  auto reader = core::GgufReader::OpenFile(path, error);
  if (reader == nullptr)
    return std::nullopt;
  const core::GgufReader& r = *reader;
  if (r.GetMetadataString("general.architecture").value_or("") != "dfly2" ||
      r.GetMetadataString("dfly2.target_architecture").value_or("") != kArch) {
    return fail("not a glm5-next DFly2 drafter");
  }
  const auto u32 = [&](std::string_view k, std::uint32_t d) {
    return r.GetMetadataUint32("dfly2." + std::string(k)).value_or(d);
  };
  const auto f32 = [&](std::string_view k, float d) {
    return r.GetMetadataFloat32("dfly2." + std::string(k)).value_or(d);
  };
  const auto flag = [&](std::string_view k) {
    return r.GetMetadataBool("dfly2." + std::string(k)).value_or(false);
  };
  const std::uint32_t n_layers = u32("block_count", 0);
  auto d = std::make_unique<DflyWeights>();
  d->block_size = u32("block_size", 0);
  d->mask_token = static_cast<std::int32_t>(u32("mask_token_id", 0));
  d->ac_layer = u32("hidden_correction.attentive.source_layer", 0);
  const auto kv = NumberArray<std::uint32_t>(r, "dfly2.target_kv_layers",
                                             n_layers, c.n_layer);
  const auto idx = NumberArray<std::uint32_t>(r, "dfly2.target_index_layers",
                                              n_layers, c.n_layer);
  if (n_layers == 0 || u32("embedding_length", 0) != c.d_model ||
      u32("vocab_size", 0) != c.n_vocab ||
      u32("attention.head_count", 0) != c.n_head ||
      u32("attention.q_lora_rank", 0) != c.q_lora_rank ||
      u32("attention.kv_lora_rank", 0) != c.kv_lora_rank ||
      u32("attention.key_length_mla", 0) != c.mla_head_dim ||
      u32("rope.dimension_count", 1) != 0 ||
      u32("hyper_connection.count", 0) != c.hc_mult ||
      u32("hyper_connection.sinkhorn_iterations", 0) != c.hc_sinkhorn_iters ||
      u32("expert_feed_forward_length", 0) != c.d_ff_exp ||
      f32("expert_weights_scale", 0.0F) != c.expert_weights_scale ||
      flag("expert_weights_norm") != c.expert_weights_norm ||
      u32("target_layer_count", 0) != c.n_layer || !flag("attention.causal") ||
      !flag("hidden_correction") || !flag("hidden_correction.attentive") ||
      u32("hidden_correction.intermediate_size", 0) != c.d_model ||
      r.GetMetadataString("dfly2.mtp_fusion").value_or("") != "slot0" ||
      r.GetMetadataString("dfly2.hidden_correction.attentive.block_mode")
              .value_or("") != "gated" ||
      r.GetMetadataString("dfly2.hidden_correction.attentive.block_kv_in")
              .value_or("") != "hidden_embed" ||
      d->block_size < 2 || d->block_size > 16 || d->ac_layer >= n_layers ||
      d->mask_token <= 0 ||
      static_cast<std::uint32_t>(d->mask_token) >= c.n_vocab) {
    return fail("unsupported hyperparameters");
  }
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    if (kv[i] != idx[i] || kv[i] >= c.n_layer || !c.is_mla[kv[i]])
      return fail("target layer " + std::to_string(kv[i]) +
                  " is not an MLA layer");
  }
  d->kv_layers = kv;
  const float limit = f32("swiglu_limit", 0.0F);
  const bool clamp_shared = flag("shared_expert_swiglu_clamp");

  Queue q(r, error);
  d->layers.resize(n_layers);
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    LayerWeights& L = d->layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    L.is_mla = true;
    L.clamp_exp = limit;
    L.clamp_shexp = clamp_shared ? limit : 0.0F;
    L.n_expert = u32("expert_count", 0);
    L.n_expert_used = u32("expert_used_count", 0);
    if (L.n_expert == 0 || L.n_expert_used == 0 ||
        L.n_expert_used > c.n_expert_used || L.n_expert > c.n_expert ||
        u32("expert_shared_count", 0) != 1) {
      return fail("unsupported experts");
    }
    const bool ok = q.Add(p + "hc_attn_fn.weight", &L.hc_attn_fn) &&
                    q.Add(p + "hc_attn_base.weight", &L.hc_attn_base) &&
                    q.Add(p + "hc_attn_scale.weight", &L.hc_attn_scale) &&
                    q.Add(p + "hc_ffn_fn.weight", &L.hc_ffn_fn) &&
                    q.Add(p + "hc_ffn_base.weight", &L.hc_ffn_base) &&
                    q.Add(p + "hc_ffn_scale.weight", &L.hc_ffn_scale) &&
                    q.Add(p + "attn_norm.weight", &L.attn_norm) &&
                    q.Add(p + "attn_q_a.weight", &L.attn_q_a) &&
                    q.Add(p + "attn_q_a_norm.weight", &L.attn_q_a_norm) &&
                    q.Add(p + "attn_q_b.weight", &L.attn_q_b) &&
                    q.Add(p + "attn_kv_a_mqa.weight", &L.attn_kv_a_mqa) &&
                    q.Add(p + "attn_kv_a_norm.weight", &L.attn_kv_a_norm) &&
                    q.Add(p + "attn_k_b.weight", &L.attn_k_b) &&
                    q.Add(p + "attn_v_b.weight", &L.attn_v_b) &&
                    q.Add(p + "attn_output.weight", &L.attn_output) &&
                    q.Add(p + "ffn_norm.weight", &L.ffn_norm) &&
                    q.Add(p + "ffn_gate_inp.weight", &L.ffn_gate_inp) &&
                    q.Add(p + "exp_probs_b.bias", &L.exp_probs_b) &&
                    q.Add(p + "ffn_gate_exps.weight", &L.ffn_gate_exps) &&
                    q.Add(p + "ffn_up_exps.weight", &L.ffn_up_exps) &&
                    q.Add(p + "ffn_down_exps.weight", &L.ffn_down_exps) &&
                    q.Add(p + "ffn_gate_shexp.weight", &L.ffn_gate_shexp) &&
                    q.Add(p + "ffn_up_shexp.weight", &L.ffn_up_shexp) &&
                    q.Add(p + "ffn_down_shexp.weight", &L.ffn_down_shexp);
    if (!ok)
      return std::nullopt;
    if (L.ffn_gate_shexp.dims.size() != 2 ||
        L.ffn_gate_shexp.dims[1] != c.d_ff_shexp ||
        L.ffn_gate_exps.bytes % L.n_expert != 0) {
      return fail("unexpected expert shapes");
    }
  }
  const std::string h = "hidden_correction.";
  const bool ok = q.Add("output_norm.weight", &d->output_norm) &&
                  q.Add("mtp_fusion.enorm.weight", &d->fuse_enorm) &&
                  q.Add("mtp_fusion.hnorm.weight", &d->fuse_hnorm) &&
                  q.Add("mtp_fusion.eh_proj.weight", &d->fuse_eh) &&
                  q.Add(h + "hidden_norm.weight", &d->corr_hnorm) &&
                  q.Add(h + "embed_norm.weight", &d->corr_enorm) &&
                  q.Add(h + "gate.weight", &d->corr_gate) &&
                  q.Add(h + "up.weight", &d->corr_up) &&
                  q.Add(h + "down.weight", &d->corr_down) &&
                  q.Add(h + "attn_q_in.weight", &d->ac_q_in) &&
                  q.Add(h + "attn_q_a_norm.weight", &d->ac_q_a_norm) &&
                  q.Add(h + "attn_q_b.weight", &d->ac_q_b) &&
                  q.Add(h + "attn_kv_in.weight", &d->ac_kv_in) &&
                  q.Add(h + "attn_kv_a_norm.weight", &d->ac_kv_a_norm) &&
                  q.Add(h + "attn_k_b.weight", &d->ac_k_b) &&
                  q.Add(h + "attn_v_b.weight", &d->ac_v_b) &&
                  q.Add(h + "attn_output.weight", &d->ac_o) &&
                  q.Add(h + "block_gate.weight", &d->ac_block_gate) &&
                  q.Add(h + "block_gate_bias.weight", &d->ac_gate_bias) &&
                  q.Add(h + "block_rel_bias.weight", &d->ac_rel_bias) &&
                  q.Add(h + "block_sink.weight", &d->ac_sink);
  if (!ok)
    return std::nullopt;
  constexpr int kF32 = 0;
  if (d->ac_gate_bias.type != kF32 || d->ac_rel_bias.type != kF32 ||
      d->ac_sink.type != kF32 || d->ac_gate_bias.dims.size() != 2 ||
      d->ac_gate_bias.dims[1] != c.n_head ||
      d->ac_rel_bias.dims != d->ac_gate_bias.dims ||
      d->ac_gate_bias.dims[0] < d->block_size) {
    return fail("unexpected block attention tensors");
  }
  d->ac_slots = static_cast<std::uint32_t>(d->ac_gate_bias.dims[0]);

  StagedDrafter staged{std::move(reader), std::move(q), &d->bytes};
  *out = std::move(d);
  return staged;
}

std::optional<StagedDrafter> StageDflash(const std::filesystem::path& path,
                                         const Config& c,
                                         std::unique_ptr<DflashWeights>* out,
                                         std::string* error) {
  const auto fail = [&](const std::string& what) {
    if (error)
      *error = "glm53 dflash2: " + what;
    return std::nullopt;
  };
  auto reader = core::GgufReader::OpenFile(path, error);
  if (reader == nullptr)
    return std::nullopt;
  const core::GgufReader& r = *reader;
  if (r.GetMetadataString("general.architecture").value_or("") != "dflash" ||
      r.FindTensor("selector_hidden.weight") == nullptr) {
    return fail("not a DFlash2 drafter");
  }
  const auto u32 = [&](std::string_view k) {
    return r.GetMetadataUint32("dflash." + std::string(k)).value_or(0);
  };
  auto d = std::make_unique<DflashWeights>();
  const std::uint32_t n_layers = u32("block_count");
  const std::uint32_t dm = u32("embedding_length");
  d->d_ff = u32("feed_forward_length");
  d->block_size = u32("block_size");
  d->window = u32("attention.sliding_window");
  d->rank = u32("selector_rank");
  d->top_k = u32("selector_top_k");
  const std::uint32_t group = u32("conv_group_size");
  d->groups = group > 0 ? dm / group : 0;
  d->theta = r.GetMetadataFloat32("dflash.rope.freq_base").value_or(1e4F);
  d->eps = r.GetMetadataFloat32("dflash.attention.layer_norm_rms_epsilon")
               .value_or(1e-6F);
  d->mask_token = static_cast<std::int32_t>(
      r.GetMetadataUint32("tokenizer.ggml.mask_token_id").value_or(0));
  // dflash.target_layers counts layer inputs: input k is layer k - 1's output.
  const auto inputs =
      NumberArray<std::uint32_t>(r, "dflash.target_layers", n_layers, 0);
  // The kernels' fixed shapes: Qwen3 attention of 32 x 128 query and 8 x 128
  // key heads, blocks of 8, a top-16 selector of rank 256, two taps.
  if (n_layers == 0 || dm != c.d_model || d->d_ff == 0 || d->d_ff % 256 != 0 ||
      u32("attention.head_count") != 32 ||
      u32("attention.head_count_kv") != 8 ||
      u32("attention.key_length") != 128 ||
      u32("attention.value_length") != 128 || d->block_size != 8 ||
      u32("conv_kernel_size") != 2 || group == 0 || dm % group != 0 ||
      d->rank != 256 || d->top_k != 16 || d->window == 0 ||
      r.GetMetadataBool("dflash.attention.causal").value_or(true) ||
      r.GetMetadataFloat32("dflash.final_logit_softcapping").value_or(0.0F) !=
          0.0F ||
      d->mask_token <= 0 ||
      static_cast<std::uint32_t>(d->mask_token) >= c.n_vocab) {
    return fail("unsupported hyperparameters");
  }
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    if (inputs[i] == 0 || inputs[i] > c.n_layer ||
        (i > 0 && inputs[i] <= inputs[i - 1])) {
      return fail("unsupported target layers");
    }
    d->taps.push_back(inputs[i] - 1);
  }
  Queue q(r, error);
  d->layers.resize(n_layers);
  for (std::uint32_t i = 0; i < n_layers; ++i) {
    DflashLayer& L = d->layers[i];
    const std::string p = "blk." + std::to_string(i) + ".";
    if (!(q.Add(p + "attn_norm.weight", &L.attn_norm) &&
          q.Add(p + "ffn_norm.weight", &L.ffn_norm) &&
          q.Add(p + "attn_q_norm.weight", &L.q_norm) &&
          q.Add(p + "attn_k_norm.weight", &L.k_norm) &&
          q.Add(p + "attn_conv_base", &L.aconv_base) &&
          q.Add(p + "ffn_conv_base", &L.fconv_base) &&
          q.Add(p + "attn_q.weight", &L.wq) &&
          q.Add(p + "attn_k.weight", &L.wk) &&
          q.Add(p + "attn_v.weight", &L.wv) &&
          q.Add(p + "attn_output.weight", &L.wo) &&
          q.Add(p + "ffn_gate.weight", &L.wg) &&
          q.Add(p + "ffn_up.weight", &L.wu) &&
          q.Add(p + "ffn_down.weight", &L.wd) &&
          q.Add(p + "attn_conv_proj.weight", &L.aconv) &&
          q.Add(p + "ffn_conv_proj.weight", &L.fconv))) {
      return std::nullopt;
    }
  }
  if (!(q.Add("fc.weight", &d->fc) &&
        q.Add("enc.output_norm.weight", &d->enc_norm) &&
        q.Add("output_norm.weight", &d->output_norm) &&
        q.Add("selector_hidden.weight", &d->sel_hidden) &&
        q.Add("selector_predecessor.weight", &d->sel_pred) &&
        q.Add("selector_successor.weight", &d->sel_succ))) {
    return std::nullopt;
  }
  constexpr int kF32 = 0, kQ8_0 = 8, kQ4_K = 12, kQ6_K = 14;
  const auto codebook = [&](const DeviceTensor& t) {
    return (t.type == kF32 || t.type == kQ8_0 || t.type == kQ4_K ||
            t.type == kQ6_K) &&
           t.dims.size() == 2 && t.dims[0] == d->rank && t.dims[1] >= c.n_vocab;
  };
  if (d->fc.dims.size() != 2 || d->fc.dims[0] != dm * n_layers ||
      d->fc.dims[1] != dm || !codebook(d->sel_pred) || !codebook(d->sel_succ) ||
      d->layers[0].aconv.dims.size() != 2 ||
      d->layers[0].aconv.dims[1] != 4ULL * d->groups ||
      d->layers[0].aconv_base.type != kF32) {
    return fail("unexpected tensor shapes");
  }
  StagedDrafter staged{std::move(reader), std::move(q), &d->bytes};
  *out = std::move(d);
  return staged;
}

}  // namespace

bool Model::FitExpertCache(std::uint64_t headroom_bytes) {
  if (expert_store_ == nullptr)
    return true;
  const std::uint64_t available = ext::HostAvailableBytes();
  const std::uint64_t cached = expert_store_->GetStats().cache_bytes;
  return expert_store_->Fit(
      cached + (available > headroom_bytes ? available - headroom_bytes : 0));
}

void Model::Embed(std::int32_t id, float* out) const {
  const std::size_t d = config_.d_model;
  const std::size_t row_bytes = token_embd_->size_bytes / config_.n_vocab;
  const auto* row =
      static_cast<const std::uint8_t*>(token_embd_->data) + id * row_bytes;
  switch (token_embd_->type) {
    case core::GgmlType::kQ5_K:
      quant::DequantizeQ5_K(row, out, d);
      break;
    case core::GgmlType::kQ8_0:
      quant::DequantizeQ8_0(row, out, d);
      break;
    case core::GgmlType::kQ6_K:
      quant::DequantizeQ6_K(row, out, d);
      break;
    case core::GgmlType::kQ4_K:
      quant::DequantizeQ4_K(row, out, d);
      break;
    case core::GgmlType::kF32:
      std::copy_n(reinterpret_cast<const float*>(row), d, out);
      break;
    case core::GgmlType::kBF16: {
      const auto* src = reinterpret_cast<const std::uint16_t*>(row);
      for (std::size_t i = 0; i < d; ++i) {
        const std::uint32_t bits = static_cast<std::uint32_t>(src[i]) << 16;
        std::memcpy(out + i, &bits, sizeof(float));
      }
      break;
    }
    default:
      std::fill_n(out, d, 0.0F);
      break;
  }
}

}  // namespace gufo::models::glm53
