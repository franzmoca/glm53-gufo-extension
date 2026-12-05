#include "runtime/glm53_model.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <gufo/ext/experimental/ggml_dequant.hpp>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/experimental/weight_upload.hpp>
#include <gufo/ext/host_budget.hpp>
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

bool ParseConfig(const core::GgufReader& r, Config* c, std::string* error) {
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
  if (!ParseConfig(r, &m->config_, error))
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

  if (options.stream_experts) {
    // Stream the trunk's routed experts (blk.3 to blk.44). blk.45's routed
    // experts stream only with a 43-layer .expert-tails file: drafting runs
    // them at every step, serially, so their misses stall each draft (E51:
    // resident, greedy +1.9% for a 3.5 GiB smaller cache).
    const std::uint32_t trunk_moe_layers = c.n_layer - c.leading_dense;
    const std::string tails = gguf_path.string() + ".expert-tails";
    const std::uint32_t tails_layers = PeekTailsLayers(tails);
    const bool has_mtp_tensors =
        c.nextn_layers > 0 && r.FindTensor("blk." + std::to_string(c.n_layer) +
                                           ".ffn_gate_exps.weight") != nullptr;
    const bool include_mtp_layer =
        has_mtp_tensors && tails_layers == trunk_moe_layers + 1;
    const std::uint32_t moe_layers =
        trunk_moe_layers + (include_mtp_layer ? 1 : 0);
    m->stream_mtp_experts_ = include_mtp_layer && options.load_mtp;

    expert_stream::Layout layout;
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
    expert_stream::Policy policy;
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

  std::uint64_t total = 0;
  for (const auto& u : q.list())
    total += u.info->size_bytes;
  gufo::hip::WeightAllocator alloc(total);
  auto uploader = gufo::hip::WeightUpload::Create(r.GetMappedRegions(), error);
  if (uploader == nullptr)
    return nullptr;
  m->owned_.reserve(q.list().size());
  for (auto& u : q.list()) {
    void* dev = nullptr;
    if (const hipError_t e = alloc.Allocate(&dev, u.info->size_bytes);
        e != hipSuccess) {
      if (error) {
        *error = "glm53: allocation failed for " + std::string(u.info->name) +
                 ": " + hipGetErrorString(e);
      }
      return nullptr;
    }
    m->owned_.push_back(dev);
    u.dst->ptr = dev;
    if (!uploader->CopyMapped(u.info->data, u.info->size_bytes, dev, error)) {
      return nullptr;
    }
  }
  if (!uploader->Finish(error))
    return nullptr;
  m->weight_bytes_ = total;
  return m;
}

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
