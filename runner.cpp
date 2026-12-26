#include "runner.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/gguf_identity.hpp>
#include <gufo/ext/host.hpp>
#include <gufo/ext/host_budget.hpp>
#include <gufo/ext/memory_need.hpp>
#include <gufo/ext/options.hpp>
#include <gufo/ext/prompt_lookup.hpp>
#include <gufo/ext/text.hpp>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chat_template.hpp"
#include "continuation_adapter.hpp"
#include "runtime/glm53_decode.hpp"
#include "runtime/glm53_draft_policy.hpp"
#include "runtime/glm53_model.hpp"
#include "runtime/glm53_mtp_sampling.hpp"
#include "runtime/glm53_need.hpp"
#include "runtime/tokenizer.hpp"
#include "text_contract.hpp"
#include "vision/encoder.hpp"
#include "vision/prompt.hpp"
#include "vision/weights.hpp"

namespace gufo::models::glm53 {
namespace {

using namespace gufo::ext;

constexpr std::string_view kStateAbi = "glm53-flash-gfx1151-state-v1";
constexpr std::uint32_t kDefaultContext = 32768;
constexpr std::uint32_t kPrefillChunk = 2048;
// A streamed prompt pass reads nearly every uncached routed expert once per
// layer, so longer passes read less. Streamed passes are 8,192 tokens, run
// in 2,048-token workspace slices (Decoder::RunTrunkSliced), so the scratch
// grows by the pass-wide rows only and the expert cache keeps its room.
constexpr std::uint32_t kStreamedPrefillChunk = 8192;

// GLM53_STREAMED_PASS overrides the streamed pass length (multiples of
// 2,048) for experiments.
std::uint32_t StreamedPass() {
  const char* env = std::getenv("GLM53_STREAMED_PASS");
  const long n = env != nullptr ? std::strtol(env, nullptr, 10) : 0;
  return n >= 2048 && n % 2048 == 0 ? static_cast<std::uint32_t>(n)
                                    : kStreamedPrefillChunk;
}

std::uint32_t PrefillChunk(bool streamed, std::uint32_t max_context) {
  return streamed ? std::min(StreamedPass(), max_context) : kPrefillChunk;
}

std::unique_ptr<ContinuationAdapter> MakeAdapter(std::shared_ptr<Model> model,
                                                 std::uint32_t context,
                                                 cache::Identity identity,
                                                 std::uint32_t chunk,
                                                 bool speculative) {
  return std::make_unique<ContinuationAdapter>(std::move(model), context,
                                               std::move(identity), chunk,
                                               speculative, kPrefillChunk);
}
bool CountAdapterSlot(const Model& model, std::uint32_t context,
                      std::uint32_t chunk, bool speculative,
                      gufo::hip::LoadCount& count, std::string* error) {
  return ContinuationAdapter::CountSlot(model, context, chunk, speculative,
                                        kPrefillChunk, count, error);
}

constexpr std::uint32_t kDefaultMtpDrafts = 4;
// A DFlash2 block pass on streamed Bartowski IQ3_XXS, Q4_K_M drafter with the
// WMMA 2-bit screening head: one pass whatever the number of drafts it yields.
constexpr double kDflashBlockMs = 5.6;

// DFlash2 options:
// GLM53_DFLASH_MODEL=0 disables the DFlash2 learned acceptance model, full
// 7-token walk and block width pricing (restores E59's MTP-binned policy).
// GLM53_DFLASH_BLOCK_POLICY=1 enables block pricing even when the model is off.
// GLM53_DFLASH_SAMPLED=1 draws sampled requests' drafts from the selector's
// scores (optionally scaled by 1 / GLM53_DFLASH_TEMP), verified by p/q.
bool EnvFlag(const char* name) {
  const char* env = std::getenv(name);
  return env != nullptr && std::string_view(env) == "1";
}
bool DflashModelEnabled() {
  const char* env = std::getenv("GLM53_DFLASH_MODEL");
  return env == nullptr || std::string_view(env) != "0";
}
bool DflashBlockPolicy() {
  static const bool on = EnvFlag("GLM53_DFLASH_BLOCK_POLICY");
  return on;
}
bool DflashSampledDrafts() {
  static const bool on = EnvFlag("GLM53_DFLASH_SAMPLED");
  return on;
}
float DflashSampledTemp() {
  static const float v = [] {
    const char* env = std::getenv("GLM53_DFLASH_TEMP");
    const float t = env != nullptr ? std::strtof(env, nullptr) : 1.0F;
    return t > 0.0F ? t : 1.0F;
  }();
  return v;
}

// Sampled requests draw MTP proposals from the request's distribution
// (GLM53_SAMPLED_DRAFTS=0 restores argmax drafts, which keep same-seed
// replies identical to AR); GLM53_DRAFT_CANDIDATES bounds q's support.
bool SampledDraftsEnabled() {
  const char* env = std::getenv("GLM53_SAMPLED_DRAFTS");
  return env == nullptr || std::string_view(env) != "0";
}

// MTP draft length from measured costs (runtime/glm53_draft_policy.hpp), up
// to --mtp-drafts; GLM53_DRAFT_POLICY=0 restores the GLM53_DRAFT_MIN_P rule.
bool DraftPolicyEnabled() {
  const char* env = std::getenv("GLM53_DRAFT_POLICY");
  return env == nullptr || std::string_view(env) != "0";
}

// GLM53_POLICY_COSTS="draft,v1,v2,..." (ms) replaces the policy's cost
// table; GLM53_POLICY_ONLINE=1 learns it from wall time instead (seeded
// sampled replies then depend on timing); GLM53_POLICY_TRACE=1 logs the
// measured costs to stderr; GLM53_POLICY_SKIP=1 lets it skip drafting
// (E39: it then drafted too rarely on prose).
struct PolicyEnv {
  std::vector<double> costs;
  bool online = false;
  bool trace = false;
  bool skip = false;
};

const PolicyEnv& PolicySettings() {
  static const PolicyEnv env = [] {
    PolicyEnv e;
    if (const char* v = std::getenv("GLM53_POLICY_COSTS")) {
      std::string_view rest(v);
      while (!rest.empty()) {
        const std::size_t comma = rest.find(',');
        e.costs.push_back(
            std::strtod(std::string(rest.substr(0, comma)).c_str(), nullptr));
        rest = comma == std::string_view::npos ? std::string_view{}
                                               : rest.substr(comma + 1);
      }
    }
    const auto on = [](const char* name) {
      const char* v = std::getenv(name);
      return v != nullptr && std::string_view(v) == "1";
    };
    e.online = on("GLM53_POLICY_ONLINE");
    e.trace = on("GLM53_POLICY_TRACE");
    e.skip = on("GLM53_POLICY_SKIP");
    return e;
  }();
  return env;
}

// GLM53_ACCEPT_TRACE=1 logs, for every verified MTP draft, features a learned
// acceptance model could use and the outcome (E49):
// "glm53 accept cycle sampled depth confidence p1 p2 entropy main_pmax
// main_entropy accepted". Greedy requests then draft through the candidate
// picker (the same argmax token).
// Deterministic requests' width policy takes acceptances from the learned
// feature model instead of the session's confidence bins (E49: greedy +1.2%,
// sampled -1.0%). GLM53_ACCEPT_MODEL=0 turns it off, =all also applies it to
// sampled requests.
enum class AcceptModel { kOff, kDeterministic, kAll };

AcceptModel AcceptModelSetting() {
  static const AcceptModel mode = [] {
    const char* v = std::getenv("GLM53_ACCEPT_MODEL");
    if (v == nullptr)
      return AcceptModel::kDeterministic;
    const std::string_view s(v);
    return s == "0"     ? AcceptModel::kOff
           : s == "all" ? AcceptModel::kAll
                        : AcceptModel::kDeterministic;
  }();
  return mode;
}

bool AcceptTraceEnabled() {
  static const bool on = [] {
    const char* v = std::getenv("GLM53_ACCEPT_TRACE");
    return v != nullptr && std::string_view(v) == "1";
  }();
  return on;
}

// Top-two probabilities and entropy (nats) of a softmax over `n` logits.
std::array<float, 3> SoftmaxFeatures(const float* logits, std::size_t n) {
  float top = -INFINITY;
  for (std::size_t i = 0; i < n; ++i)
    top = std::max(top, logits[i]);
  double total = 0.0, weighted = 0.0, p1 = 0.0, p2 = 0.0;
  for (std::size_t i = 0; i < n; ++i) {
    const double z = static_cast<double>(logits[i]) - top;
    const double e = std::exp(z);
    total += e;
    weighted += e * z;
    if (e > p1) {
      p2 = p1;
      p1 = e;
    } else if (e > p2) {
      p2 = e;
    }
  }
  return {static_cast<float>(p1 / total), static_cast<float>(p2 / total),
          static_cast<float>(std::log(total) - weighted / total)};
}

void ObserveVerifyCost(DraftPolicy& policy, std::size_t rows, double ms) {
  const PolicyEnv& env = PolicySettings();
  if (env.trace)
    std::fprintf(stderr, "glm53 policy verify %zu %.3f\n", rows, ms);
  if (env.online)
    policy.ObserveVerify(rows, ms);
}

void ObserveDraftCost(DraftPolicy& policy, std::size_t steps, double ms) {
  const PolicyEnv& env = PolicySettings();
  if (env.trace)
    std::fprintf(stderr, "glm53 policy draft %zu %.3f\n", steps, ms);
  if (env.online)
    policy.ObserveDraftStep(policy.block() ? ms
                                           : ms / static_cast<double>(steps));
}

double MsSince(std::chrono::steady_clock::time_point start) {
  return std::chrono::duration<double, std::milli>(
             std::chrono::steady_clock::now() - start)
      .count();
}

std::size_t DraftCandidates() {
  const char* env = std::getenv("GLM53_DRAFT_CANDIDATES");
  const long long n = env != nullptr ? std::strtoll(env, nullptr, 10) : 0;
  return n > 0 ? std::min<std::size_t>(static_cast<std::size_t>(n),
                                       kMtpCandidates)
               : kMtpCandidates;
}
// Host memory a streamed expert cache leaves free: the first prompt's
// remaining buffers, prefill peaks and margin against swap.
constexpr std::size_t kExpertHeadroomBytes = std::size_t{2} << 30;

// One full-context checkpoint of a session (ContinuationAdapter's
// components): the prompt cache's automatic share per session while experts
// stream.
std::size_t CheckpointBytes(const Config& c, std::uint32_t context, bool mtp) {
  std::size_t mla = 0;
  std::size_t kda = 0;
  for (std::uint32_t il = 0; il < c.n_layer; ++il)
    (c.is_mla[il] ? mla : kda) += 1;
  mla += mtp ? 1 : 0;
  const std::size_t mla_bytes =
      c.kv_lora_rank * (c.n_head == 64 ? sizeof(std::uint16_t) : sizeof(float));
  const std::size_t row =
      sizeof(std::int32_t) +
      mla * (mla_bytes + 2 * c.indexer_head_dim * sizeof(std::uint16_t));
  const std::size_t state =
      kda *
          (static_cast<std::size_t>(c.n_head) * c.kda_head_dim *
               c.kda_head_dim +
           std::size_t{9} * c.kda_d_inner()) *
          sizeof(float) +
      (static_cast<std::size_t>(c.n_vocab) + (mtp ? c.d_model : 0)) *
          sizeof(float);
  return static_cast<std::size_t>(context) * row + state;
}

std::size_t CacheCeilingBytes() {
  return std::max(HostSnapshotCeilingBytes(), HostSnapshotBudgetBytes());
}

bool IsSha256Hex(std::string_view value) noexcept {
  return value.size() == 64 && std::ranges::all_of(value, [](char c) {
           return (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
         });
}

std::vector<std::uint8_t> CompatibilityIdentity(
    std::string_view artifact_fingerprint, std::uint32_t max_context) {
  if (!IsSha256Hex(artifact_fingerprint)) {
    throw std::invalid_argument(
        "GLM-5.3 Flash disk cache requires an artifact fingerprint");
  }
  std::ostringstream identity;
  identity << "schema=gufo-text-continuation-v2\n"
           << "model_kind=glm53\n"
           << "artifact_id=" << ext::kGgufIdentityScheme << ':'
           << artifact_fingerprint << '\n'
           << "tokenizer=glm4-byte-bpe-v1\n"
           << "chat_template=glm53-v1\n"
           << "state_abi=" << kStateAbi << '\n'
           << "payload_layout=glm53-rocm-v1-f32-mla-idx-kda\n"
           << "numerics=glm53-v1\n"
           << "context_tokens=" << max_context << '\n'
           << "position_policy=absolute-v1\n"
           << "prefill_policy=wmma-v1\n";
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

std::vector<std::uint8_t> ProcessIdentity(const void* model,
                                          std::uint32_t max_context) {
  std::ostringstream identity;
  identity << "schema=gufo-process-text-continuation-v1\n"
           << "model_instance=" << model << '\n'
           << "context_tokens=" << max_context << '\n';
  const std::string canonical = identity.str();
  return {canonical.begin(), canonical.end()};
}

/// A prompt with images: the encoder's rows replace the embeddings of its
/// `<|image|>` placeholders during prefill.
struct Glm53ImageContext final : TextPromptContext {
  std::shared_ptr<const vision::Prompt> prompt;
};

class Glm53TextRunnerState final : public TextRunnerState {
public:
  Glm53TextRunnerState(Decoder& session, cache::Adapter& adapter,
                       cache::Slot& slot)
      : session_(&session), adapter_(&adapter), slot_(&slot) {}

  void Invalidate() noexcept override {
    (void)adapter_->Invalidate(*slot_);
    position_ = 0;
    lookup_.Clear();
  }

  /// The prompt's images and the embeddings encoded so far, by image.
  void set_images(std::shared_ptr<const vision::Prompt> prompt) {
    if (prompt != images_)
      embeddings_.clear();
    images_ = std::move(prompt);
    if (images_ != nullptr)
      embeddings_.resize(images_->images.size());
  }
  [[nodiscard]] const vision::Prompt* images() const { return images_.get(); }
  [[nodiscard]] std::vector<std::shared_ptr<const vision::Encoder::Embedding>>&
  embeddings() {
    return embeddings_;
  }

  [[nodiscard]] Decoder& session() const { return *session_; }
  [[nodiscard]] std::size_t position() const noexcept { return position_; }
  void set_position(std::size_t position) noexcept { position_ = position; }
  [[nodiscard]] speculative::PromptLookup<std::int32_t>& lookup() {
    return lookup_;
  }
  [[nodiscard]] DraftPolicy& policy() { return policy_; }
  /// Decode steps taken by this session (the policy's probe clock).
  [[nodiscard]] std::uint64_t NextCycle() { return cycle_++; }

private:
  speculative::PromptLookup<std::int32_t> lookup_;
  std::uint64_t cycle_ = 0;
  DraftPolicy policy_ = [] {
    DraftPolicy p;
    const auto& costs = PolicySettings().costs;
    if (!costs.empty())
      p.SetCosts(costs[0], std::span(costs).subspan(1));
    return p;
  }();
  std::shared_ptr<const vision::Prompt> images_;
  std::vector<std::shared_ptr<const vision::Encoder::Embedding>> embeddings_;
  Decoder* session_{nullptr};
  cache::Adapter* adapter_{nullptr};
  cache::Slot* slot_{nullptr};
  std::size_t position_{0};
};

Glm53TextRunnerState& RequireState(TextRunnerState& state) {
  auto* s = dynamic_cast<Glm53TextRunnerState*>(&state);
  if (s == nullptr) {
    throw std::logic_error("text runner state is not GLM-5.3 Flash");
  }
  return *s;
}

const Glm53TextRunnerState& RequireState(const TextRunnerState& state) {
  return RequireState(const_cast<TextRunnerState&>(state));
}

std::vector<TextRunnerToken> RunnerTokens(
    std::span<const std::int32_t> tokens) {
  std::vector<TextRunnerToken> converted;
  converted.reserve(tokens.size());
  for (const std::int32_t t : tokens) {
    if (t < 0) {
      throw std::invalid_argument(
          "GLM-5.3 Flash token ID must not be negative");
    }
    converted.push_back(static_cast<TextRunnerToken>(t));
  }
  return converted;
}

std::vector<std::int32_t> EngineTokens(
    std::span<const TextRunnerToken> tokens) {
  std::vector<std::int32_t> converted;
  converted.reserve(tokens.size());
  for (const TextRunnerToken t : tokens) {
    if (t > static_cast<TextRunnerToken>(
                std::numeric_limits<std::int32_t>::max())) {
      throw std::invalid_argument(
          "GLM-5.3 Flash token ID exceeds engine range");
    }
    converted.push_back(static_cast<std::int32_t>(t));
  }
  return converted;
}

class Glm53TextRunner final : public HipTextModelRunner {
public:
  Glm53TextRunner(std::shared_ptr<Model> model, std::string model_name,
                  std::uint32_t max_context, std::string artifact_fingerprint,
                  std::size_t sessions, bool use_mtp, std::uint32_t mtp_drafts,
                  std::size_t ram_share_bytes,
                  std::shared_ptr<vision::Encoder> encoder,
                  bool vision_on_demand)
      : model_(std::move(model)),
        encoder_(std::move(encoder)),
        vision_on_demand_(vision_on_demand),
        model_name_(std::move(model_name)),
        max_context_(max_context),
        sessions_(sessions),
        use_mtp_(use_mtp),
        mtp_drafts_(mtp_drafts),
        ram_share_bytes_(ram_share_bytes),
        chunk_(PrefillChunk(model_->streams_experts(), max_context)),
        eos_id_(model_->tokenizer().eos()),
        eot_id_(model_->tokenizer().Find(GlmTokens::kEndOfText)),
        user_id_(model_->tokenizer().Find(GlmTokens::kUser)),
        obs_id_(model_->tokenizer().Find(GlmTokens::kObservation)) {
    component_identity_ =
        artifact_fingerprint.empty()
            ? ProcessIdentity(model_.get(), max_context_)
            : CompatibilityIdentity(artifact_fingerprint, max_context_);
  }

  [[nodiscard]] std::string ToolDialectId() const override {
    return std::string(kToolDialectId);
  }

  [[nodiscard]] ReasoningTags ReasoningBudgetTags() const override {
    return {GlmTokens::kThinkOpen,
            GlmTokens::kThinkClose,
            {GlmTokens::kThinkClose}};
  }

  [[nodiscard]] std::unique_ptr<ComponentCacheResources>
  CreateComponentCacheResources(cache::ResourceLedger& ledger,
                                std::size_t ram) const override {
    (void)ram;
    auto adapter = MakeAdapter(model_, max_context_, component_identity_,
                               chunk_, use_mtp_);
    return hip::CreateHipComponentCacheResources(
        std::move(adapter), ledger,
        {[] { return CacheCeilingBytes(); },
         [](std::string_view msg) { server::Logger::Warn("cache", msg); },
         [](std::string_view msg) { server::Logger::Info("cache", msg); },
         kBatchTransferStreams + sessions_});
  }

  [[nodiscard]] std::unique_ptr<TextRunnerState> BindComponentState(
      cache::Adapter& adapter, cache::Slot& slot) const override {
    auto& glm = dynamic_cast<ContinuationAdapter&>(adapter);
    return std::make_unique<Glm53TextRunnerState>(glm.GetSession(slot), adapter,
                                                  slot);
  }

  void ReconcileComponentState(TextRunnerState& state,
                               std::size_t position) const override {
    auto& glm = RequireState(state);
    if (glm.session().position() != position) {
      throw std::logic_error("GLM-5.3 Flash component state position differs");
    }
    glm.set_position(position);
  }

  [[nodiscard]] TextRunnerDescriptor Descriptor() const override {
    return {
        .model_id = model_name_,
        .state_abi = std::string(kStateAbi),
        .max_context = max_context_,
        .capabilities =
            TextRunnerCapabilities{
                .supports_vision = encoder_ != nullptr,
                .incremental_prefill = true,
                .final_token_advance_required = false,
                .incremental_text_is_exact = true,
                .multi_token_decode = use_mtp_,
                .batched_multi_token_decode = false,
                .batched_multi_token_decode_max_width = 1,
                .prefix_reuse = true,
                .in_pass_checkpoint = false,
                .max_in_pass_checkpoints = 0,
            },
        .sampling_defaults = SamplingDefaults(),
        .scheduling = {.pass_tokens = chunk_,
                       .max_layer_groups = 1,
                       .max_yield_decode_width = 1},
    };
  }

  [[nodiscard]] TextRunnerResourceClaim ResourceClaim() const override {
    std::size_t free_bytes = 0;
    std::size_t total_bytes = 0;
    std::optional<std::size_t> capacity;
    if (hipMemGetInfo(&free_bytes, &total_bytes) == hipSuccess) {
      capacity = free_bytes;
    }
    // Serving sizes a streamed expert cache after the sessions and the
    // prompt cache, whose automatic budget is the share per session.
    TextRunnerExpertCacheClaim experts{};
    if (auto* store = model_->expert_store()) {
      experts.store = store;
      experts.headroom_bytes = kExpertHeadroomBytes;
      experts.prompt_cache_share_per_session_bytes = ram_share_bytes_;
    }
    return {
        .resident_weights_bytes =
            static_cast<std::size_t>(model_->weight_bytes()) +
            (encoder_ != nullptr ? encoder_->ResidentBytes() : 0),
        .state_capacity_bytes = capacity,
        .per_request_state_bytes = std::nullopt,
        .temporary_scratch_bytes = std::nullopt,
        .retained_snapshot_capacity_bytes = HostSnapshotBudgetBytes(),
        .retained_snapshot_ceiling_bytes = CacheCeilingBytes(),
        .requires_device_runtime_lock = true,
        .prompt_state_bytes_per_token = std::nullopt,
        .prompt_admission_budget_bytes = std::nullopt,
        .prompt_admission_available_bytes = {},
        .demand_mapped_state_bytes = std::nullopt,
        .expert_cache = experts,
    };
  }

  [[nodiscard]] std::vector<TextExecutionPlan> SupportedPlans() const override {
    return {{.kind = TextExecutionPlanKind::kSerial, .physical_width = 1}};
  }

  [[nodiscard]] std::shared_ptr<const sampling::ConstraintVocabulary>
  BuildConstraintVocabulary() const override {
    return std::make_shared<const sampling::ConstraintVocabulary>(
        static_cast<std::uint32_t>(model_->config().n_vocab),
        [this](std::uint32_t id) {
          return sampling::ConstraintVocabulary::Piece{
              DecodeToken(static_cast<std::int32_t>(id)),
              IsStopToken(static_cast<std::int32_t>(id))};
        });
  }

  [[nodiscard]] std::uint32_t VocabularySize() const override {
    return model_->config().n_vocab;
  }

  [[nodiscard]] std::vector<TextRunnerToken> Tokenize(
      std::string_view text) const override {
    return RunnerTokens(model_->tokenizer().EncodeWithSpecials(text));
  }

  [[nodiscard]] std::optional<std::vector<TextRunnerToken>> RenderAndTokenize(
      const ChatRequest& request) const override {
    std::vector<ContentSpan> spans;
    const std::string rendered = RenderChat(request, nullptr, &spans);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty())
      return std::nullopt;
    return tokens;
  }

  [[nodiscard]] std::optional<std::string> RenderPrompt(
      const ChatRequest& request) const override {
    return RenderChat(request);
  }

  [[nodiscard]] ext::InitialOutputState InitialOutputState(
      const ChatRequest& request) const override {
    if (!request.messages.empty() &&
        request.messages.back().role == ext::ChatRole::kAssistant) {
      return ext::InitialOutputState::kAuto;
    }
    return request.reasoning.enabled.value_or(true)
               ? ext::InitialOutputState::kReasoning
               : ext::InitialOutputState::kContent;
  }

  [[nodiscard]] std::optional<TextPreparedPrompt> PreparePrompt(
      const ChatRequest& request) const override {
    if (HasImages(request)) {
      auto prompt = std::make_shared<const vision::Prompt>(Images(request));
      auto context = std::make_shared<Glm53ImageContext>();
      context->cache_identity = prompt->cache_identity;
      context->cache_prefixes = prompt->cache_prefixes;
      context->prompt = prompt;
      return TextPreparedPrompt{RunnerTokens(prompt->tokens),
                                std::move(context),
                                prompt->stable_prefix_tokens};
    }
    std::vector<ContentSpan> spans;
    std::size_t stable = 0;
    const std::string rendered = RenderChat(request, nullptr, &spans, &stable);
    auto tokens =
        RunnerTokens(model_->tokenizer().EncodeWithSpecials(rendered, spans));
    if (tokens.empty())
      return std::nullopt;
    TextPreparedPrompt prepared{std::move(tokens), nullptr};
    prepared.cache_prefix_tokens = model_->tokenizer().TokensBefore(
        rendered, stable, prepared.tokens.size(), spans);
    return prepared;
  }

  [[nodiscard]] std::optional<std::size_t> CountPromptTokens(
      const ChatRequest& request) const override {
    if (HasImages(request))
      return Images(request).tokens.size();
    const auto prompt = PreparePrompt(request);
    if (!prompt)
      return std::nullopt;
    return prompt->tokens.size();
  }

  void SetPromptContext(
      TextRunnerState& state,
      std::shared_ptr<const TextPromptContext> context) const override {
    std::shared_ptr<const vision::Prompt> prompt;
    if (context != nullptr) {
      const auto* images =
          dynamic_cast<const Glm53ImageContext*>(context.get());
      if (images == nullptr)
        throw std::invalid_argument("invalid GLM-5.3 Flash prompt context");
      prompt = images->prompt;
    }
    RequireState(state).set_images(std::move(prompt));
  }

  [[nodiscard]] std::string Decode(
      std::span<const TextRunnerToken> tokens) const override {
    std::string text;
    for (const std::int32_t t : EngineTokens(tokens))
      text += DecodeToken(t);
    return text;
  }

  void PreparePrefixReuse(
      TextRunnerState& state,
      std::span<const TextRunnerToken> prefix) const override {
    if (RequireState(state).position() != prefix.size()) {
      throw std::logic_error(
          "GLM-5.3 Flash reused prefix does not match checkpoint");
    }
    RequireState(state).lookup().BeginRequest();
  }

  [[nodiscard]] TextPrefillStep Prefill(
      TextRunnerState& state, std::span<const TextRunnerToken> prompt,
      std::size_t offset, std::size_t max_input_tokens) const override {
    auto& glm = RequireState(state);
    if (offset != glm.position() || offset != glm.session().position()) {
      throw std::logic_error(
          "GLM-5.3 Flash prefill offset does not match retained state");
    }
    if (offset >= prompt.size()) {
      throw std::logic_error("GLM-5.3 Flash prefill has no remaining input");
    }
    const std::size_t consumed =
        std::min<std::size_t>(max_input_tokens, prompt.size() - offset);
    const auto tokens = EngineTokens(prompt.subspan(offset, consumed));
    glm.lookup().BeginRequest();
    SetInputRows(glm, offset, offset + consumed);
    std::string error;
    const bool ok = glm.session().Prefill(tokens.data(), tokens.size(), &error);
    glm.session().set_input_rows({});
    if (!ok) {
      UnloadVisionIfOnDemand();
      throw std::runtime_error("GLM-5.3 Flash prefill failed: " + error);
    }
    glm.set_position(offset + consumed);
    const bool decode_ready = (offset + consumed == prompt.size());
    if (decode_ready)
      UnloadVisionIfOnDemand();
    return {.consumed_tokens = consumed, .decode_ready = decode_ready};
  }

  [[nodiscard]] TextDecodeSelection SelectNext(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& glm = RequireState(state);
    if (glm.position() >= max_context_)
      return Stop();
    return Select(glm, sampler);
  }

  [[nodiscard]] std::optional<TextDecodeSelection> PreviewFirstToken(
      TextRunnerState& state, sampling::SamplerState& sampler) const override {
    auto& glm = RequireState(state);
    if (glm.position() >= max_context_)
      return Stop();
    return Select(glm, sampler);
  }

  void Advance(TextRunnerState& state, TextRunnerToken token) const override {
    auto& glm = RequireState(state);
    const std::int32_t tok = EngineTokens(std::span(&token, 1)).front();
    std::string error;
    if (!glm.session().Step(tok, &error)) {
      throw std::runtime_error("GLM-5.3 Flash decode failed: " + error);
    }
    glm.set_position(glm.position() + 1);
  }

  [[nodiscard]] TextDecodeStep DecodeStep(
      TextRunnerState& state, std::size_t max_tokens,
      sampling::SamplerState& sampler) const override {
    auto& glm = RequireState(state);
    Decoder& session = glm.session();
    TextDecodeStep step;
    if (max_tokens == 0)
      return step;
    if (glm.position() >= max_context_) {
      step.stop = true;
      return step;
    }

    sampling::SamplerState work = sampler;
    TextDecodeSelection anchor = Select(glm, work);
    const std::size_t room = std::min<std::size_t>(
        {max_tokens - 1, max_context_ - glm.position() - 1,
         Decoder::kVerifyMax - 1});

    std::vector<std::int32_t> proposals;
    // Sampled MTP drafts: proposals drawn from q, verified by p/q
    // acceptance. Empty for argmax drafts and prompt-lookup copies, which
    // verify by an exact target draw.
    std::vector<MtpProposal> sampled_drafts;
    // DFlash2 proposes its selector's first choice unless sampled proposals
    // are asked for (E60: no gain over that).
    const bool sampled = sample_drafts_ &&
                         (!session.dflash_enabled() || DflashSampledDrafts()) &&
                         work.config().uses_random_sampling();
    std::vector<float> confidences;
    std::vector<double> accepts;
    const bool atrace = AcceptTraceEnabled();
    const AcceptModel model_mode = AcceptModelSetting();
    // The MTP learned model (E49) was fitted on MTP drafts; DFlash2 has its
    // own learned acceptance model over the selector's top-16 features.
    const bool dflash_learned = draft_policy_ && session.dflash_enabled() &&
                                DflashModelEnabled() && !sampled;
    const bool learned = draft_policy_ && !session.dflash_enabled() &&
                         (model_mode == AcceptModel::kAll ||
                          (model_mode == AcceptModel::kDeterministic &&
                           !work.config().uses_random_sampling()));
    const bool features = atrace || learned || dflash_learned;
    std::vector<std::array<float, 3>> head_features;
    std::array<float, 3> main_features{};
    std::uint64_t trace_cycle = 0;
    speculative::PromptLookup<std::int32_t>::Match copy{};
    if (!anchor.stop && room > 0 && use_mtp_) {
      copy = Copy(glm, static_cast<std::int32_t>(anchor.token), work, room,
                  &proposals);
      const std::uint64_t cycle = glm.NextCycle();
      trace_cycle = cycle;
      if (atrace) {
        const auto& last = session.LastLogits();
        main_features = SoftmaxFeatures(last.data(), last.size());
      }
      if (proposals.empty() && mtp_drafts_ > 0 &&
          (session.mtp_enabled() || session.dfly_enabled() ||
           session.dflash_enabled()) &&
          (!draft_policy_ || !PolicySettings().skip ||
           glm.policy().ShouldDraft(sampled, cycle))) {
        std::string error;
        const std::uint32_t want = static_cast<std::uint32_t>(
            std::min<std::size_t>(mtp_drafts_, room));
        bool drafted = false;
        DraftPolicy& policy = glm.policy();
        if (session.dflash_enabled() &&
            (dflash_learned || DflashBlockPolicy()) && !policy.block()) {
          const auto& costs = PolicySettings().costs;
          policy.UseBlockDraft(costs.empty() ? kDflashBlockMs : costs[0]);
        }
        const Decoder::DraftMore more = [&](float confidence) {
          confidences.push_back(confidence);
          if (dflash_learned && head_features.size() == confidences.size()) {
            const auto& h = head_features.back();
            accepts.push_back(DraftPolicy::LearnedDflashAcceptance(
                h[0], h[1], h[2], accepts.size(),
                work.config().uses_random_sampling()));
            // All 7 lattice positions are already on host: walk the full block
            // so Width() picks the globally optimal prefix.
            return true;
          }
          if (learned && head_features.size() == confidences.size()) {
            const auto& h = head_features.back();
            accepts.push_back(DraftPolicy::LearnedAcceptance(
                confidence, h[0], h[1], h[2], accepts.size(), sampled));
          } else {
            accepts.push_back(policy.Acceptance(confidence, sampled));
          }
          return policy.Continue(accepts, want);
        };
        const Decoder::DraftMore* more_ptr = draft_policy_ ? &more : nullptr;
        const auto draft_start = std::chrono::steady_clock::now();
        // MTP drafts one token a step from the head's candidates; DFlash2
        // walks its selector's 16 candidates a position. Either way the
        // picker, when set, makes the request's own choice among them.
        const auto run_draft = [&](const Decoder::DraftPicker* pick) {
          const auto a = static_cast<std::int32_t>(anchor.token);
          return session.dflash_enabled()
                     ? session.DraftDflash(a, want, &proposals, &error, pick,
                                           more_ptr)
                     : session.DraftMtp(a, want, &proposals, &error, pick,
                                        more_ptr);
        };
        if (session.dfly_enabled()) {
          // DFly2 drafts the block's argmax tokens; the verify pass checks
          // each against the request's own draw.
          drafted = session.DraftDfly(static_cast<std::int32_t>(anchor.token),
                                      want, &proposals, &error, more_ptr);
        } else if (sampled) {
          // An independent proposal stream seeded from the request's RNG;
          // verification keeps its own draws after it.
          std::uint64_t draft_rng =
              sampling::NextRandom(work.mutable_rng_state());
          sampling::SamplerState draft = work.WithoutConstraint();
          draft.Accept(anchor.token);
          const Decoder::DraftPicker pick = [&](const std::int32_t* ids,
                                                const float* logits,
                                                std::size_t count,
                                                float* confidence) {
            MtpCandidates c =
                SortMtpCandidates(ids, logits, count, draft_candidates_);
            if (session.dflash_enabled()) {
              const float t = DflashSampledTemp();
              if (t != 1.0F) {
                for (std::size_t i = 0; i < c.size; ++i)
                  c.values[i] /= t;
              }
            }
            if (features)
              head_features.push_back(SoftmaxFeatures(c.values.data(), c.size));
            sampled_drafts.push_back(SampleMtpProposal(c, draft, &draft_rng));
            const MtpProposal& q = sampled_drafts.back();
            draft.Accept(q.token);
            *confidence = q.probability;
            return static_cast<std::int32_t>(q.token);
          };
          drafted = run_draft(&pick);
          sampled_drafts.resize(proposals.size());
        } else if (!work.config().uses_random_sampling() &&
                   !work.config().can_use_unmodified_argmax()) {
          // Deterministic requests whose choice is not the raw argmax
          // (penalties, grammar, reasoning budget, top_k 1): draft the
          // request's own choice among the MTP candidates.
          sampling::SamplerState draft = work;
          draft.Accept(anchor.token);
          const Decoder::DraftPicker pick = [&](const std::int32_t* ids,
                                                const float* logits,
                                                std::size_t count,
                                                float* confidence) {
            const MtpCandidates c =
                SortMtpCandidates(ids, logits, count, draft_candidates_);
            if (features)
              head_features.push_back(SoftmaxFeatures(c.values.data(), c.size));
            sampling::TokenId token = 0;
            try {
              token = PickMtpDraft(c, draft, confidence);
            } catch (const std::exception&) {
              // No candidate the grammar allows: propose the raw argmax.
              token = c.ids[0];
              *confidence = 0.0F;
              draft = draft.WithoutConstraint();
            }
            draft.Accept(token);
            return static_cast<std::int32_t>(token);
          };
          drafted = run_draft(&pick);
        } else if (features) {
          const Decoder::DraftPicker pick = [&](const std::int32_t* ids,
                                                const float* logits,
                                                std::size_t count,
                                                float* confidence) {
            const MtpCandidates c =
                SortMtpCandidates(ids, logits, count, draft_candidates_);
            head_features.push_back(SoftmaxFeatures(c.values.data(), c.size));
            *confidence = head_features.back()[0];
            return static_cast<std::int32_t>(c.ids[0]);
          };
          drafted = run_draft(&pick);
        } else {
          drafted = run_draft(nullptr);
        }
        if (!drafted) {
          throw std::runtime_error("GLM-5.3 Flash draft failed: " + error);
        }
        if (!proposals.empty()) {
          ObserveDraftCost(policy, proposals.size(), MsSince(draft_start));
        }
        if (draft_policy_ && !accepts.empty()) {
          const std::size_t width =
              policy.Width(accepts, PolicySettings().skip || dflash_learned);
          proposals.resize(width);
          confidences.resize(width);
          if (!sampled_drafts.empty())
            sampled_drafts.resize(width);
        }
      }
    }

    if (anchor.stop || proposals.empty()) {
      step.stop = anchor.stop;
      if (anchor.stop) {
        step.terminal_logprobs = std::move(anchor.logprobs);
      } else {
        const auto tok = static_cast<std::int32_t>(anchor.token);
        step.selections.push_back(std::move(anchor));
        std::string error;
        const auto step_start = std::chrono::steady_clock::now();
        const bool stepped = session.Step(tok, &error);
        if (stepped && use_mtp_)
          ObserveVerifyCost(glm.policy(), 1, MsSince(step_start));
        if (!stepped) {
          throw std::runtime_error("GLM-5.3 Flash decode failed: " + error);
        }
        glm.set_position(session.position());
      }
      sampler.CopyDrawStateFrom(work);
      return step;
    }

    const auto anchor_tok = static_cast<std::int32_t>(anchor.token);
    work.Accept(anchor.token);
    step.selections.push_back(std::move(anchor));

    std::vector<std::int32_t> verify_tokens;
    verify_tokens.reserve(1 + proposals.size());
    verify_tokens.push_back(anchor_tok);
    verify_tokens.insert(verify_tokens.end(), proposals.begin(),
                         proposals.end());

    std::string error;
    const auto verify_start = std::chrono::steady_clock::now();
    if (!session.VerifyTokens(verify_tokens.data(), verify_tokens.size(),
                              &error)) {
      throw std::runtime_error("GLM-5.3 Flash verify failed: " + error);
    }
    if (PolicySettings().trace) {
      std::fprintf(stderr, "glm53 policy pass %zu %.3f\n", verify_tokens.size(),
                   MsSince(verify_start));
    }

    std::uint32_t kept = 1;
    bool rejected = false;
    const std::size_t vocab = model_->config().n_vocab;
    for (std::uint32_t i = 0; i < proposals.size(); ++i) {
      const std::span<const float> logits(session.PassLogits(i), vocab);
      std::int32_t token = 0;
      if (!sampled_drafts.empty()) {
        const MtpVerification v =
            VerifyMtpProposal(logits, sampled_drafts[i], work);
        token = static_cast<std::int32_t>(v.token);
        if (!v.accepted) {
          work.DeferSample(v.token);
          rejected = true;
          break;
        }
      } else {
        token = static_cast<std::int32_t>(work.Sample(logits));
        if (token != proposals[i]) {
          work.DeferSample(static_cast<sampling::TokenId>(token));
          rejected = true;
          break;
        }
      }
      auto logprobs =
          sampling::CollectLogprobs(logits, static_cast<TextRunnerToken>(token),
                                    sampler.config().logprobs);
      if (glm.stop_at_eos() && IsStopToken(token)) {
        step.stop = true;
        step.terminal_logprobs = std::move(logprobs);
        break;
      }
      work.Accept(static_cast<sampling::TokenId>(token));
      ++kept;
      step.selections.push_back({.stop = false,
                                 .token = static_cast<TextRunnerToken>(token),
                                 .piece = DecodeToken(token),
                                 .logprobs = std::move(logprobs)});
    }

    if (!session.Keep(kept, &error)) {
      throw std::runtime_error("GLM-5.3 Flash Keep failed: " + error);
    }
    DraftPolicy& policy = glm.policy();
    ObserveVerifyCost(policy, verify_tokens.size(), MsSince(verify_start));
    if (copy.length == 0 && !confidences.empty()) {
      policy.ObserveOutcome(confidences, kept - 1, rejected, sampled);
    }
    if (atrace && copy.length == 0) {
      const std::size_t seen = std::min<std::size_t>(
          kept - 1 + (rejected ? 1 : 0),
          std::min(confidences.size(), head_features.size()));
      for (std::size_t i = 0; i < seen; ++i) {
        const auto& h = head_features[i];
        std::fprintf(stderr,
                     "glm53 accept %llu %d %zu %.5f %.5f %.5f %.4f %.5f %.4f "
                     "%d\n",
                     static_cast<unsigned long long>(trace_cycle),
                     sampled ? 1 : 0, i, confidences[i], h[0], h[1], h[2],
                     main_features[0], main_features[2], i < kept - 1 ? 1 : 0);
      }
    }
    glm.set_position(session.position());
    if (copy.length != 0) {
      glm.lookup().Observe(copy.start, proposals.size(), kept - 1);
    }
    sampler.CopyDrawStateFrom(work);
    step.draft_rounds = 1;
    step.draft_tokens = proposals.size();
    step.draft_accepted_tokens = kept - 1;
    return step;
  }

  [[nodiscard]] std::size_t CheckpointPosition(
      const TextRunnerState& state) const override {
    return RequireState(state).position();
  }

private:
  [[nodiscard]] std::string DecodeToken(std::int32_t token) const {
    return model_->tokenizer().Decode(token);
  }

  static bool HasImages(const ChatRequest& request) {
    return std::ranges::any_of(request.messages,
                               [](const auto& m) { return !m.images.empty(); });
  }

  vision::Prompt Images(const ChatRequest& request) const {
    if (encoder_ == nullptr) {
      throw std::invalid_argument(
          "image input requires the GLM-5.3 Flash mmproj-BF16.gguf sidecar");
    }
    const vision::Weights& weights = encoder_->weights();
    return vision::Prepare(request, model_->tokenizer(),
                           {.encoder_identity = encoder_->identity(),
                            .min_pixels = weights.min_pixels,
                            .max_pixels = weights.max_pixels});
  }

  void UnloadVisionIfOnDemand() const {
    if (!vision_on_demand_ || encoder_ == nullptr ||
        encoder_->ResidentBytes() == 0) {
      return;
    }
    const std::lock_guard lock(encode_mutex_);
    if (encoder_->ResidentBytes() == 0)
      return;
    encoder_->Unload();
    if (auto* store = model_->expert_store())
      (void)store->Restore();
  }

  /// Encodes the images whose rows fall in [begin, end) and points the
  /// decoder at them; embeddings of images ending before `end` are dropped
  /// after use by the next call.
  void SetInputRows(Glm53TextRunnerState& glm, std::size_t begin,
                    std::size_t end) const {
    const vision::Prompt* images = glm.images();
    if (images == nullptr) {
      UnloadVisionIfOnDemand();
      return;
    }
    auto& embeddings = glm.embeddings();
    std::vector<Decoder::InputRows> rows;
    for (std::size_t i = 0; i < images->images.size(); ++i) {
      const vision::PromptImage& image = images->images[i];
      const std::size_t first = image.position;
      const std::size_t last = first + image.layout.rows();
      if (last <= begin) {
        embeddings[i].reset();
        continue;
      }
      if (first >= end)
        break;
      if (embeddings[i] == nullptr) {
        const std::lock_guard lock(encode_mutex_);
        if (vision_on_demand_ && encoder_->ResidentBytes() == 0) {
          if (auto* store = model_->expert_store())
            (void)store->Release(encoder_->WeightBytes());
        }
        try {
          const core::Image canvas = vision::Canvas(*image.image, image.layout);
          embeddings[i] = encoder_->Encode(canvas);
        } catch (...) {
          if (vision_on_demand_) {
            encoder_->Unload();
            if (auto* store = model_->expert_store())
              (void)store->Restore();
          }
          throw;
        }
      }
      rows.push_back({static_cast<std::uint32_t>(first),
                      static_cast<std::uint32_t>(image.layout.rows()),
                      embeddings[i]->data()});
    }
    if (vision_on_demand_ &&
        (images->images.empty() || images->images.back().position < end)) {
      UnloadVisionIfOnDemand();
    }
    glm.session().set_input_rows(std::move(rows));
  }

  [[nodiscard]] bool IsStopToken(std::int32_t token) const noexcept {
    return token == eos_id_ || (eot_id_ >= 0 && token == eot_id_) ||
           (user_id_ >= 0 && token == user_id_) ||
           (obs_id_ >= 0 && token == obs_id_);
  }

  static TextDecodeSelection Stop() {
    TextDecodeSelection selection;
    selection.stop = true;
    return selection;
  }

  speculative::PromptLookup<std::int32_t>::Match Copy(
      Glm53TextRunnerState& glm, std::int32_t anchor,
      const sampling::SamplerState& sampler, std::size_t cap,
      std::vector<std::int32_t>* copies) const {
    using Lookup = speculative::PromptLookup<std::int32_t>;
    Lookup& lk = glm.lookup();
    const std::vector<std::int32_t>& committed = glm.session().History();
    if (!lk.Step(committed.size()))
      return {};
    const bool sampled = !sampler.config().can_use_unmodified_argmax();
    cap = std::min<std::size_t>(cap, Decoder::kVerifyMax - 1);
    lk.Extend(committed, sampled);
    const auto match =
        lk.Find(committed, std::span<const std::int32_t>(&anchor, 1),
                sampled ? Lookup::kSampledMinMatch : Lookup::kMinMatch, false);
    if (match.length == 0)
      return {};
    const std::size_t avail = std::min(cap, committed.size() - match.start);
    while (copies->size() < avail) {
      const std::int32_t token = committed[match.start + copies->size()];
      copies->push_back(token);
      if (IsStopToken(token))
        break;
    }
    return copies->empty() ? Lookup::Match{} : match;
  }

  TextDecodeSelection Select(Glm53TextRunnerState& glm,
                             sampling::SamplerState& sampler) const {
    const auto& logits = glm.session().LastLogits();
    if (logits.size() != model_->config().n_vocab) {
      throw std::runtime_error("GLM-5.3 Flash token selection has no logits");
    }
    const auto token = static_cast<std::int32_t>(sampler.Sample(logits));
    const bool stop = glm.stop_at_eos() && IsStopToken(token);
    return {.stop = stop,
            .token = static_cast<TextRunnerToken>(token),
            .piece = stop ? std::string{} : DecodeToken(token),
            .logprobs = sampling::CollectLogprobs(
                logits, static_cast<TextRunnerToken>(token),
                sampler.config().logprobs)};
  }

  std::shared_ptr<Model> model_;
  std::shared_ptr<vision::Encoder> encoder_;
  bool vision_on_demand_{false};
  mutable std::mutex encode_mutex_;
  std::string model_name_;
  std::uint32_t max_context_;
  std::size_t sessions_;
  bool use_mtp_;
  std::uint32_t mtp_drafts_;
  bool sample_drafts_ = SampledDraftsEnabled();
  bool draft_policy_ = DraftPolicyEnabled();
  std::size_t draft_candidates_ = DraftCandidates();
  std::size_t ram_share_bytes_;
  std::uint32_t chunk_;  // tokens per prompt pass
  std::int32_t eos_id_;
  std::int32_t eot_id_;
  std::int32_t user_id_;
  std::int32_t obs_id_;
  cache::Identity component_identity_;
};

}  // namespace

std::shared_ptr<ext::TextModelRunner> CreateGlm53TextRunner(
    const ext::TextRunnerOptions& options, std::string* error) {
  const auto set_error = [&](std::string msg) {
    if (error != nullptr)
      *error = std::move(msg);
  };
  if (options.speculative.backend != ext::TextSpeculativeBackend::kDisabled &&
      options.speculative.backend != ext::TextSpeculativeBackend::kMtp &&
      options.speculative.backend != ext::TextSpeculativeBackend::kDFlash) {
    set_error(
        "GLM-5.3 Flash uses its embedded MTP layer (blk.45): pass "
        "--speculative mtp, or a drafter with --dfly-model or "
        "--dflash-model");
    return nullptr;
  }
  // A DFly2 drafter GGUF replaces blk.45 as the drafter.
  std::string dfly_path;
  if (const auto* path = ext::FindOption<std::string>(options.provider_options,
                                                      "--dfly-model")) {
    dfly_path = *path;
  }
  // So does a DFlash2 drafter GGUF (Gufo's --dflash-model).
  std::string dflash_path;
  if (options.speculative.backend == ext::TextSpeculativeBackend::kDFlash) {
    dflash_path = options.speculative.draft_model_path;
    if (dflash_path.empty()) {
      set_error("GLM-5.3 Flash DFlash2 needs --dflash-model");
      return nullptr;
    }
  }
  if (!dfly_path.empty() && !dflash_path.empty()) {
    set_error("pass one drafter: --dfly-model or --dflash-model");
    return nullptr;
  }
  if (options.session_count == 0) {
    set_error("HTTP session count must be at least one");
    return nullptr;
  }

  std::int64_t mtp_drafts_opt = kDefaultMtpDrafts;
  bool drafts_set = false;
  if (const char* env = std::getenv("GLM53_MTP_DRAFTS")) {
    mtp_drafts_opt = std::strtoll(env, nullptr, 10);
    drafts_set = true;
  }
  if (const auto* val = ext::FindOption<std::int64_t>(options.provider_options,
                                                      "--mtp-drafts")) {
    mtp_drafts_opt = *val;
    drafts_set = true;
  }
  if (mtp_drafts_opt < 1 ||
      mtp_drafts_opt >= static_cast<std::int64_t>(Decoder::kVerifyMax)) {
    set_error("--mtp-drafts must be 1 to 7");
    return nullptr;
  }

  std::shared_ptr<const core::GgufReader> reader = options.reader;
  if (!reader) {
    std::string load_error;
    auto owner = core::GgufReader::OpenFile(options.model_path, &load_error);
    if (!owner) {
      set_error("Failed to open GGUF: " + load_error);
      return nullptr;
    }
    reader = std::shared_ptr<const core::GgufReader>(std::move(owner));
  }

  LoadOptions load_options;
  const bool use_dfly = !dfly_path.empty();
  const bool use_dflash = !dflash_path.empty();
  const bool use_drafter = use_dfly || use_dflash;
  // Speculative decoding: blk.45 drafts, or a drafter GGUF does.
  const bool use_mtp = use_drafter || options.speculative.backend ==
                                          ext::TextSpeculativeBackend::kMtp;
  load_options.load_mtp = use_mtp && !use_drafter;
  if (const auto* stream =
          ext::FindOption<bool>(options.provider_options, "--stream-experts")) {
    load_options.stream_experts = *stream;
  }
  // The store sizes its route buffers for the longest pass.
  load_options.max_batch_tokens =
      PrefillChunk(load_options.stream_experts, StreamedPass());
  load_options.dfly_path = dfly_path;
  load_options.dflash_path = dflash_path;
  if (const auto* bytes = ext::FindOption<std::int64_t>(
          options.provider_options, "--expert-cache-bytes")) {
    if (*bytes <= 0 || !load_options.stream_experts) {
      set_error(
          "--expert-cache-bytes takes a positive size with "
          "--stream-experts");
      return nullptr;
    }
    load_options.expert_cache_bytes = static_cast<std::uint64_t>(*bytes);
  }

  std::string load_error;
  Config config;
  if (!ReadConfig(*reader, &config, &load_error)) {
    set_error("Failed to load GLM-5.3 Flash: " + load_error);
    return nullptr;
  }
  std::uint32_t max_context = options.max_context;
  if (max_context == 0) {
    max_context =
        std::min<std::uint32_t>(config.context_length, kDefaultContext);
  }
  if (max_context < 2 || max_context > config.context_length) {
    set_error("GLM-5.3 Flash context out of range");
    return nullptr;
  }
  std::shared_ptr<vision::Encoder> encoder;
  try {
    encoder = vision::Encoder::Open(options.model_path,
                                    options.vision_model_path, config.d_model);
  } catch (const std::exception& e) {
    set_error(std::string("GLM-5.3 Flash runner init failed: ") + e.what());
    return nullptr;
  }
  // When streaming experts without an explicit --mmproj, load the 1.16 GiB
  // vision tower on demand for image prefill and unload it afterwards so the
  // expert cache keeps that memory during text generation.
  const bool vision_on_demand = encoder != nullptr &&
                                load_options.stream_experts &&
                                options.vision_model_path.empty();
  load_options.on_planned =
      [context = max_context,
       chunk = PrefillChunk(load_options.stream_experts, max_context), use_mtp,
       sessions = static_cast<std::uint32_t>(options.session_count),
       vision_bytes = encoder != nullptr && !vision_on_demand
                          ? gufo::hip::DeviceHeapBytes(encoder->WeightBytes())
                          : std::uint64_t{0}](const Model& planned,
                                              const LoadPlan& plan) {
        gufo::hip::LoadCount count;
        std::string error;
        if (!CountAdapterSlot(planned, context, chunk, use_mtp, count,
                              &error)) {
          server::Logger::Warn(
              "glm53",
              "memory need not announced: counting a slot failed: " + error);
          return;
        }
        ext::AnnounceNeed(
            Need({.weight_bytes = plan.weight_bytes,
                  .stage_bytes = plan.stage_bytes,
                  .vision_bytes = vision_bytes,
                  .scratch_bytes = count.buffers.bytes(),
                  .scratch_host_bytes = count.buffers.host_bytes(),
                  .session_bytes = count.state.bytes(),
                  .session_host_bytes = count.state.host_bytes(),
                  .sessions = sessions}));
      };
  std::unique_ptr<Model> loaded =
      Model::Load(options.model_path, &load_error, load_options);
  if (!loaded) {
    set_error("Failed to load GLM-5.3 Flash: " + load_error);
    return nullptr;
  }
  if (use_dfly) {
    // The drafter's block bounds the drafts per pass.
    const auto block = static_cast<std::int64_t>(loaded->dfly()->block_size);
    if (!drafts_set)
      mtp_drafts_opt = block - 1;
    mtp_drafts_opt = std::min<std::int64_t>(mtp_drafts_opt, block - 1);
  }
  if (use_dflash) {
    const auto block = static_cast<std::int64_t>(loaded->dflash()->block_size);
    if (!drafts_set)
      mtp_drafts_opt = block - 1;
    mtp_drafts_opt = std::min<std::int64_t>(mtp_drafts_opt, block - 1);
  }
  std::shared_ptr<Model> model(std::move(loaded));

  if (use_mtp && !use_drafter && !model->has_mtp()) {
    set_error(
        "GLM-5.3 Flash: --speculative mtp requested, but GGUF has no blk.45 "
        "MTP weights");
    return nullptr;
  }

  std::string model_fingerprint = options.disk_cache.model_artifact_fingerprint;
  try {
    if (!options.disk_cache.directory.empty() && model_fingerprint.empty()) {
      model_fingerprint = core::GgufIdentityHex(*reader);
    }
    const std::string name(
        reader->GetMetadataString("general.name").value_or("GLM 5.3 Flash"));
    if (encoder != nullptr && !vision_on_demand) {
      encoder->Upload();
      (void)encoder->identity();
    }
    const std::size_t ram_share =
        model->streams_experts()
            ? CheckpointBytes(model->config(), max_context, model->has_mtp())
            : 0;
    server::Logger::Info(
        "loader",
        "event=glm53_loaded resident_bytes=" +
            std::to_string(model->weight_bytes()) +
            " stream_experts=" + (model->streams_experts() ? "1" : "0") +
            " prompt_cache_share_bytes=" + std::to_string(ram_share) +
            " context=" + std::to_string(max_context) + " mtp=" +
            (use_mtp && !use_drafter ? "on" : "off") + " dfly2_bytes=" +
            std::to_string(use_dfly ? model->dfly()->bytes : 0) +
            " dflash2_bytes=" +
            std::to_string(use_dflash ? model->dflash()->bytes : 0) +
            " drafts=" + std::to_string(use_mtp ? mtp_drafts_opt : 0) +
            " vision_bytes=" +
            std::to_string(encoder != nullptr ? encoder->ResidentBytes() : 0));
    return std::make_shared<Glm53TextRunner>(
        std::move(model), name, max_context, std::move(model_fingerprint),
        options.session_count, use_mtp,
        static_cast<std::uint32_t>(mtp_drafts_opt), ram_share,
        std::move(encoder), vision_on_demand);
  } catch (const std::exception& e) {
    set_error(std::string("GLM-5.3 Flash runner init failed: ") + e.what());
    return nullptr;
  }
}

}  // namespace gufo::models::glm53
