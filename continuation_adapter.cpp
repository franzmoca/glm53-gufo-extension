#include "continuation_adapter.hpp"

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstring>
#include <gufo/ext/snapshot_copy.hpp>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>

namespace gufo::models::glm53 {
namespace {

using cache::Rows;
using cache::TransferResult;

void Check(hipError_t result) {
  if (result != hipSuccess)
    throw std::runtime_error(hipGetErrorString(result));
}

constexpr Rows kTokenChunkRows = 2048;
constexpr Rows kMlaChunkRows = 256;

struct Metadata {
  std::uint32_t version{1};
  std::uint32_t position{0};
};
static_assert(std::is_trivially_copyable_v<Metadata>);

using Coverage = std::vector<std::pair<std::size_t, std::size_t>>;

bool Covered(Coverage ranges, std::size_t end) {
  std::ranges::sort(ranges);
  std::size_t frontier = 0;
  for (const auto& [first, last] : ranges) {
    if (first > frontier)
      return false;
    frontier = std::max(frontier, last);
  }
  return frontier == end;
}

bool SpecEnabled(const Model& model, bool enable_mtp) {
  return enable_mtp && (model.has_mtp() || model.dfly() != nullptr ||
                        model.dflash() != nullptr);
}

}  // namespace

class ContinuationAdapter::State final : public cache::Slot {
public:
  State(ContinuationAdapter& adapter, cache::MutationGuard& guard,
        std::unique_ptr<Decoder> session)
      : adapter(adapter), guard(guard), session(std::move(session)) {
    this->session->SetWriteHook(&State::OnWrite, this);
  }

  ~State() override {
    for (const auto& job : jobs)
      (void)job->Wait();
    BeforeRelease();
    session->SetWriteHook(nullptr, nullptr);
  }

  [[nodiscard]] Rows Tokens() const { return session->position(); }
  [[nodiscard]] bool IsValid() const noexcept override {
    return !restoring && !failed;
  }

  void RequireIdle() const {
    if (!IsValid() || pending) {
      throw std::logic_error("GLM-5.3 Flash slot is not ready for execution");
    }
  }

  static void OnWrite(void* data, std::uint32_t first, std::uint32_t end) {
    static_cast<State*>(data)->BeforeWrite(first, end);
  }

  void BeforeWrite(Rows first, Rows end) {
    if (restoring || failed || pending) {
      throw std::logic_error("GLM-5.3 Flash slot is not ready for mutation");
    }
    if (first >= end)
      return;
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, first, end);
      }
    }
  }

  void GuardAll() {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeOverwrite(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  void BeforeRelease() noexcept {
    for (const auto& c : adapter.components_) {
      if (cache::HasRows(c.descriptor.kind)) {
        guard.BeforeRelease(c.descriptor.id, 0, adapter.context_ + 1);
      }
    }
  }

  struct Job {
    State* owner;
    bool load;
    std::optional<cache::Completion> completion;
    std::optional<TransferResult> result;
    mutable std::mutex mutex;

    bool Settled() const noexcept {
      const std::lock_guard lock(mutex);
      return result.has_value();
    }
    bool Ready() const noexcept {
      const std::lock_guard lock(mutex);
      return result || completion->Ready();
    }
    TransferResult Wait() noexcept {
      const std::lock_guard lock(mutex);
      if (!result) {
        result = completion->Wait();
        completion.reset();
        if (load && *result == TransferResult::kFailed)
          owner->failed = true;
        --owner->pending;
      }
      return *result;
    }
  };

  class Signal final : public cache::CompletionSignal {
  public:
    explicit Signal(std::shared_ptr<Job> job) : job_(std::move(job)) {}
    bool Ready() const noexcept override { return job_->Ready(); }
    TransferResult Wait() noexcept override { return job_->Wait(); }

  private:
    std::shared_ptr<Job> job_;
  };

  ContinuationAdapter& adapter;
  cache::MutationGuard& guard;
  std::unique_ptr<Decoder> session;
  bool restoring{false};
  std::atomic<bool> failed{false};
  std::atomic<std::size_t> pending{0};
  std::mutex jobs_mutex;
  std::vector<std::shared_ptr<Job>> jobs;

  std::int32_t* restore_tokens{nullptr};
  std::vector<cache::ComponentPosition> expected;
  std::vector<Coverage> coverage;
  Metadata metadata{};
};

ContinuationAdapter::ContinuationAdapter(std::shared_ptr<Model> model,
                                         std::uint32_t context,
                                         cache::Identity identity,
                                         std::uint32_t max_chunk,
                                         bool enable_mtp, std::uint32_t slice)
    : model_(std::move(model)),
      context_(context),
      max_chunk_(max_chunk),
      slice_(slice),
      enable_mtp_(enable_mtp && model_ && model_->has_mtp()),
      enable_spec_(model_ && SpecEnabled(*model_, enable_mtp)),
      identity_(std::move(identity)) {
  if (!model_ || identity_.empty() || context < 2) {
    throw std::invalid_argument("invalid GLM-5.3 Flash adapter configuration");
  }

  const Config& cfg = model_->config();
  for (std::uint32_t il = 0; il < cfg.n_layer; ++il) {
    if (cfg.is_mla[il])
      ++n_mla_;
    else
      ++n_kda_;
  }

  const auto add = [&](ContinuationPart part, std::uint32_t mla_idx,
                       cache::ComponentDescriptor d) {
    d.id = {static_cast<std::uint32_t>(components_.size() + 1)};
    d.layout_version = 1;
    components_.push_back({d, part, mla_idx});
  };

  add(ContinuationPart::kTokens, 0,
      {.id = {},
       .kind = cache::ComponentKind::kAppendRows,
       .row_bytes = sizeof(std::int32_t),
       .rows_per_chunk = kTokenChunkRows});

  const std::size_t mla_row_bytes =
      static_cast<std::size_t>(cfg.kv_lora_rank) *
      (cfg.n_head == 64 ? sizeof(std::uint16_t) : sizeof(float));
  const std::size_t idx_row_bytes =
      static_cast<std::size_t>(cfg.indexer_head_dim) * sizeof(std::uint16_t);
  for (std::uint32_t m = 0; m < n_mla_; ++m) {
    add(ContinuationPart::kMlaRows, m,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = mla_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    if (cfg.n_head == 64)
      components_.back().descriptor.layout_version = 2;
    add(ContinuationPart::kIdxKeys, m,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = idx_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    components_.back().descriptor.layout_version = 2;
    add(ContinuationPart::kIdxGates, m,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = idx_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    components_.back().descriptor.layout_version = 2;
  }
  if (enable_mtp_) {
    add(ContinuationPart::kMtpMlaRows, 0,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = mla_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    if (cfg.n_head == 64)
      components_.back().descriptor.layout_version = 2;
    add(ContinuationPart::kMtpIdxKeys, 0,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = idx_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    components_.back().descriptor.layout_version = 2;
    add(ContinuationPart::kMtpIdxGates, 0,
        {.id = {},
         .kind = cache::ComponentKind::kAppendRows,
         .row_bytes = idx_row_bytes,
         .rows_per_chunk = kMlaChunkRows});
    components_.back().descriptor.layout_version = 2;
  }

  const std::size_t kda_rec_bytes = static_cast<std::size_t>(cfg.n_head) *
                                    cfg.kda_head_dim * cfg.kda_head_dim *
                                    sizeof(float);
  const std::size_t kda_conv_bytes =
      static_cast<std::size_t>(3) * 3 * cfg.kda_d_inner() * sizeof(float);
  const std::size_t pending_h_bytes =
      enable_spec_ ? static_cast<std::size_t>(cfg.d_model) * sizeof(float) : 0;
  const std::size_t total_kda_bytes =
      static_cast<std::size_t>(n_kda_) * (kda_rec_bytes + kda_conv_bytes) +
      pending_h_bytes;

  add(ContinuationPart::kKdaState, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = total_kda_bytes});
  add(ContinuationPart::kLogits, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = static_cast<std::size_t>(cfg.n_vocab) * sizeof(float)});
  add(ContinuationPart::kMetadata, 0,
      {.id = {},
       .kind = cache::ComponentKind::kPrivateState,
       .state_bytes = sizeof(Metadata)});

  for (const auto& c : components_)
    descriptors_.push_back(c.descriptor);

  const auto put = [&](std::uint32_t value) {
    for (unsigned i = 0; i < 4; ++i) {
      identity_.push_back(static_cast<std::uint8_t>(value >> (8 * i)));
    }
  };
  put(2);  // Component layout version 2 (with optional MTP)
  // 1: MTP rows and the frontier hidden; 2: the frontier hidden (DFly2).
  put(enable_mtp_ ? 1U : (enable_spec_ ? 2U : 0U));
  put(context);
}

ContinuationAdapter::~ContinuationAdapter() = default;

ContinuationAdapter::State& ContinuationAdapter::As(cache::Slot& slot) const {
  auto& state = dynamic_cast<State&>(slot);
  if (&state.adapter != this) {
    throw std::invalid_argument(
        "slot belongs to another GLM-5.3 Flash adapter");
  }
  return state;
}

const ContinuationAdapter::State& ContinuationAdapter::As(
    const cache::Slot& slot) const {
  return As(const_cast<cache::Slot&>(slot));
}

const ContinuationComponent& ContinuationAdapter::Component(
    cache::ComponentId id) const {
  if (!id.value || id.value > components_.size()) {
    throw std::invalid_argument("invalid GLM-5.3 Flash component ID");
  }
  return components_[id.value - 1];
}

Decoder& ContinuationAdapter::GetSession(cache::Slot& slot) {
  auto& state = As(slot);
  state.RequireIdle();
  return *state.session;
}

std::vector<cache::ComponentPosition> ContinuationAdapter::PositionsAt(
    Rows tokens) const {
  std::vector<cache::ComponentPosition> positions;
  positions.reserve(components_.size());
  for (const auto& c : components_) {
    positions.push_back({c.descriptor.id, tokens});
  }
  return positions;
}

std::vector<cache::BackingClass> ContinuationAdapter::BackingPlan(
    std::size_t ram) const {
  constexpr std::size_t page = 65536, per_block = 1024, header = 4096;
  const auto budget = ram > (4ULL << 20) ? (ram - (4ULL << 20)) / 10 * 9 : 0;
  if (budget <= header)
    return {};
  const auto blocks = (budget - header) / (page + per_block);
  if (!blocks)
    return {};
  return {{page, blocks, header + blocks * per_block}};
}

cache::Capabilities ContinuationAdapter::GetCapabilities() const {
  return {.continuation = true, .persistent_encoding = true};
}

std::span<const cache::ComponentDescriptor> ContinuationAdapter::Components()
    const {
  return descriptors_;
}

cache::Identity ContinuationAdapter::CompatibilityIdentity() const {
  return identity_;
}

std::unique_ptr<Decoder> ContinuationAdapter::MakeSession(
    const Model& model, std::uint32_t context, std::uint32_t max_chunk,
    bool enable_spec, std::uint32_t slice,
    std::shared_ptr<DecoderScratch>* scratch, std::string* error,
    gufo::hip::LoadCount* count) {
  if (!*scratch) {
    *scratch = DecoderScratch::Create(
        model, context, max_chunk, error, enable_spec, slice,
        count != nullptr ? &count->buffers : nullptr);
    if (!*scratch)
      return nullptr;
  }
  return Decoder::Create(model, context, error, max_chunk, *scratch,
                         enable_spec, 0,
                         count != nullptr ? &count->state : nullptr);
}

bool ContinuationAdapter::CountSlot(const Model& model, std::uint32_t context,
                                    std::uint32_t max_chunk, bool enable_mtp,
                                    std::uint32_t slice,
                                    gufo::hip::LoadCount& count,
                                    std::string* error) {
  std::shared_ptr<DecoderScratch> scratch;
  return MakeSession(model, context, max_chunk, SpecEnabled(model, enable_mtp),
                     slice, &scratch, error, &count) != nullptr;
}

std::unique_ptr<cache::Slot> ContinuationAdapter::CreateSlot(
    cache::MutationGuard& guard) {
  std::string error;
  auto session = MakeSession(*model_, context_, max_chunk_, enable_spec_,
                             slice_, &shared_scratch_, &error);
  if (!session)
    throw std::runtime_error(error);
  return std::make_unique<State>(*this, guard, std::move(session));
}

std::vector<cache::ComponentPosition> ContinuationAdapter::Positions(
    const cache::Slot& slot) const {
  const auto& state = As(slot);
  if (!state.IsValid()) {
    throw std::logic_error("cannot query an invalid GLM-5.3 Flash slot");
  }
  return PositionsAt(state.Tokens());
}

std::vector<Rows> ContinuationAdapter::PlanPrefill(const cache::Slot& slot,
                                                   Rows first, Rows end) const {
  const auto& state = As(slot);
  if (!state.IsValid() || first > end || end > context_) {
    throw std::invalid_argument("invalid GLM-5.3 Flash prefill plan");
  }
  const Rows pass = max_chunk_;
  std::vector<Rows> result;
  while (first < end) {
    first += std::min<Rows>(end - first, pass);
    result.push_back(first);
  }
  return result;
}

void* ContinuationAdapter::RowBuffer(const State& state,
                                     const ContinuationComponent& c) const {
  switch (c.part) {
    case ContinuationPart::kMlaRows:
      return state.session->MlaKvRows(c.mla_index);
    case ContinuationPart::kIdxKeys:
      return state.session->IdxKeyRows(c.mla_index);
    case ContinuationPart::kIdxGates:
      return state.session->IdxGateRows(c.mla_index);
    case ContinuationPart::kMtpMlaRows:
      return state.session->MtpKvRows();
    case ContinuationPart::kMtpIdxKeys:
      return state.session->MtpIdxKeyRows();
    case ContinuationPart::kMtpIdxGates:
      return state.session->MtpIdxGateRows();
    default:
      return nullptr;
  }
}

std::vector<ContinuationAdapter::Piece> ContinuationAdapter::PrivateRegion(
    State& state, const ContinuationComponent& c) const {
  const Config& cfg = model_->config();
  const auto total = c.descriptor.state_bytes;
  std::vector<Piece> pieces;
  std::size_t offset = 0;
  const auto add = [&](void* pointer, std::size_t bytes, bool host = false) {
    pieces.push_back({pointer, offset, bytes, host});
    offset += bytes;
  };

  switch (c.part) {
    case ContinuationPart::kKdaState: {
      const std::size_t rec_bytes = static_cast<std::size_t>(cfg.n_head) *
                                    cfg.kda_head_dim * cfg.kda_head_dim *
                                    sizeof(float);
      const std::size_t conv_bytes =
          static_cast<std::size_t>(3) * 3 * cfg.kda_d_inner() * sizeof(float);
      for (std::uint32_t k = 0; k < n_kda_; ++k) {
        add(state.session->KdaState(k), rec_bytes, false);
        add(state.session->KdaConv(k), conv_bytes, false);
      }
      if (enable_spec_) {
        add(state.session->PendingH(),
            static_cast<std::size_t>(cfg.d_model) * sizeof(float), false);
      }
      break;
    }
    case ContinuationPart::kLogits: {
      auto& logits = state.session->LastLogits();
      if (logits.size() != cfg.n_vocab)
        logits.assign(cfg.n_vocab, 0.0F);
      add(logits.data(), total, true);
      break;
    }
    case ContinuationPart::kMetadata:
      add(&state.metadata, total, true);
      break;
    default:
      throw std::invalid_argument("component is not private state");
  }
  if (offset != total) {
    throw std::logic_error("GLM-5.3 Flash private state differs from layout");
  }
  return pieces;
}

cache::Completion ContinuationAdapter::Transfer(
    State& state, bool load, cache::Stream& stream,
    const std::function<void(gufo::hip::TransferStream&)>& submit) {
  auto& hip_stream = dynamic_cast<gufo::hip::TransferStream&>(stream);
  if (!load)
    Check(hipStreamSynchronize(state.session->stream()));
  auto job = std::make_shared<State::Job>();
  job->owner = &state;
  job->load = load;
  auto signal = std::make_unique<State::Signal>(job);
  {
    const std::lock_guard lock(state.jobs_mutex);
    std::erase_if(state.jobs,
                  [](const auto& previous) { return previous->Settled(); });
    state.jobs.push_back(job);
  }
  ++state.pending;
  try {
    submit(hip_stream);
    job->completion.emplace(hip_stream.Complete());
  } catch (...) {
    (void)hip_stream.Synchronize();
    job->result = TransferResult::kFailed;
    --state.pending;
    if (load)
      state.failed = true;
    throw;
  }
  return cache::Completion(std::move(signal));
}

void ContinuationAdapter::BeginRestore(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (state.restoring || state.failed || state.pending) {
    throw std::logic_error(
        "reset failed restores and settle transfers before BeginRestore");
  }
  if (positions.size() != descriptors_.size()) {
    throw std::invalid_argument("incomplete GLM-5.3 Flash restore positions");
  }
  std::vector<cache::ComponentPosition> ordered;
  ordered.reserve(descriptors_.size());
  for (const auto& d : descriptors_) {
    if (std::ranges::count(positions, d.id, &cache::ComponentPosition::id) !=
        1) {
      throw std::invalid_argument(
          "missing or duplicate GLM-5.3 Flash frontier");
    }
    ordered.push_back(
        *std::ranges::find(positions, d.id, &cache::ComponentPosition::id));
  }
  const auto n = ordered.front().valid_rows;
  if (!n || n >= context_ || ordered != PositionsAt(n)) {
    throw std::invalid_argument(
        "inconsistent GLM-5.3 Flash component frontiers");
  }
  Check(hipStreamSynchronize(state.session->stream()));
  state.GuardAll();
  state.restore_tokens =
      state.session->BeginRestore(static_cast<std::uint32_t>(n));
  state.expected = std::move(ordered);
  state.coverage.assign(descriptors_.size(), {});
  state.metadata = {};
  state.restoring = true;
}

cache::Completion ContinuationAdapter::CopyRowsOut(const cache::Slot& slot,
                                                   cache::ComponentId id,
                                                   Rows first, Rows end,
                                                   std::span<std::byte> bytes,
                                                   cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  const auto& c = Component(id);
  if (!state.IsValid()) {
    throw std::logic_error("cannot read an invalid GLM-5.3 Flash slot");
  }
  const auto row = c.descriptor.row_bytes;
  if (!cache::HasRows(c.descriptor.kind) || first > end ||
      end > state.Tokens() || bytes.size() != (end - first) * row) {
    throw std::invalid_argument("invalid GLM-5.3 Flash row capture");
  }
  const std::byte* source = nullptr;
  if (!bytes.empty()) {
    source = c.part == ContinuationPart::kTokens
                 ? reinterpret_cast<const std::byte*>(
                       state.session->History().data())
                 : static_cast<const std::byte*>(RowBuffer(state, c));
    source += first * row;
  }
  return Transfer(
      state, false, stream, [&](gufo::hip::TransferStream& transfer) {
        if (bytes.empty())
          return;
        if (c.part == ContinuationPart::kTokens) {
          std::memcpy(bytes.data(), source, bytes.size());
        } else {
          Check(hip::CopySnapshotToHost(bytes.data(), source, bytes.size(),
                                        transfer.Native()));
        }
      });
}

std::span<const std::byte> ContinuationAdapter::BorrowRowsView(
    const cache::Slot& slot, cache::ComponentId id, Rows first,
    Rows end) const {
  const auto& state = As(slot);
  const auto& c = Component(id);
  if (c.part == ContinuationPart::kTokens ||
      !cache::HasRows(c.descriptor.kind)) {
    return {};
  }
  if (!state.IsValid() || first >= end || end > state.Tokens()) {
    throw std::invalid_argument("invalid GLM-5.3 Flash borrowed range");
  }
  const auto row = c.descriptor.row_bytes;
  const void* base = RowBuffer(state, c);
  return {static_cast<const std::byte*>(base) + first * row,
          (end - first) * row};
}

cache::Completion ContinuationAdapter::CopyRowsIn(
    cache::Slot& slot, cache::ComponentId id, Rows first, Rows end,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("GLM-5.3 Flash load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto row = c.descriptor.row_bytes;
    if (!cache::HasRows(c.descriptor.kind) || first > end ||
        end > state.expected[id.value - 1].valid_rows ||
        bytes.size() != (end - first) * row) {
      throw std::invalid_argument("invalid GLM-5.3 Flash row restore");
    }
    std::byte* destination = nullptr;
    if (!bytes.empty()) {
      destination = (c.part == ContinuationPart::kTokens
                         ? reinterpret_cast<std::byte*>(state.restore_tokens)
                         : static_cast<std::byte*>(RowBuffer(state, c))) +
                    first * row;
    }
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(first * row, end * row);
    }
    return Transfer(
        state, true, stream, [&](gufo::hip::TransferStream& transfer) {
          if (bytes.empty())
            return;
          if (c.part == ContinuationPart::kTokens) {
            std::memcpy(destination, bytes.data(), bytes.size());
          } else {
            Check(hip::CopySnapshotToDevice(destination, bytes.data(),
                                            bytes.size(), transfer.Native()));
          }
        });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

cache::Completion ContinuationAdapter::CapturePrivate(
    const cache::Slot& slot, cache::ComponentId id, std::span<std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    throw std::invalid_argument("incorrect GLM-5.3 Flash private buffer size");
  }
  return CapturePrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::CapturePrivatePiece(
    const cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<std::byte> bytes, cache::Stream& stream) {
  auto& state = As(const_cast<cache::Slot&>(slot));
  if (!state.IsValid() || state.Tokens() == 0) {
    throw std::logic_error(
        "cannot capture an empty or invalid GLM-5.3 Flash slot");
  }
  const auto& c = Component(id);
  const auto total = c.descriptor.state_bytes;
  if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
      offset > total || bytes.size() > total - offset) {
    throw std::invalid_argument("invalid GLM-5.3 Flash private piece");
  }
  Metadata metadata{.position = static_cast<std::uint32_t>(state.Tokens())};
  auto pieces = PrivateRegion(state, c);
  if (c.part == ContinuationPart::kMetadata) {
    pieces = {{&metadata, 0, total, true}};
  }
  return Transfer(
      state, false, stream, [&](gufo::hip::TransferStream& transfer) {
        for (const auto& piece : pieces) {
          const auto first = std::max(offset, piece.offset);
          const auto end =
              std::min(offset + bytes.size(), piece.offset + piece.bytes);
          if (first >= end)
            continue;
          const auto* source = static_cast<const std::byte*>(piece.pointer) +
                               first - piece.offset;
          auto* destination = bytes.data() + first - offset;
          if (piece.host) {
            std::memcpy(destination, source, end - first);
          } else {
            Check(hip::CopySnapshotToHost(destination, source, end - first,
                                          transfer.Native()));
          }
        }
      });
}

cache::Completion ContinuationAdapter::LoadPrivate(
    cache::Slot& slot, cache::ComponentId id, std::span<const std::byte> bytes,
    cache::Stream& stream) {
  if (bytes.size() != Component(id).descriptor.state_bytes) {
    As(slot).failed = true;
    throw std::invalid_argument("incorrect GLM-5.3 Flash private buffer size");
  }
  return LoadPrivatePiece(slot, id, 0, bytes, stream);
}

cache::Completion ContinuationAdapter::LoadPrivatePiece(
    cache::Slot& slot, cache::ComponentId id, std::size_t offset,
    std::span<const std::byte> bytes, cache::Stream& stream) {
  auto& state = As(slot);
  if (!state.restoring || state.failed) {
    throw std::logic_error("GLM-5.3 Flash load requires an unfailed restore");
  }
  try {
    const auto& c = Component(id);
    const auto total = c.descriptor.state_bytes;
    if (c.descriptor.kind != cache::ComponentKind::kPrivateState ||
        offset > total || bytes.size() > total - offset) {
      throw std::invalid_argument("invalid GLM-5.3 Flash private piece");
    }
    const auto pieces = PrivateRegion(state, c);
    {
      const std::lock_guard lock(state.jobs_mutex);
      state.coverage[id.value - 1].emplace_back(offset, offset + bytes.size());
    }
    return Transfer(
        state, true, stream, [&](gufo::hip::TransferStream& transfer) {
          for (const auto& piece : pieces) {
            const auto first = std::max(offset, piece.offset);
            const auto end =
                std::min(offset + bytes.size(), piece.offset + piece.bytes);
            if (first >= end)
              continue;
            auto* destination =
                static_cast<std::byte*>(piece.pointer) + first - piece.offset;
            const auto* source = bytes.data() + first - offset;
            if (piece.host) {
              std::memcpy(destination, source, end - first);
            } else {
              Check(hip::CopySnapshotToDevice(destination, source, end - first,
                                              transfer.Native()));
            }
          }
        });
  } catch (...) {
    state.failed = true;
    throw;
  }
}

bool ContinuationAdapter::Validate(
    cache::Slot& slot, std::span<const cache::ComponentPosition> positions) {
  auto& state = As(slot);
  if (!state.restoring) {
    throw std::logic_error(
        "GLM-5.3 Flash validation requires an active restore");
  }
  const auto refuse = [&] {
    state.failed = true;
    return false;
  };
  if (state.failed || state.pending ||
      positions.size() != state.expected.size()) {
    return refuse();
  }
  for (std::size_t i = 0; i < state.expected.size(); ++i) {
    const auto& exp = state.expected[i];
    if (std::ranges::count(positions, exp) != 1)
      return refuse();
    const auto& d = descriptors_[i];
    const auto total =
        d.row_bytes ? exp.valid_rows * d.row_bytes : d.state_bytes;
    if (!Covered(state.coverage[i], total))
      return refuse();
  }
  const auto n = state.expected.front().valid_rows;
  if (state.metadata.version != Metadata{}.version ||
      state.metadata.position != n) {
    return refuse();
  }
  std::string err;
  if (!state.session->FinishRestore(&err)) {
    return refuse();
  }
  state.restoring = false;
  state.coverage.clear();
  state.expected.clear();
  return true;
}

bool ContinuationAdapter::Invalidate(cache::Slot& slot) noexcept {
  State* resetting = nullptr;
  try {
    auto& state = As(slot);
    if (state.pending)
      return false;
    resetting = &state;
    state.BeforeRelease();
    std::string err;
    if (!state.session->Reset(&err)) {
      state.failed = true;
      return false;
    }
    state.failed = false;
    state.restoring = false;
    state.restore_tokens = nullptr;
    state.expected.clear();
    state.coverage.clear();
    state.guard.AfterReset();
    return true;
  } catch (...) {
    if (resetting)
      resetting->failed = true;
    return false;
  }
}

}  // namespace gufo::models::glm53
