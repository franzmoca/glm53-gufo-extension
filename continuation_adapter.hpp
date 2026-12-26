#ifndef GLM53FLASH_CONTINUATION_ADAPTER_HPP_
#define GLM53FLASH_CONTINUATION_ADAPTER_HPP_

#include <cstddef>
#include <cstdint>
#include <functional>
#include <gufo/ext/adapter.hpp>
#include <gufo/ext/experimental/buffer_sink.hpp>
#include <gufo/ext/transfer_pool.hpp>
#include <memory>
#include <span>
#include <vector>

#include "runtime/glm53_decode.hpp"
#include "runtime/glm53_model.hpp"

namespace gufo::models::glm53 {

enum class ContinuationPart : std::uint8_t {
  kTokens,
  kMlaRows,      // One MLA layer's FP32 latent KV rows
  kIdxKeys,      // One MLA layer's FP32 indexer key rows
  kIdxGates,     // One MLA layer's FP32 indexer gate rows
  kMtpMlaRows,   // Optional MTP (blk.45) FP32 latent KV rows
  kMtpIdxKeys,   // Optional MTP (blk.45) FP32 indexer key rows
  kMtpIdxGates,  // Optional MTP (blk.45) FP32 indexer gate rows
  kKdaState,     // All 34 KDA layers' recurrent + conv states (+ pending_h)
  kLogits,
  kMetadata,
};

struct ContinuationComponent {
  cache::ComponentDescriptor descriptor;
  ContinuationPart part;
  std::uint32_t mla_index{0};
};

// Serves GLM-5.3 Flash Decoder sessions to Gufo's component cache.
// Tokens and the 11 MLA layers' latent + indexer rows are append-row
// components; the 34 KDA recurrent/conv states, frontier logits and metadata
// are private state components. Derived caches (FP16 MLA shadow and pooled
// indexer keys) are rebuilt on restore.
class ContinuationAdapter final : public cache::Adapter {
public:
  ContinuationAdapter(std::shared_ptr<Model> model, std::uint32_t context,
                      cache::Identity identity, std::uint32_t max_chunk = 2048,
                      bool enable_mtp = false, std::uint32_t slice = 0);
  ~ContinuationAdapter() override;

  static bool CountSlot(const Model& model, std::uint32_t context,
                        std::uint32_t max_chunk, bool enable_mtp,
                        std::uint32_t slice, gufo::hip::LoadCount& count,
                        std::string* error);

  [[nodiscard]] Decoder& GetSession(cache::Slot& slot);

  [[nodiscard]] std::vector<cache::BackingClass> BackingPlan(
      std::size_t ram_bytes) const override;
  [[nodiscard]] cache::Capabilities GetCapabilities() const override;
  [[nodiscard]] std::span<const cache::ComponentDescriptor> Components()
      const override;
  [[nodiscard]] cache::Identity CompatibilityIdentity() const override;
  [[nodiscard]] std::unique_ptr<cache::Slot> CreateSlot(
      cache::MutationGuard& guard) override;
  [[nodiscard]] std::vector<cache::ComponentPosition> Positions(
      const cache::Slot& slot) const override;
  [[nodiscard]] std::vector<cache::Rows> PlanPrefill(
      const cache::Slot& slot, cache::Rows first,
      cache::Rows end) const override;
  void BeginRestore(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] cache::Completion CapturePrivate(
      cache::Slot const& slot, cache::ComponentId id,
      std::span<std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CapturePrivatePiece(
      cache::Slot const& slot, cache::ComponentId id, std::size_t offset,
      std::span<std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivate(cache::Slot& slot,
                                              cache::ComponentId id,
                                              std::span<const std::byte> bytes,
                                              cache::Stream& stream) override;
  [[nodiscard]] cache::Completion LoadPrivatePiece(
      cache::Slot& slot, cache::ComponentId id, std::size_t offset,
      std::span<const std::byte> bytes, cache::Stream& stream) override;
  [[nodiscard]] cache::Completion CopyRowsOut(const cache::Slot& slot,
                                              cache::ComponentId id,
                                              cache::Rows first,
                                              cache::Rows end,
                                              std::span<std::byte> bytes,
                                              cache::Stream& stream) override;
  [[nodiscard]] std::span<const std::byte> BorrowRowsView(
      const cache::Slot& slot, cache::ComponentId id, cache::Rows first,
      cache::Rows end) const override;
  [[nodiscard]] cache::Completion CopyRowsIn(cache::Slot& slot,
                                             cache::ComponentId id,
                                             cache::Rows first, cache::Rows end,
                                             std::span<const std::byte> bytes,
                                             cache::Stream& stream) override;
  [[nodiscard]] bool Validate(
      cache::Slot& slot,
      std::span<const cache::ComponentPosition> positions) override;
  [[nodiscard]] bool Invalidate(cache::Slot& slot) noexcept override;

private:
  class State;
  struct Piece {
    void* pointer;
    std::size_t offset;
    std::size_t bytes;
    bool host{false};
  };

  static std::unique_ptr<Decoder> MakeSession(
      const Model& model, std::uint32_t context, std::uint32_t max_chunk,
      bool enable_spec, std::uint32_t slice,
      std::shared_ptr<DecoderScratch>* scratch, std::string* error,
      gufo::hip::LoadCount* count = nullptr);

  [[nodiscard]] State& As(cache::Slot& slot) const;
  [[nodiscard]] const State& As(const cache::Slot& slot) const;
  [[nodiscard]] const ContinuationComponent& Component(
      cache::ComponentId id) const;
  [[nodiscard]] std::vector<cache::ComponentPosition> PositionsAt(
      cache::Rows tokens) const;
  [[nodiscard]] std::vector<Piece> PrivateRegion(
      State& state, const ContinuationComponent& c) const;
  [[nodiscard]] void* RowBuffer(const State& state,
                                const ContinuationComponent& c) const;
  [[nodiscard]] cache::Completion Transfer(
      State& state, bool load, cache::Stream& stream,
      const std::function<void(gufo::hip::TransferStream&)>& submit);

  std::shared_ptr<Model> model_;
  std::shared_ptr<DecoderScratch> shared_scratch_;
  std::uint32_t context_;
  std::uint32_t max_chunk_;
  std::uint32_t slice_;  // decoder workspace rows (0: max_chunk_)
  bool enable_mtp_{false};
  bool enable_spec_{false};  // verify passes (MTP or DFly2)
  std::uint32_t n_mla_{0};
  std::uint32_t n_kda_{0};
  std::vector<ContinuationComponent> components_;
  std::vector<cache::ComponentDescriptor> descriptors_;
  cache::Identity identity_;
};

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_CONTINUATION_ADAPTER_HPP_
