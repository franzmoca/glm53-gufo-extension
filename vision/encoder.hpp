#ifndef GUFO_MODELS_GLM53_VISION_ENCODER_HPP_
#define GUFO_MODELS_GLM53_VISION_ENCODER_HPP_

#include <cstdint>
#include <filesystem>
#include <functional>
#include <gufo/ext/image.hpp>
#include <memory>
#include <span>
#include <string>
#include <string_view>

#include "vision/preprocess.hpp"

namespace gufo::models::glm53::vision {

struct Weights;

/// GLM-5.3 Flash vision tower and projector on the GPU: binary16 GEMM
/// operands (the BF16 weights converted on upload), FP32 accumulation and
/// residual stream. tools/oracle/vision_ref.py is its float64 reference;
/// the observer receives the stage names llama.cpp's graph uses
/// (patch_bias, layer_out-<i>, vit_out, after_fc_proj, after_ffn_proj),
/// with patches in 2 x 2 merge-block order.
class Encoder {
public:
  /// Device rows [rows][width] of FP32 language-model input embeddings.
  class Embedding {
  public:
    ~Embedding();
    Embedding(const Embedding&) = delete;
    Embedding& operator=(const Embedding&) = delete;
    [[nodiscard]] const float* data() const noexcept { return data_; }
    [[nodiscard]] std::uint32_t rows() const noexcept { return rows_; }
    [[nodiscard]] std::uint32_t width() const noexcept { return width_; }

  private:
    friend class Encoder;
    Embedding() = default;
    float* data_{nullptr};
    std::uint32_t rows_{0};
    std::uint32_t width_{0};
  };

  using Observer =
      std::function<void(std::string_view stage, std::span<const float>)>;
  using CancellationCheck = std::function<bool()>;

  Encoder(const std::filesystem::path& path, std::uint32_t output_width);
  /// An explicit sidecar must exist. Otherwise `mmproj-BF16.gguf` beside the
  /// target (or one directory up) is used when present.
  [[nodiscard]] static std::shared_ptr<Encoder> Open(
      const std::filesystem::path& target, const std::filesystem::path& sidecar,
      std::uint32_t output_width);
  ~Encoder();
  Encoder(const Encoder&) = delete;
  Encoder& operator=(const Encoder&) = delete;

  [[nodiscard]] const Weights& weights() const noexcept;
  /// SHA-256 of the whole sidecar, computed once.
  [[nodiscard]] const std::string& identity() const;
  [[nodiscard]] std::size_t ResidentBytes() const noexcept;
  /// Device bytes needed when uploaded (weight slab plus GEMM workspace).
  [[nodiscard]] std::size_t WeightBytes() const noexcept;
  /// Upload the weights now instead of in the first Encode.
  void Upload();
  /// Release device weights and GEMM workspace while keeping tuned plans.
  void Unload();
  /// The layout of an image of this size under the sidecar's pixel budget.
  [[nodiscard]] Layout LayoutOf(std::uint32_t width,
                                std::uint32_t height) const;
  /// `canvas` is Canvas(image, LayoutOf(...)): sides multiples of 28. Calls
  /// are serialized by the owner.
  [[nodiscard]] std::shared_ptr<const Embedding> Encode(
      const core::Image& canvas, const Observer& observer = {},
      const CancellationCheck& is_cancelled = {});

private:
  struct Impl;
  std::unique_ptr<Impl> impl_;
};

}  // namespace gufo::models::glm53::vision

#endif  // GUFO_MODELS_GLM53_VISION_ENCODER_HPP_
