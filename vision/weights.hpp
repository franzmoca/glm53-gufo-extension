#ifndef GUFO_MODELS_GLM53_VISION_WEIGHTS_HPP_
#define GUFO_MODELS_GLM53_VISION_WEIGHTS_HPP_

#include <array>
#include <cstdint>
#include <gufo/ext/gguf_reader.hpp>

namespace gufo::models::glm53::vision {

inline constexpr std::uint32_t kHidden = 1024;
inline constexpr std::uint32_t kHeads = 16;
inline constexpr std::uint32_t kHeadDim = 64;
inline constexpr std::uint32_t kFfn = 4096;
inline constexpr std::uint32_t kLayers = 24;
inline constexpr std::uint32_t kPatchSize = 14;
/// Patches per side of one output row (2 x 2).
inline constexpr std::uint32_t kMerge = 2;
inline constexpr std::uint32_t kSideMultiple = kPatchSize * kMerge;
/// The projector's SwiGLU width.
inline constexpr std::uint32_t kProjectorFfn = 10240;
inline constexpr float kEps = 1e-5F;
inline constexpr float kRopeTheta = 10000.0F;
/// Pixel values per patch, ordered channel, row, column.
inline constexpr std::uint32_t kPatchValues = 3 * kPatchSize * kPatchSize;

struct LayerTensors {
  const core::GgufTensorInfo* ln1{nullptr};  ///< pre-attention RMS weight
  const core::GgufTensorInfo* qkv{nullptr};  ///< [3072][1024], q | k | v
  const core::GgufTensorInfo* qkv_bias{nullptr};
  const core::GgufTensorInfo* q_norm{nullptr};  ///< per head, [64]
  const core::GgufTensorInfo* k_norm{nullptr};
  const core::GgufTensorInfo* out{nullptr};
  const core::GgufTensorInfo* out_bias{nullptr};
  const core::GgufTensorInfo* ln2{nullptr};  ///< pre-FFN RMS weight
  const core::GgufTensorInfo* gate{nullptr};
  const core::GgufTensorInfo* gate_bias{nullptr};
  const core::GgufTensorInfo* up{nullptr};
  const core::GgufTensorInfo* up_bias{nullptr};
  const core::GgufTensorInfo* down{nullptr};
  const core::GgufTensorInfo* down_bias{nullptr};
};

/// Validated view of GLM-5.3 Flash's `glm5v` BF16 sidecar. Matrices are BF16
/// [out][in]; norms, biases, the two patch embeddings ([1024][3][14][14]
/// each) and the patch merger ([4096][1024][2][2]) are F32.
struct Weights {
  std::uint32_t output_width{0};
  float swiglu_clamp{0};
  std::array<float, 3> mean{};
  std::array<float, 3> std{};
  std::uint64_t min_pixels{0};
  std::uint64_t max_pixels{0};
  const core::GgufTensorInfo* patch0{nullptr};
  const core::GgufTensorInfo* patch1{nullptr};
  const core::GgufTensorInfo* patch_bias{nullptr};
  std::array<LayerTensors, kLayers> layers{};
  const core::GgufTensorInfo* post_ln{nullptr};
  const core::GgufTensorInfo* merger{nullptr};
  const core::GgufTensorInfo* merger_bias{nullptr};
  const core::GgufTensorInfo* fc{nullptr};
  const core::GgufTensorInfo* post_norm{nullptr};  ///< LayerNorm weight
  const core::GgufTensorInfo* post_norm_bias{nullptr};
  const core::GgufTensorInfo* gate{nullptr};
  const core::GgufTensorInfo* up{nullptr};
  const core::GgufTensorInfo* down{nullptr};

  /// Throws std::invalid_argument when the sidecar is not a GLM-5.3 vision
  /// projector for a text model of `output_width`.
  [[nodiscard]] static Weights Resolve(const core::GgufReader& reader,
                                       std::uint32_t output_width);
};

}  // namespace gufo::models::glm53::vision

#endif  // GUFO_MODELS_GLM53_VISION_WEIGHTS_HPP_
