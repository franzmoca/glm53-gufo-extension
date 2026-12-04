#ifndef GUFO_MODELS_GLM53_VISION_PREPROCESS_HPP_
#define GUFO_MODELS_GLM53_VISION_PREPROCESS_HPP_

#include <cstdint>
#include <gufo/ext/image.hpp>

namespace gufo::models::glm53::vision {

/// The encoder's input for one image: the content resized to
/// `content_width` x `content_height` at the top left of a black canvas
/// whose sides are multiples of 28.
struct Layout {
  std::uint32_t canvas_width{0};
  std::uint32_t canvas_height{0};
  std::uint32_t content_width{0};
  std::uint32_t content_height{0};
  /// Language-model rows: one per 2 x 2 patches.
  [[nodiscard]] std::uint32_t rows() const noexcept;
  bool operator==(const Layout&) const = default;
};

/// llama.cpp's glm5v preprocessor: each side aligned up to 28; below
/// `min_pixels` the canvas scales up to the minimum, above `max_pixels` it
/// takes the largest content height whose aligned canvas fits. The content
/// is never enlarged unless the image is below the minimum.
[[nodiscard]] Layout LayoutFor(std::uint32_t width, std::uint32_t height,
                               std::uint64_t min_pixels,
                               std::uint64_t max_pixels);

/// Pillow's bicubic RGB8 resize (a = -0.5, separable, horizontal first, 22
/// fractional bits), as llama.cpp's RESIZE_ALGO_BICUBIC.
[[nodiscard]] core::Image ResizeBicubic(const core::Image& image,
                                        std::uint32_t width,
                                        std::uint32_t height);

/// The black canvas of `layout` with the resized image at its top left.
[[nodiscard]] core::Image Canvas(const core::Image& image,
                                 const Layout& layout);

}  // namespace gufo::models::glm53::vision

#endif  // GUFO_MODELS_GLM53_VISION_PREPROCESS_HPP_
