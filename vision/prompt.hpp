#ifndef GUFO_MODELS_GLM53_VISION_PROMPT_HPP_
#define GUFO_MODELS_GLM53_VISION_PROMPT_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/continuation.hpp>
#include <gufo/ext/image.hpp>
#include <gufo/ext/text.hpp>
#include <memory>
#include <span>
#include <string_view>
#include <vector>

#include "vision/preprocess.hpp"

namespace gufo::models::glm53 {
class Tokenizer;
}

namespace gufo::models::glm53::vision {

/// One image of a prompt: `rows` `<|image|>` tokens from `position`, between
/// `<|begin_of_image|>` and `<|end_of_image|>`, whose input embeddings are
/// the encoder's rows for Canvas(*image, layout).
struct PromptImage {
  std::size_t position{0};
  Layout layout;
  std::shared_ptr<const core::Image> image;
};

/// A rendered chat with its images expanded to their rows. Without images
/// the tokens equal the text-only rendering's and the identity is empty.
struct Prompt {
  std::vector<std::int32_t> tokens;
  std::size_t stable_prefix_tokens{0};
  std::vector<PromptImage> images;
  /// SHA-256 over the encoder identity and every image's position, layout
  /// and pixels.
  std::vector<std::uint8_t> cache_identity;
  /// For each image, the identity of the images before it, valid for
  /// prompts of up to its first row.
  std::vector<ext::ContinuationInputPrefix> cache_prefixes;

  /// The first image whose rows end after `position`, or images.size().
  [[nodiscard]] std::size_t ImageAfter(std::size_t position) const;
};

struct PromptOptions {
  /// The encoder's identity, part of the cache identity.
  std::string_view encoder_identity;
  std::uint64_t min_pixels{0};
  std::uint64_t max_pixels{0};
};

/// Renders `request`, decodes its images and lays each out under the pixel
/// budget. Throws std::invalid_argument for an undecodable image.
[[nodiscard]] Prompt Prepare(const ext::ChatRequest& request,
                             const Tokenizer& tokenizer,
                             const PromptOptions& options);

}  // namespace gufo::models::glm53::vision

#endif  // GUFO_MODELS_GLM53_VISION_PROMPT_HPP_
