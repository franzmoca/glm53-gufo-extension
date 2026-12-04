#include "vision/prompt.hpp"

#include <array>
#include <cstring>
#include <gufo/ext/sha256.hpp>
#include <stdexcept>
#include <string>
#include <utility>

#include "chat_template.hpp"
#include "runtime/tokenizer.hpp"

namespace gufo::models::glm53::vision {
namespace {

constexpr std::string_view kIdentityScheme = "glm53-vision-prompt-v1";

template<typename T>
void HashValue(crypto::Sha256Hasher& hasher, T value) {
  std::array<std::uint8_t, sizeof(T)> bytes{};
  std::memcpy(bytes.data(), &value, sizeof(T));
  hasher.Update(bytes);
}

void HashText(crypto::Sha256Hasher& hasher, std::string_view text) {
  HashValue<std::uint64_t>(hasher, text.size());
  hasher.Update(
      {reinterpret_cast<const std::uint8_t*>(text.data()), text.size()});
}

}  // namespace

std::size_t Prompt::ImageAfter(std::size_t position) const {
  std::size_t i = 0;
  while (i < images.size() &&
         images[i].position + images[i].layout.rows() <= position) {
    ++i;
  }
  return i;
}

Prompt Prepare(const ext::ChatRequest& request, const Tokenizer& tokenizer,
               const PromptOptions& options) {
  // Each image renders as <|begin_of_image|><|image|><|end_of_image|>; the
  // one <|image|> then expands to the image's rows.
  std::vector<ContentSpan> spans;
  std::size_t stable = 0;
  std::vector<const ext::ChatMessage::ImagePart*> parts;
  const std::string rendered =
      RenderChat(request, nullptr, &spans, &stable, &parts);
  const std::vector<std::int32_t> rendered_tokens =
      tokenizer.EncodeWithSpecials(rendered, spans);
  Prompt prompt;
  const std::size_t stable_rendered =
      tokenizer.TokensBefore(rendered, stable, rendered_tokens.size(), spans);
  if (parts.empty()) {
    prompt.tokens = rendered_tokens;
    prompt.stable_prefix_tokens = stable_rendered;
    return prompt;
  }

  const std::int32_t begin = tokenizer.Find(GlmTokens::kImageBegin);
  const std::int32_t row = tokenizer.Find(GlmTokens::kImage);
  const std::int32_t end = tokenizer.Find(GlmTokens::kImageEnd);
  if (begin < 0 || row < 0 || end < 0)
    throw std::invalid_argument("GLM-5.3 Flash tokenizer has no image tokens");

  crypto::Sha256Hasher hasher;
  HashText(hasher, kIdentityScheme);
  HashText(hasher, options.encoder_identity);
  prompt.tokens.reserve(rendered_tokens.size());
  prompt.stable_prefix_tokens = stable_rendered;
  std::size_t next = 0;
  for (std::size_t i = 0; i < rendered_tokens.size(); ++i) {
    prompt.tokens.push_back(rendered_tokens[i]);
    if (rendered_tokens[i] != begin)
      continue;
    if (next >= parts.size() || i + 2 >= rendered_tokens.size() ||
        rendered_tokens[i + 1] != row || rendered_tokens[i + 2] != end) {
      throw std::logic_error("GLM-5.3 Flash image markup did not tokenize");
    }
    const auto& part = *parts[next];
    if (part.bytes == nullptr)
      throw std::invalid_argument("image part has no data");
    auto image =
        std::make_shared<const core::Image>(core::DecodeImage(*part.bytes));
    const Layout layout = LayoutFor(image->width, image->height,
                                    options.min_pixels, options.max_pixels);
    PromptImage& entry = prompt.images.emplace_back();
    entry.position = prompt.tokens.size();
    entry.layout = layout;
    entry.image = std::move(image);
    prompt.tokens.insert(prompt.tokens.end(), layout.rows(), row);
    prompt.tokens.push_back(end);
    if (i + 1 < stable_rendered)
      prompt.stable_prefix_tokens += layout.rows() - 1;

    // Images before this one identify prompts that end at its first row.
    prompt.cache_prefixes.push_back({entry.position, {}});
    if (next > 0) {
      const auto digest = hasher.Digest();
      prompt.cache_prefixes.back().identity.assign(digest.begin(),
                                                   digest.end());
    }
    HashValue<std::uint64_t>(hasher, entry.position);
    for (const std::uint32_t v :
         {layout.canvas_width, layout.canvas_height, layout.content_width,
          layout.content_height, entry.image->width, entry.image->height}) {
      HashValue(hasher, v);
    }
    hasher.Update(entry.image->pixels);
    ++next;
    i += 2;
  }
  if (next != parts.size())
    throw std::logic_error("GLM-5.3 Flash image markup did not tokenize");
  const auto digest = hasher.Finish();
  prompt.cache_identity.assign(digest.begin(), digest.end());
  return prompt;
}

}  // namespace gufo::models::glm53::vision
