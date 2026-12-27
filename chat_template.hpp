#ifndef GLM53FLASH_CHAT_TEMPLATE_HPP_
#define GLM53FLASH_CHAT_TEMPLATE_HPP_

// GLM-5.3 Flash's chat encoding: the GGUF's `tokenizer.chat_template`,
// rendered in C++.

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <string>
#include <string_view>
#include <vector>

namespace gufo::models::glm53 {

/// Special-token spellings written by the GLM-5.3 template.
struct GlmTokens {
  static constexpr std::string_view kGMask = "[gMASK]";
  static constexpr std::string_view kSop = "<sop>";
  static constexpr std::string_view kEndOfText = "<|endoftext|>";
  static constexpr std::string_view kSystem = "<|system|>";
  static constexpr std::string_view kUser = "<|user|>";
  static constexpr std::string_view kAssistant = "<|assistant|>";
  static constexpr std::string_view kObservation = "<|observation|>";
  static constexpr std::string_view kThinkOpen = "<think>";
  static constexpr std::string_view kThinkClose = "</think>";
  static constexpr std::string_view kCallOpen = "<tool_call>";
  static constexpr std::string_view kCallClose = "</tool_call>";
  static constexpr std::string_view kKeyOpen = "<arg_key>";
  static constexpr std::string_view kKeyClose = "</arg_key>";
  static constexpr std::string_view kValueOpen = "<arg_value>";
  static constexpr std::string_view kValueClose = "</arg_value>";
  static constexpr std::string_view kResponseOpen = "<tool_response>";
  static constexpr std::string_view kResponseClose = "</tool_response>";
  static constexpr std::string_view kImageBegin = "<|begin_of_image|>";
  static constexpr std::string_view kImage = "<|image|>";
  static constexpr std::string_view kImageEnd = "<|end_of_image|>";
};

/// A byte range of a rendered prompt holding request text: message content,
/// reasoning, tool definitions, call names and arguments. Control-token
/// spellings inside these spans stay plain text, never control tokens.
struct ContentSpan {
  std::size_t offset = 0;
  std::size_t size = 0;
};

/// Renders `request` as GLM-5.3 Flash's Jinja chat template does with
/// `add_generation_prompt=True`.
///
/// Request options map to template variables: `reasoning.effort` to
/// `reasoning_effort` (unset, medium, and high render `High`; minimal and low
/// render `Low`; xhigh and max render `Max`), and
/// `reasoning.preserve_thinking == false` to `clear_thinking`. The template
/// has no switch for thinking off; with `reasoning.enabled == false` the
/// generation prompt closes its `<think>`, the way the template renders an
/// assistant turn without reasoning.
/// `developer` messages render as system messages.
///
/// An image part renders as `<|begin_of_image|><|image|><|end_of_image|>`;
/// with `image_offsets`, it renders as nothing and its byte offset in the
/// result is appended instead. `content_spans` receives the request-text
/// byte ranges in order. `stable_prefix_bytes` receives how much of the
/// result the request extended by this turn's reply and a user message
/// renders identically. `image_parts` receives the rendered image parts in
/// order, one per image offset.
[[nodiscard]] std::string RenderChat(
    const ext::ChatRequest& request,
    std::vector<std::size_t>* image_offsets = nullptr,
    std::vector<ContentSpan>* content_spans = nullptr,
    std::size_t* stable_prefix_bytes = nullptr,
    std::vector<const ext::ChatMessage::ImagePart*>* image_parts = nullptr);

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_CHAT_TEMPLATE_HPP_
