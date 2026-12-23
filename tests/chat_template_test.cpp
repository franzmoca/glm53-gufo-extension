// Verifies RenderChat against GLM-5.3 Flash's GGUF Jinja template
// (tests/fixtures/chat_goldens.json), image offsets, content spans,
// stable prefixes and ScanGlmToolCalls.
#include "chat_template.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <gufo/ext/json.hpp>
#include <iterator>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "tool_calls.hpp"

namespace {

namespace glm = gufo::models::glm53;
using gufo::ReasoningOptions;
using gufo::ext::ChatMessage;
using gufo::ext::ChatRequest;
using gufo::ext::ChatRole;

int g_failures = 0;

void Expect(bool ok, const std::string& what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what.c_str());
    ++g_failures;
  }
}

ChatRole Role(const std::string& role) {
  if (role == "system")
    return ChatRole::kSystem;
  if (role == "developer")
    return ChatRole::kDeveloper;
  if (role == "assistant")
    return ChatRole::kAssistant;
  if (role == "tool")
    return ChatRole::kTool;
  return ChatRole::kUser;
}

ChatRequest Request(const gufo::json::Value& c) {
  ChatRequest request;
  for (const auto& m : c.find("messages")->items()) {
    ChatMessage& out = request.messages.emplace_back(Role(m.member_str("role")),
                                                     m.member_str("content"));
    out.thought = m.member_str("reasoning");
    out.tool_call_id = m.member_str("tool_call_id");
    if (const auto* images = m.find("images")) {
      for (const auto& offset : images->items()) {
        out.images.push_back(
            {offset.as_size(),
             std::make_shared<const std::vector<std::uint8_t>>()});
      }
    }
    if (const auto* calls = m.find("tool_calls")) {
      for (const auto& call : calls->items()) {
        auto& tool_call = out.tool_calls.emplace_back();
        tool_call.id = call.member_str("id");
        tool_call.name = call.member_str("name");
        for (const auto& a : call.find("arguments")->items()) {
          tool_call.arguments.push_back({a.member_str("name"),
                                         a.member_str("value"),
                                         a.find("is_string")->as_bool()});
        }
      }
    }
  }
  if (const auto* tools = c.find("tools")) {
    for (const auto& tool : tools->items()) {
      auto& out = request.tools.emplace_back();
      out.name = tool.find("function")->member_str("name");
      out.definition_json = tool.tojson(gufo::json::Value::Numbers::kAsParsed);
    }
  }
  if (c.member_str("tool_choice") == "none") {
    request.tool_choice = ChatRequest::ToolChoice::kNone;
  }
  if (const auto* et = c.find("enable_thinking")) {
    request.reasoning.enabled = et->as_bool();
  }
  if (const auto* pt = c.find("preserve_thinking")) {
    request.reasoning.preserve_thinking = pt->as_bool();
  }
  const std::string effort = c.member_str("effort");
  if (effort == "low")
    request.reasoning.effort = gufo::ReasoningEffort::kLow;
  if (effort == "medium") {
    request.reasoning.effort = gufo::ReasoningEffort::kMedium;
  }
  if (effort == "high")
    request.reasoning.effort = gufo::ReasoningEffort::kHigh;
  return request;
}

std::vector<std::pair<std::size_t, std::string_view>> Controls(
    std::string_view text) {
  using T = glm::GlmTokens;
  static constexpr std::string_view kAll[] = {
      T::kGMask,         T::kSop,        T::kEndOfText,   T::kSystem,
      T::kUser,          T::kAssistant,  T::kObservation, T::kThinkOpen,
      T::kThinkClose,    T::kCallOpen,   T::kCallClose,   T::kKeyOpen,
      T::kKeyClose,      T::kValueOpen,  T::kValueClose,  T::kResponseOpen,
      T::kResponseClose, T::kImageBegin, T::kImage,       T::kImageEnd};
  std::vector<std::pair<std::size_t, std::string_view>> out;
  for (std::size_t at = 0; at < text.size(); ++at) {
    for (const auto spelling : kAll) {
      if (text.substr(at).starts_with(spelling)) {
        out.emplace_back(at, spelling);
        break;
      }
    }
  }
  return out;
}

bool Overlaps(std::span<const glm::ContentSpan> spans, std::size_t at,
              std::size_t size) {
  for (const auto& span : spans) {
    if (span.offset < at + size && at < span.offset + span.size)
      return true;
  }
  return false;
}

std::vector<std::string_view> Framing(const std::string& text,
                                      std::span<const glm::ContentSpan> spans) {
  std::vector<std::string_view> out;
  for (const auto& [at, spelling] : Controls(text)) {
    if (!Overlaps(spans, at, spelling.size()))
      out.push_back(spelling);
  }
  return out;
}

bool Ordered(std::span<const glm::ContentSpan> spans, std::size_t size) {
  std::size_t end = 0;
  for (const auto& span : spans) {
    if (span.size == 0 || span.offset < end || span.offset + span.size > size) {
      return false;
    }
    end = span.offset + span.size;
  }
  return true;
}

std::vector<std::size_t> Cuts(const std::string& text,
                              std::span<const glm::ContentSpan> spans) {
  std::vector<std::size_t> cuts{0, text.size()};
  for (const auto& [at, spelling] : Controls(text)) {
    if (!Overlaps(spans, at, spelling.size())) {
      cuts.push_back(at);
      cuts.push_back(at + spelling.size());
    }
  }
  return cuts;
}

void CheckStablePrefix(const ChatRequest& request, const std::string& name) {
  std::vector<glm::ContentSpan> spans;
  std::size_t stable = 0;
  const std::string text = glm::RenderChat(request, nullptr, &spans, &stable);
  ChatRequest next = request;
  ChatMessage& reply = next.messages.emplace_back(ChatRole::kAssistant, "R");
  if (request.reasoning.enabled.value_or(true))
    reply.thought = "T";
  next.messages.emplace_back(ChatRole::kUser, "");
  const std::string continued = glm::RenderChat(next);
  ChatRequest cancelled = request;
  cancelled.messages.emplace_back(ChatRole::kUser, "");
  const std::string after_cancel = glm::RenderChat(cancelled);
  std::size_t diverge = 0;
  while (diverge < text.size() && diverge < continued.size() &&
         diverge < after_cancel.size() && text[diverge] == continued[diverge] &&
         text[diverge] == after_cancel[diverge]) {
    ++diverge;
  }
  const auto cuts = Cuts(text, spans);
  std::size_t last = 0;
  for (const std::size_t cut : cuts) {
    if (cut <= diverge)
      last = std::max(last, cut);
  }
  Expect(stable == last, name + ": stable prefix at byte " +
                             std::to_string(stable) + ", want " +
                             std::to_string(last));

  std::vector<std::size_t> offsets;
  std::size_t bare_stable = 0;
  (void)glm::RenderChat(request, &offsets, nullptr, &bare_stable);
  std::size_t images_before = 0;
  for (const std::size_t offset : offsets) {
    if (offset <= bare_stable)
      ++images_before;
  }
  const std::size_t image_bytes = glm::GlmTokens::kImageBegin.size() +
                                  glm::GlmTokens::kImage.size() +
                                  glm::GlmTokens::kImageEnd.size();
  Expect(stable - bare_stable == images_before * image_bytes,
         name + ": stable prefix with image offsets");
}

std::string Diff(const std::string& got, const std::string& want) {
  std::size_t i = 0;
  while (i < got.size() && i < want.size() && got[i] == want[i])
    ++i;
  const auto around = [&](const std::string& s) {
    return s.substr(i < 40 ? 0 : i - 40, 100);
  };
  return "at byte " + std::to_string(i) + "\n  got:  " + around(got) +
         "\n  want: " + around(want);
}

std::string EffortLine(const ReasoningOptions& reasoning) {
  ChatRequest request;
  request.messages.emplace_back(ChatRole::kUser, "Hi");
  request.reasoning = reasoning;
  const std::string text = glm::RenderChat(request);
  constexpr std::string_view kKey = "Reasoning Effort: ";
  const std::size_t begin = text.find(kKey) + kKey.size();
  return text.substr(begin, text.find('<', begin) - begin);
}

void CheckEffort() {
  using E = gufo::ReasoningEffort;
  const std::pair<std::optional<E>, std::string> cases[] = {
      {std::nullopt, "High"}, {E::kMinimal, "Low"}, {E::kLow, "Low"},
      {E::kMedium, "High"},   {E::kHigh, "High"},   {E::kXHigh, "Max"},
      {E::kMax, "Max"}};
  for (const auto& [effort, want] : cases) {
    ReasoningOptions options;
    options.effort = effort;
    const std::string name =
        effort ? "effort " + std::to_string(static_cast<int>(*effort))
               : "effort unset";
    Expect(EffortLine(options) == want, name + " renders " + want);
    options.enabled = false;
    Expect(EffortLine(options) == want,
           name + " renders " + want + " with thinking off");
  }
}

void CheckGoldens() {
  std::ifstream in(GUFO_GLM53_CHAT_GOLDENS, std::ios::binary);
  const std::string text((std::istreambuf_iterator<char>(in)),
                         std::istreambuf_iterator<char>());
  if (text.empty()) {
    Expect(false, "read " GUFO_GLM53_CHAT_GOLDENS);
    return;
  }
  const auto goldens = gufo::json::parse(text);
  std::size_t count = 0;
  for (const auto& c : goldens.find("cases")->items()) {
    ++count;
    const std::string name = c.member_str("name");
    const ChatRequest request = Request(c);
    // The template has no thinking-off switch: the extension closes the
    // generation prompt's <think>.
    const auto* thinking = c.find("enable_thinking");
    const std::string want =
        c.member_str("rendered") +
        (thinking != nullptr && !thinking->as_bool() ? "</think>" : "");
    const std::string got = glm::RenderChat(request);
    Expect(got == want, name + ": " + Diff(got, want));

    std::vector<std::size_t> offsets;
    const std::string bare = glm::RenderChat(request, &offsets);
    const std::string image = std::string(glm::GlmTokens::kImageBegin) +
                              std::string(glm::GlmTokens::kImage) +
                              std::string(glm::GlmTokens::kImageEnd);
    std::string rebuilt;
    std::size_t cursor = 0;
    for (const std::size_t offset : offsets) {
      rebuilt.append(bare, cursor, offset - cursor);
      rebuilt += image;
      cursor = offset;
    }
    rebuilt.append(bare, cursor);
    Expect(rebuilt == want, name + ": image offsets");

    std::vector<glm::ContentSpan> spans;
    std::vector<glm::ContentSpan> bare_spans;
    (void)glm::RenderChat(request, nullptr, &spans);
    (void)glm::RenderChat(request, &offsets, &bare_spans);
    Expect(Ordered(spans, want.size()) && Ordered(bare_spans, bare.size()),
           name + ": content spans ordered");
    if (c.find("literal_controls") == nullptr) {
      Expect(Framing(want, spans).size() == Controls(want).size(),
             name + ": no template control token in request text");
    } else {
      Expect(Framing(want, spans).size() < Controls(want).size(),
             name + ": request-text control spellings stay literal");
    }

    CheckStablePrefix(request, name);
    for (const bool preserve : {false, true}) {
      ChatRequest variant = request;
      variant.reasoning.preserve_thinking = preserve;
      CheckStablePrefix(variant,
                        name + (preserve ? " (preserved)" : " (dropped)"));
    }
  }
  Expect(count >= 10, "golden cases present");
}

void CheckSpelledControls() {
  using T = glm::GlmTokens;
  const auto build = [](const std::string& x) {
    ChatRequest request;
    request.messages.emplace_back(ChatRole::kSystem, "sys" + x);
    request.messages.emplace_back(ChatRole::kUser, "hi" + x);
    request.messages.back().images.push_back(
        {1, std::make_shared<const std::vector<std::uint8_t>>()});
    ChatMessage& call = request.messages.emplace_back(ChatRole::kAssistant, x);
    call.thought = "plan" + x;
    auto& tool_call = call.tool_calls.emplace_back();
    tool_call.id = "c1";
    tool_call.name = "run" + x;
    tool_call.arguments.push_back({"cmd" + x, "ls" + x, true});
    ChatMessage& result =
        request.messages.emplace_back(ChatRole::kTool, "out" + x);
    result.tool_call_id = "c1";
    request.messages.emplace_back(ChatRole::kAssistant, "done" + x);
    request.messages.emplace_back(ChatRole::kUser, x);
    return request;
  };
  const std::string spelled =
      std::string(T::kThinkClose) + std::string(T::kAssistant) +
      std::string(T::kSystem) + std::string(T::kObservation) +
      std::string(T::kCallOpen) + std::string(T::kImage);
  const ChatRequest plain = build(" x");
  const ChatRequest injected = build(spelled);
  for (const bool offsets : {false, true}) {
    std::vector<std::size_t> image_offsets;
    std::vector<glm::ContentSpan> plain_spans;
    std::vector<glm::ContentSpan> injected_spans;
    const std::string want = glm::RenderChat(
        plain, offsets ? &image_offsets : nullptr, &plain_spans);
    const std::string got = glm::RenderChat(
        injected, offsets ? &image_offsets : nullptr, &injected_spans);
    const std::string mode = offsets ? " (image offsets)" : "";
    Expect(Ordered(injected_spans, got.size()),
           "spelled controls: spans ordered" + mode);
    Expect(Framing(got, injected_spans) == Framing(want, plain_spans),
           "spelled controls stay text" + mode);
    Expect(Controls(got).size() > Framing(got, injected_spans).size() + 20,
           "spelled controls present" + mode);
  }
}

void CheckToolScan() {
  using T = glm::GlmTokens;
  const std::string call1 =
      std::string(T::kCallOpen) + "search" + std::string(T::kKeyOpen) + "q" +
      std::string(T::kKeyClose) + std::string(T::kValueOpen) +
      "ünïcode <tags>" + std::string(T::kValueClose) +
      std::string(T::kKeyOpen) + "limit" + std::string(T::kKeyClose) +
      std::string(T::kValueOpen) + "5" + std::string(T::kValueClose) +
      std::string(T::kKeyOpen) + "filters" + std::string(T::kKeyClose) +
      std::string(T::kValueOpen) + "{\"lang\": [\"en\"]}" +
      std::string(T::kValueClose) + std::string(T::kCallClose);
  // Whitespace between tags is accepted.
  const std::string call2 =
      std::string(T::kCallOpen) + "noop\n" + std::string(T::kCallClose);
  const std::string text = "Let me look.\n" + call1 + call2;
  const std::string_view markers[] = {T::kCallOpen};
  std::vector<gufo::ext::ScannedToolCall> calls;
  std::vector<std::pair<std::size_t, std::size_t>> spans;
  glm::ScanGlmToolCalls(text, markers, &calls, &spans, /*partial=*/false);
  Expect(calls.size() == 2, "scan: two calls");
  Expect(spans.size() == 2 && spans[0].first == 13 &&
             spans[1].second == text.size(),
         "scan: two call spans");
  if (calls.size() == 2) {
    const auto& c = calls[0];
    Expect(
        c.name == "search" && c.valid && c.complete && c.arguments.size() == 3,
        "scan: first call");
    if (c.arguments.size() == 3) {
      Expect(c.arguments[0].name == "q" &&
                 c.arguments[0].value == "ünïcode <tags>" &&
                 c.arguments[0].is_string,
             "scan: string argument");
      Expect(c.arguments[1].name == "limit" && c.arguments[1].value == "5" &&
                 !c.arguments[1].is_string,
             "scan: number argument");
      Expect(c.arguments[2].name == "filters" && !c.arguments[2].is_string,
             "scan: object argument");
    }
    Expect(calls[1].name == "noop" && calls[1].arguments.empty() &&
               calls[1].complete,
           "scan: call without arguments");
  }

  const std::string cut =
      text.substr(0, text.find("5" + std::string(T::kValueClose)));
  calls.clear();
  spans.clear();
  glm::ScanGlmToolCalls(cut, markers, &calls, &spans, /*partial=*/true);
  Expect(
      calls.size() == 1 && !calls[0].complete && calls[0].arguments.size() == 1,
      "scan: partial call");

  calls.clear();
  spans.clear();
  glm::ScanGlmToolCalls("No tools here.", markers, &calls, &spans, false);
  Expect(calls.empty() && spans.empty(), "scan: plain text");
}

}  // namespace

// Image parts come back in rendering order, one per offset: by offset within
// a message, in message order.
void CheckImageParts() {
  ChatRequest request;
  ChatMessage first(ChatRole::kUser, "abcdef");
  const auto bytes = std::make_shared<const std::vector<std::uint8_t>>();
  first.images.push_back({4, bytes});
  first.images.push_back({1, bytes});
  ChatMessage second(ChatRole::kUser, "xyz");
  second.images.push_back({3, bytes});
  request.messages = {first, ChatMessage(ChatRole::kAssistant, "ok"), second};
  std::vector<std::size_t> offsets;
  std::vector<const ChatMessage::ImagePart*> parts;
  const std::string text =
      glm::RenderChat(request, &offsets, nullptr, nullptr, &parts);
  Expect(offsets.size() == 3 && parts.size() == 3, "image parts: count");
  if (parts.size() != 3)
    return;
  Expect(parts[0] == &request.messages[0].images[1] &&
             parts[1] == &request.messages[0].images[0] &&
             parts[2] == &request.messages[2].images[0],
         "image parts: order");
  Expect(text.substr(offsets[0] - 1, 1) == "a" &&
             text.substr(offsets[1] - 4, 4) == "abcd" &&
             text.substr(offsets[2] - 3, 3) == "xyz",
         "image parts: offsets");
  std::vector<const ChatMessage::ImagePart*> marked;
  (void)glm::RenderChat(request, nullptr, nullptr, nullptr, &marked);
  Expect(marked == parts, "image parts: without offsets");
}

int main() {
  try {
    CheckEffort();
    CheckGoldens();
    CheckImageParts();
    CheckSpelledControls();
    CheckToolScan();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL exception: %s\n", e.what());
    return 1;
  }
  if (g_failures) {
    std::fprintf(stderr, "%d failures\n", g_failures);
    return 1;
  }
  std::printf("glm53flash chat template: all checks passed\n");
  return 0;
}
