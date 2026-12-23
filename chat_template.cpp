#include "chat_template.hpp"

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/json.hpp>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::glm53 {
namespace {

using ext::ChatMessage;
using ext::ChatRole;
using T = GlmTokens;

// Python's str.strip() whitespace, for the ASCII range templates meet.
bool PySpace(char c) {
  return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' ||
         c == '\f' || (c >= '\x1c' && c <= '\x1f');
}

// Serializes one tool as the template's `tool_to_json`: the `function`
// object when present, without `defer_loading` and `strict`, in key order.
std::string ToolJson(const ext::ChatTool& tool) {
  json::Value fn;
  if (!tool.definition_json.empty()) {
    json::Value def = json::parse(tool.definition_json);
    const json::Value* inner = def.find("function");
    fn = inner != nullptr ? *inner : def;
  } else {
    fn = json::Value::object();
    fn["name"] = tool.name;
    if (!tool.description.empty())
      fn["description"] = tool.description;
    fn["parameters"] =
        json::parse(tool.parameters_json.empty() ? "{}" : tool.parameters_json);
  }
  if (!fn.is_object())
    return fn.tojson(json::Value::Numbers::kAsParsed);
  std::string out = "{";
  bool first = true;
  for (const auto& [key, value] : fn.members()) {
    if (key == "defer_loading" || key == "strict")
      continue;
    if (!first)
      out += ", ";
    first = false;
    out += json::Value(key).tojson();
    out += ": ";
    out += value.tojson(json::Value::Numbers::kAsParsed);
  }
  out += "}";
  return out;
}

// The rendered prompt and, when requested, the byte spans of request text.
class Writer {
public:
  explicit Writer(std::vector<ContentSpan>* spans) : spans_(spans) {}

  /// Template framing: its control-token spellings tokenize as control tokens.
  void Markup(std::string_view text) { out_ += text; }

  /// Request text: its control-token spellings stay literal text.
  void Text(std::string_view text) {
    if (text.empty())
      return;
    if (spans_ != nullptr) {
      if (!spans_->empty() &&
          spans_->back().offset + spans_->back().size == out_.size()) {
        spans_->back().size += text.size();
      } else {
        spans_->push_back({out_.size(), text.size()});
      }
    }
    out_ += text;
  }

  /// An image part's markup; the part is recorded in rendering order.
  void Image(std::string_view markup, const ChatMessage::ImagePart& part) {
    out_ += markup;
    images_.push_back(&part);
  }

  std::string& str() { return out_; }
  std::vector<const ChatMessage::ImagePart*>& images() { return images_; }

private:
  std::string out_;
  std::vector<const ChatMessage::ImagePart*> images_;
  std::vector<ContentSpan>* spans_;
};

void ToolsPrompt(Writer& w, const std::vector<ext::ChatTool>& tools) {
  w.Markup(T::kSystem);
  w.Markup(
      "\n# Tools\n\nYou may call one or more functions to assist with the user "
      "query.\n\nYou are provided with function signatures within "
      "<tools></tools> XML tags:\n<tools>\n");
  for (const auto& tool : tools) {
    w.Text(ToolJson(tool));
    w.Markup("\n");
  }
  w.Markup(
      "</tools>\n\nFor each function call, output the function name and "
      "arguments within the following XML format:\n");
  w.Markup(T::kCallOpen);
  w.Markup("{function-name}");
  for (const char* n : {"1", "2"}) {
    w.Markup(T::kKeyOpen);
    w.Markup(std::string("{arg-key-") + n + "}");
    w.Markup(T::kKeyClose);
    w.Markup(T::kValueOpen);
    w.Markup(std::string("{arg-value-") + n + "}");
    w.Markup(T::kValueClose);
  }
  w.Markup("...");
  w.Markup(T::kCallClose);
}

// Message text with its images, from byte `begin` to `end` of the content
// (framing suffix included when `end` reaches the content's end).
void Content(Writer& w, const ChatMessage& message, std::string_view image,
             std::size_t begin = 0, std::size_t end = std::string::npos) {
  const std::string full = message.content + message.framing_suffix;
  end = std::min(end, full.size());
  begin = std::min(begin, end);
  std::vector<std::pair<std::size_t, const ChatMessage::ImagePart*>> parts;
  parts.reserve(message.images.size());
  for (const auto& part : message.images) {
    parts.emplace_back(std::min(part.offset, message.content.size()), &part);
  }
  std::ranges::stable_sort(parts, {}, [](const auto& p) { return p.first; });
  const std::string_view text = full;
  std::size_t cursor = begin;
  for (const auto& [offset, part] : parts) {
    if (offset < begin || offset > end)
      continue;
    if (offset > cursor) {
      w.Text(text.substr(cursor, offset - cursor));
      cursor = offset;
    }
    w.Image(image, *part);
  }
  if (cursor < end)
    w.Text(text.substr(cursor, end - cursor));
}

std::string ImageMarker(const ext::ChatRequest& request) {
  static std::atomic<std::uint64_t> counter{std::random_device{}()};
  for (;;) {
    const std::string marker =
        "\x01glm53-image-" + std::to_string(counter++) + "\x01";
    const bool used =
        std::ranges::any_of(request.messages, [&](const ChatMessage& m) {
          return m.content.find(marker) != std::string::npos ||
                 m.framing_suffix.find(marker) != std::string::npos ||
                 m.thought.find(marker) != std::string::npos;
        });
    if (!used)
      return marker;
  }
}

std::string ArgumentValue(const ChatMessage::ToolArgument& argument) {
  if (argument.is_string)
    return argument.value;
  try {
    return json::parse(argument.value).tojson(json::Value::Numbers::kAsParsed);
  } catch (...) {
    return argument.value;
  }
}

void Assistant(Writer& w, const ChatMessage& m, std::string_view image,
               bool keep_reasoning) {
  w.Markup(T::kAssistant);
  const std::string full = m.content + m.framing_suffix;
  std::size_t begin = 0;
  std::optional<std::string_view> reasoning;
  if (!m.thought.empty()) {
    reasoning = m.thought;
  } else if (const std::size_t close = full.rfind(T::kThinkClose);
             close != std::string::npos) {
    // content.split('</think>')[0].split('<think>')[-1], then the content
    // after the last '</think>'.
    const std::size_t first_close = full.find(T::kThinkClose);
    std::string_view head = std::string_view(full).substr(0, first_close);
    if (const std::size_t open = head.rfind(T::kThinkOpen);
        open != std::string_view::npos) {
      head = head.substr(open + T::kThinkOpen.size());
    }
    reasoning = head;
    begin = close + T::kThinkClose.size();
  }
  w.Markup(T::kThinkOpen);
  if (keep_reasoning && reasoning)
    w.Text(*reasoning);
  w.Markup(T::kThinkClose);

  // content.strip()
  std::size_t end = full.size();
  while (begin < end && PySpace(full[begin]))
    ++begin;
  while (end > begin && PySpace(full[end - 1]))
    --end;
  Content(w, m, image, begin, end);

  for (const auto& call : m.tool_calls) {
    w.Markup(T::kCallOpen);
    w.Text(call.name);
    for (const auto& arg : call.arguments) {
      w.Markup(T::kKeyOpen);
      w.Text(arg.name);
      w.Markup(T::kKeyClose);
      w.Markup(T::kValueOpen);
      w.Text(ArgumentValue(arg));
      w.Markup(T::kValueClose);
    }
    w.Markup(T::kCallClose);
  }
}

void ToolResponse(Writer& w, const ChatMessage& m, std::string_view image) {
  w.Markup(T::kResponseOpen);
  Content(w, m, image);
  w.Markup(T::kResponseClose);
}

// A run of tool messages [first, last]: answers in the order of the calls
// they answer when every id is present, unique and matches one call of the
// assistant message before the run; in message order otherwise.
void ToolBlock(Writer& w, const std::vector<ChatMessage>& messages,
               std::size_t first, std::size_t last, std::string_view image) {
  w.Markup(T::kObservation);
  const ChatMessage* caller =
      first > 0 && messages[first - 1].role == ChatRole::kAssistant &&
              !messages[first - 1].tool_calls.empty()
          ? &messages[first - 1]
          : nullptr;
  bool sortable = caller != nullptr;
  if (sortable) {
    const auto& calls = caller->tool_calls;
    for (std::size_t k = first; sortable && k <= last; ++k) {
      const std::string& id = messages[k].tool_call_id;
      const auto same = [&](std::size_t j) {
        return messages[j].tool_call_id == id;
      };
      std::size_t count = 0;
      for (std::size_t j = first; j <= last; ++j)
        count += same(j) ? 1 : 0;
      sortable =
          !id.empty() && count == 1 &&
          std::ranges::any_of(calls, [&](const auto& c) { return c.id == id; });
    }
    for (std::size_t i = 0; sortable && i < calls.size(); ++i) {
      if (calls[i].id.empty())
        sortable = false;
      for (std::size_t j = i + 1; sortable && j < calls.size(); ++j) {
        if (calls[j].id == calls[i].id)
          sortable = false;
      }
    }
  }
  if (sortable) {
    for (const auto& call : caller->tool_calls) {
      for (std::size_t k = first; k <= last; ++k) {
        if (messages[k].tool_call_id == call.id) {
          ToolResponse(w, messages[k], image);
        }
      }
    }
  } else {
    for (std::size_t k = first; k <= last; ++k) {
      ToolResponse(w, messages[k], image);
    }
  }
}

std::string_view EffortName(const ReasoningOptions& reasoning) {
  switch (reasoning.effort.value_or(ReasoningEffort::kHigh)) {
    case ReasoningEffort::kMinimal:
    case ReasoningEffort::kLow:
      return "Low";
    case ReasoningEffort::kMedium:
    case ReasoningEffort::kHigh:
      return "High";
    case ReasoningEffort::kXHigh:
    case ReasoningEffort::kMax:
      return "Max";
  }
  return "High";
}

}  // namespace

std::string RenderChat(
    const ext::ChatRequest& request, std::vector<std::size_t>* image_offsets,
    std::vector<ContentSpan>* content_spans, std::size_t* stable_prefix_bytes,
    std::vector<const ChatMessage::ImagePart*>* image_parts) {
  const auto& messages = request.messages;
  if (messages.empty()) {
    throw std::invalid_argument("GLM-5.3 chat request has no messages");
  }
  const std::string marker = image_offsets != nullptr
                                 ? ImageMarker(request)
                                 : std::string(T::kImageBegin) +
                                       std::string(T::kImage) +
                                       std::string(T::kImageEnd);
  if (content_spans != nullptr)
    content_spans->clear();
  Writer w(content_spans);

  const bool clear_thinking =
      !request.reasoning.preserve_thinking.value_or(true);
  const bool enable_thinking = request.reasoning.enabled.value_or(true);

  w.Markup(T::kGMask);
  w.Markup(T::kSop);
  w.Markup(T::kSystem);
  w.Markup("Reasoning Effort: ");
  w.Markup(EffortName(request.reasoning));
  if (request.tool_choice != ext::ChatRequest::ToolChoice::kNone &&
      !request.tools.empty()) {
    ToolsPrompt(w, request.tools);
  }

  std::size_t last_user = messages.size();
  for (std::size_t i = 0; i < messages.size(); ++i) {
    if (messages[i].role == ChatRole::kUser)
      last_user = i;
  }

  // With clear_thinking, reasoning after the last user message is dropped
  // once another user message follows: the prompt is stable up to it.
  std::optional<std::size_t> stable;
  for (std::size_t i = 0; i < messages.size(); ++i) {
    const ChatMessage& m = messages[i];
    switch (m.role) {
      case ChatRole::kUser:
        w.Markup(T::kUser);
        Content(w, m, marker);
        break;
      case ChatRole::kSystem:
      case ChatRole::kDeveloper:
        w.Markup(T::kSystem);
        Content(w, m, marker);
        break;
      case ChatRole::kAssistant: {
        const bool after_last_user =
            last_user == messages.size() || i > last_user;
        const bool has_reasoning =
            !m.thought.empty() ||
            (m.content + m.framing_suffix).find(T::kThinkClose) !=
                std::string::npos;
        if (clear_thinking && after_last_user && has_reasoning && !stable) {
          stable = w.str().size() + T::kAssistant.size() + T::kThinkOpen.size();
        }
        Assistant(w, m, marker, !clear_thinking || after_last_user);
        break;
      }
      case ChatRole::kTool: {
        if (i > 0 && messages[i - 1].role == ChatRole::kTool)
          break;
        std::size_t last = i;
        while (last + 1 < messages.size() &&
               messages[last + 1].role == ChatRole::kTool) {
          ++last;
        }
        ToolBlock(w, messages, i, last, marker);
        break;
      }
    }
  }

  // A following user turn starts with `<|user|>` rather than `<|assistant|>`.
  if (!stable)
    stable = w.str().size();
  w.Markup(T::kAssistant);
  w.Markup(T::kThinkOpen);
  if (!enable_thinking)
    w.Markup(T::kThinkClose);

  std::string& out = w.str();
  std::size_t stable_bytes = stable.value_or(out.size());
  if (image_offsets != nullptr) {
    image_offsets->clear();
    std::string clean;
    std::vector<std::size_t> removed;
    std::size_t cursor = 0;
    for (std::size_t at = out.find(marker); at != std::string::npos;
         at = out.find(marker, cursor)) {
      clean.append(out, cursor, at - cursor);
      image_offsets->push_back(clean.size());
      removed.push_back(at);
      cursor = at + marker.size();
    }
    clean.append(out, cursor);
    out = std::move(clean);
    const auto rebase = [&](std::size_t offset) {
      std::size_t gone = 0;
      for (const std::size_t at : removed) {
        if (at + marker.size() > offset)
          break;
        gone += marker.size();
      }
      return offset - gone;
    };
    stable_bytes = rebase(stable_bytes);
    if (content_spans != nullptr) {
      for (auto& span : *content_spans) {
        const std::size_t begin = rebase(span.offset);
        span.size = rebase(span.offset + span.size) - begin;
        span.offset = begin;
      }
      std::erase_if(*content_spans,
                    [](const ContentSpan& span) { return span.size == 0; });
    }
  }
  if (stable_prefix_bytes != nullptr)
    *stable_prefix_bytes = stable_bytes;
  if (image_parts != nullptr)
    *image_parts = std::move(w.images());
  return std::move(out);
}

}  // namespace gufo::models::glm53
