#include "text_contract.hpp"

#include <string>

#include "chat_template.hpp"
#include "tool_calls.hpp"

namespace gufo::models::glm53 {

const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax() {
  using T = GlmTokens;
  static const sampling::JsonConstraint::ToolSyntax syntax{
      .open = std::string(T::kCallOpen),
      .name_prefix = "",
      .name_suffix = "",
      .repeat_prefix = "",
      .repeat_suffix = "",
      .close = std::string(T::kCallClose),
      .call_separator = "",
      .block_close = "",
      .name_delimiters = "<\r\n",
      .values = {},
      .tagged =
          sampling::JsonConstraint::TaggedArguments{
              .parameter_open = std::string(T::kKeyOpen),
              .raw_value_open =
                  std::string(T::kKeyClose) + std::string(T::kValueOpen),
              .typed_value_open =
                  std::string(T::kKeyClose) + std::string(T::kValueOpen),
              .value_close = std::string(T::kValueClose),
              .parameter_separator = "",
          },
      .reasoning_header = true,
  };
  return syntax;
}

ext::ToolDialect ToolDialect() {
  return {
      .markers = {GlmTokens::kCallOpen},
      .reasoning_markers = {GlmTokens::kCallOpen},
      .closers = {},
      .scan_tool_calls = &ScanGlmToolCalls,
      .id = std::string(kToolDialectId),
      .syntax = ToolGrammarSyntax(),
  };
}

sampling::TextSamplingDefaults SamplingDefaults() {
  sampling::TextSamplingValues values;
  values.temperature = 1.0F;
  values.top_p = 0.95F;
  return {values, values, values};
}

std::optional<sampling::TextSamplingDefaults> ProbeSamplingDefaults(
    const core::GgufReader&) {
  return SamplingDefaults();
}

}  // namespace gufo::models::glm53
