#ifndef GLM53FLASH_TEXT_CONTRACT_HPP_
#define GLM53FLASH_TEXT_CONTRACT_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/text.hpp>
#include <optional>
#include <string_view>

namespace gufo::models::glm53 {

/// Identity of the registered GLM-5.3 tool dialect.
inline constexpr std::string_view kToolDialectId = "glm53";

/// The native call grammar the dialect constrains generation with.
[[nodiscard]] const sampling::JsonConstraint::ToolSyntax& ToolGrammarSyntax();

/// The dialect the extension registers.
[[nodiscard]] ext::ToolDialect ToolDialect();

/// The GGUF's generation defaults: temperature 1.0, top-p 0.95.
[[nodiscard]] sampling::TextSamplingDefaults SamplingDefaults();

/// `TextProvider::sampling_defaults`.
[[nodiscard]] std::optional<sampling::TextSamplingDefaults>
ProbeSamplingDefaults(const core::GgufReader& reader);

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_TEXT_CONTRACT_HPP_
