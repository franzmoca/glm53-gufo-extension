#ifndef GLM53FLASH_TOOL_CALLS_HPP_
#define GLM53FLASH_TOOL_CALLS_HPP_

#include <cstddef>
#include <gufo/ext/text.hpp>
#include <span>
#include <string_view>
#include <utility>
#include <vector>

namespace gufo::models::glm53 {

/// Scans GLM-5.3 tool calls:
///   <tool_call>NAME<arg_key>K</arg_key><arg_value>V</arg_value></tool_call>
/// Whitespace between the tags is accepted.
/// Argument values carry no type tag: values that parse as non-string JSON
/// (number, boolean, null, object, array) are typed; all others stay strings.
void ScanGlmToolCalls(std::string_view text,
                      std::span<const std::string_view> markers,
                      std::vector<ext::ScannedToolCall>* calls,
                      std::vector<std::pair<std::size_t, std::size_t>>* spans,
                      bool partial);

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_TOOL_CALLS_HPP_
