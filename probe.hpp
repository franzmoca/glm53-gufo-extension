#ifndef GLM53FLASH_PROBE_HPP_
#define GLM53FLASH_PROBE_HPP_

#include <gufo/ext/gguf_reader.hpp>
#include <string_view>

namespace gufo::models::glm53 {

/// Matches a `glm5-next` model GGUF (not an mmproj or other sidecar).
[[nodiscard]] bool ProbeGlm53Gguf(const core::GgufReader& reader);

/// `model_root` is the model's first GGUF shard.
[[nodiscard]] bool ProbeGlm53(std::string_view model_root);

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_PROBE_HPP_
