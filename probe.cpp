#include "probe.hpp"

#include <filesystem>
#include <string>
#include <system_error>

namespace gufo::models::glm53 {

bool ProbeGlm53Gguf(const core::GgufReader& reader) {
  if (reader.GetMetadataString("general.architecture").value_or("") !=
      "glm5-next") {
    return false;
  }
  return reader.GetMetadataString("general.type").value_or("model") == "model";
}

bool ProbeGlm53(std::string_view model_root) {
  try {
    const std::filesystem::path path(model_root);
    std::error_code ec;
    if (path.extension() != ".gguf" ||
        !std::filesystem::is_regular_file(path, ec)) {
      return false;
    }
    std::string error;
    const auto reader = core::GgufReader::OpenFile(path.string(), &error);
    return reader != nullptr && ProbeGlm53Gguf(*reader);
  } catch (...) {
    return false;
  }
}

}  // namespace gufo::models::glm53
