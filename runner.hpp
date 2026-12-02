#ifndef GLM53FLASH_RUNNER_HPP_
#define GLM53FLASH_RUNNER_HPP_

#include <gufo/ext/text.hpp>
#include <memory>
#include <string>

namespace gufo::models::glm53 {

/// `TextProvider::create` for `gufo serve`, `gufo prompt`, `gufo chat`, `gufo
/// bench`.
std::shared_ptr<ext::TextModelRunner> CreateGlm53TextRunner(
    const ext::TextRunnerOptions& options, std::string* error);

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_RUNNER_HPP_
