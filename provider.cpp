#include <gufo/ext/generated/glm53flash_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "runner.hpp"
#include "text_contract.hpp"

void glm53flash_provider_register(gufo::ext::Registry& registry) {
  namespace glm = gufo::models::glm53;
  registry.AddProvider(
      gufo::ext::generated::extension_glm53flash::kProvider_glm53);
  registry.AddTextProvider({
      .id = "glm53",
      .probe = &glm::ProbeGlm53,
      .probe_gguf = &glm::ProbeGlm53Gguf,
      .create = &glm::CreateGlm53TextRunner,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &glm::ProbeSamplingDefaults,
      .accepts_unsized_tensors = false,
  });
}
