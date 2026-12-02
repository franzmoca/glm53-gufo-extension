#include <gufo/ext/generated/glm53flash_constants.hpp>
#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "probe.hpp"
#include "text_contract.hpp"

// The tool dialect is host-side and registers before any runner is created.
void glm53flash_register(gufo::ext::Registry& registry) {
  (void)registry;
  gufo::ext::RegisterToolDialect(gufo::models::glm53::ToolDialect());
}

// Until the HIP runner lands, the provider registers with no execution
// factory: Gufo recognizes the model but cannot run it.
void glm53flash_provider_register(gufo::ext::Registry& registry) {
  namespace glm = gufo::models::glm53;
  registry.AddProvider(
      gufo::ext::generated::extension_glm53flash::kProvider_glm53);
  registry.AddTextProvider({
      .id = "glm53",
      .probe = &glm::ProbeGlm53,
      .probe_gguf = &glm::ProbeGlm53Gguf,
      .create = nullptr,
      .bench_driver = nullptr,
      .prompt_driver = nullptr,
      .chat_driver = nullptr,
      .sampling_defaults = &glm::ProbeSamplingDefaults,
      .accepts_unsized_tensors = false,
  });
}
