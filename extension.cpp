#include <gufo/ext/registry.hpp>
#include <gufo/ext/text.hpp>

#include "text_contract.hpp"

// The tool dialect is host-side and registers before any runner is created.
void glm53flash_register(gufo::ext::Registry& registry) {
  (void)registry;
  gufo::ext::RegisterToolDialect(gufo::models::glm53::ToolDialect());
}
