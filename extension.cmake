# GLM-5.3 Flash (glm5-next) source extension.

# Host side: artifact probe, chat template, tool syntax, tokenizer and
# registration.
gufo_extension_target(
  NAME gufo_glm53flash
  SOURCES
    chat_template.cpp
    extension.cpp
    probe.cpp
    runtime/tokenizer.cpp
    text_contract.cpp
    tool_calls.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
)
if(TARGET gufo_glm53flash)
  target_include_directories(gufo_glm53flash PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Probes against a model GGUF: built by `glm53flash_probes`.
if(BUILD_TESTING AND NOT TARGET glm53flash_probes)
  add_custom_target(glm53flash_probes)
endif()
gufo_extension_target(
  NAME glm53flash_tokenize_probe
  SOURCES tools/probe/tokenize_probe.cpp
  LINK_LIBRARIES gufo_glm53flash gufo_ext_core gufo_ext_runtime
)
if(TARGET glm53flash_tokenize_probe)
  set_target_properties(glm53flash_tokenize_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME glm53_tokenize_probe)
  add_dependencies(glm53flash_probes glm53flash_tokenize_probe)
endif()

# Tests. Host contracts need no GPU.
if(BUILD_TESTING AND NOT TARGET glm53flash_tests)
  add_custom_target(glm53flash_tests)
endif()

function(_glm53flash_test name labels)
  cmake_parse_arguments(ARG "" "" "LINK_LIBRARIES" ${ARGN})
  set(target glm53flash_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES tests/${name}_test.cpp
    LINK_LIBRARIES ${ARG_LINK_LIBRARIES} gufo_ext_runtime
  )
  if(NOT TARGET ${target})
    return()
  endif()
  target_compile_definitions(${target} PRIVATE
    GUFO_GLM53_CHAT_GOLDENS="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/chat_goldens.json")
  add_test(NAME glm53flash.${name} COMMAND ${target})
  set_tests_properties(glm53flash.${name} PROPERTIES
    LABELS "glm53flash;${labels}" SKIP_RETURN_CODE 77)
  add_dependencies(glm53flash_tests ${target})
endfunction()

_glm53flash_test(chat_template "cpu;tokenization;tools"
  LINK_LIBRARIES gufo_glm53flash gufo_ext_core)

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/glm53flash)
