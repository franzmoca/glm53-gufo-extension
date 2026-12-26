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
    vision/preprocess.cpp
    vision/prompt.cpp
    vision/weights.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    PkgConfig::icu-uc
)
if(TARGET gufo_glm53flash)
  target_include_directories(gufo_glm53flash PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

if(ENGINE_ENABLE_HIP)
  set(GLM53FLASH_MMQ_DIR "${GUFO_EXTENSION_BUILD_ROOT}/kernels/rocm/mmq")

  # Vendored llama.cpp quantized-matmul tier (from the DeepSeek V4.1 Flash
  # extension): its own C++17 dialect, GGML feature macros and tile size, so
  # it stays a separate target. See kernels/rocm/mmq/VENDOR.md.
  set(GLM53FLASH_MMQ_SOURCES
    ${GLM53FLASH_MMQ_DIR}/glm53_ggml_stubs.hip.cpp
    ${GLM53FLASH_MMQ_DIR}/glm53_mmq.hip.cpp
    ${GLM53FLASH_MMQ_DIR}/glm53_mmq_d2r.hip.cpp
    ${GLM53FLASH_MMQ_DIR}/mmid.hip.cpp
    ${GLM53FLASH_MMQ_DIR}/mmvq.hip.cpp
    ${GLM53FLASH_MMQ_DIR}/quantize.hip.cpp)
  add_library(gufo_glm53flash_mmq STATIC ${GLM53FLASH_MMQ_SOURCES})
  # One object per batched weight type outside llama.cpp's default set, from
  # one source.
  foreach(glm53_mmq_type Q4_0 Q5_K Q6_K IQ1_S IQ1_M IQ2_XS IQ2_S Q3_K IQ3_XXS IQ3_S IQ4_XS)
    set(glm53_mmq_type_source
      "${CMAKE_CURRENT_BINARY_DIR}/glm53_mmq_types_${glm53_mmq_type}.hip.cpp")
    file(GENERATE OUTPUT ${glm53_mmq_type_source} CONTENT
      "#define GLM53_MMQ_TYPE GGML_TYPE_${glm53_mmq_type}\n#include \"glm53_mmq_v41_types.hip.cpp\"\n")
    target_sources(gufo_glm53flash_mmq PRIVATE ${glm53_mmq_type_source})
    list(APPEND GLM53FLASH_MMQ_SOURCES ${glm53_mmq_type_source})
  endforeach()
  set_source_files_properties(${GLM53FLASH_MMQ_SOURCES} PROPERTIES LANGUAGE HIP)
  set_target_properties(gufo_glm53flash_mmq PROPERTIES
    HIP_STANDARD 17
    HIP_STANDARD_REQUIRED ON
    POSITION_INDEPENDENT_CODE ON)
  target_compile_definitions(gufo_glm53flash_mmq PRIVATE
    GGML_USE_HIP
    GGML_HIP_NO_VMM
    GLM53_ROCM_WMMA_MMQ_Y=64)
  target_compile_options(gufo_glm53flash_mmq PRIVATE
    -O3 -ffast-math -fno-finite-math-only -Wno-unused-value
    -Wno-unused-command-line-argument)
  target_include_directories(gufo_glm53flash_mmq SYSTEM PUBLIC ${GLM53FLASH_MMQ_DIR})
  target_link_libraries(gufo_glm53flash_mmq PUBLIC hip::host roc::hipblas)
endif()

# Device side: model loader, decoder and kernels.
gufo_extension_target(
  NAME gufo_glm53flash_hip
  SOURCES
    runtime/glm53_model.cpp
    runtime/glm53_decode.cpp
    runtime/glm53_dfly.cpp
    runtime/glm53_dflash.cpp
    kernels/rocm/glm53_ops.hip.cpp
    kernels/rocm/glm53_dflash.hip.cpp
    kernels/rocm/glm53_dense_f16.hip.cpp
    kernels/rocm/glm53_expert_gemv.hip.cpp
    kernels/rocm/glm53_gemv.hip.cpp
    kernels/rocm/glm53_kda_wmma.hip.cpp
    kernels/rocm/glm53_mla_wmma.hip.cpp
    kernels/rocm/glm53_routed_f16.hip.cpp
    vision/encoder.hip
  LINK_LIBRARIES
    gufo_glm53flash
    gufo_glm53flash_mmq
    roc::hipblaslt
    gufo_ext_runtime
    gufo_ext_core
    gufo_ext_hip
)
if(TARGET gufo_glm53flash_hip)
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_ops.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_dflash.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_dense_f16.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_expert_gemv.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_gemv.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_kda_wmma.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_mla_wmma.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_routed_f16.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/vision/encoder.hip
    TARGET_DIRECTORY gufo_glm53flash_hip PROPERTIES LANGUAGE HIP)
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_expert_gemv.hip.cpp
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_gemv.hip.cpp
    TARGET_DIRECTORY gufo_glm53flash_hip PROPERTIES
    COMPILE_OPTIONS "-ffast-math;-fno-finite-math-only")
  set_source_files_properties(
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm/glm53_kda_wmma.hip.cpp
    TARGET_DIRECTORY gufo_glm53flash_hip PROPERTIES
    COMPILE_OPTIONS "-mllvm;-disable-lsr")
  target_include_directories(gufo_glm53flash_hip PUBLIC
    ${CMAKE_CURRENT_LIST_DIR}/kernels/rocm)
  target_compile_options(gufo_glm53flash_hip PRIVATE
    -O3 $<$<COMPILE_LANGUAGE:HIP>:-Wno-unused-command-line-argument>)
endif()

# Serving runner, component cache continuation, and provider registration.
gufo_extension_target(
  NAME gufo_glm53flash_text
  SOURCES
    continuation_adapter.cpp
    provider.cpp
    runner.cpp
  LINK_LIBRARIES
    gufo_glm53flash_hip
    gufo_glm53flash
    gufo_ext_runtime
    gufo_ext_hip
)
if(TARGET gufo_glm53flash_text)
  target_compile_options(gufo_glm53flash_text PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O3>)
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

gufo_extension_target(
  NAME glm53flash_load_probe
  SOURCES tools/probe/load_probe.cpp
  LINK_LIBRARIES gufo_glm53flash_hip gufo_glm53flash gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET glm53flash_load_probe)
  set_target_properties(glm53flash_load_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME glm53_load_probe)
  add_dependencies(glm53flash_probes glm53flash_load_probe)
endif()

gufo_extension_target(
  NAME glm53flash_decode_probe
  SOURCES tools/probe/decode_probe.cpp
  LINK_LIBRARIES gufo_glm53flash_hip gufo_glm53flash gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET glm53flash_decode_probe)
  set_target_properties(glm53flash_decode_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME glm53_decode_probe)
  add_dependencies(glm53flash_probes glm53flash_decode_probe)
endif()

gufo_extension_target(
  NAME glm53flash_vision_probe
  SOURCES tools/probe/vision_probe.cpp
  LINK_LIBRARIES gufo_glm53flash_hip gufo_glm53flash gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET glm53flash_vision_probe)
  set_target_properties(glm53flash_vision_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME glm53_vision_probe)
  add_dependencies(glm53flash_probes glm53flash_vision_probe)
endif()

gufo_extension_target(
  NAME glm53flash_matmul_probe
  SOURCES tools/probe/matmul_probe.cpp
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_hip gufo_ext_core gufo_ext_runtime
)
if(TARGET glm53flash_matmul_probe)
  set_target_properties(glm53flash_matmul_probe PROPERTIES
    EXCLUDE_FROM_ALL TRUE OUTPUT_NAME glm53_matmul_probe)
  add_dependencies(glm53flash_probes glm53flash_matmul_probe)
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
_glm53flash_test(mtp_sampling "cpu;sampling;speculation"
  LINK_LIBRARIES gufo_ext_core)
_glm53flash_test(need "cpu;memory"
  LINK_LIBRARIES gufo_ext_core)
_glm53flash_test(kda_chunk "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(mla_wmma "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(hc_fused "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(bf16_wave "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(screen_head "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(kpool_scores "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(expert_gemv "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_ext_core gufo_ext_hip)
_glm53flash_test(mmvq_typed "hip;gpu;gfx1151"
  LINK_LIBRARIES gufo_glm53flash_hip gufo_glm53flash_mmq gufo_ext_core
    gufo_ext_hip)

set(_glm53flash_uncounted
  "${PROJECT_SOURCE_DIR}/tests/runtime/hip/uncounted_allocations_test.py")
# Gufo's Nix package drops tests/ and its SDK builds without tests, so the
# script can be absent.
if(BUILD_TESTING AND NOT EXISTS "${_glm53flash_uncounted}")
  message(STATUS
    "glm53flash: skipping uncounted_allocations: script not found")
endif()
if(BUILD_TESTING AND EXISTS "${_glm53flash_uncounted}")
  find_package(Python3 COMPONENTS Interpreter)
  if(NOT Python3_Interpreter_FOUND)
    message(STATUS
      "glm53flash: skipping uncounted_allocations: no Python interpreter")
  endif()
  if(Python3_Interpreter_FOUND)
    set(GLM53FLASH_SOURCE_ROOT "${CMAKE_CURRENT_LIST_DIR}")
    configure_file("${CMAKE_CURRENT_LIST_DIR}/tests/uncounted_allocations.json.in"
      "${CMAKE_CURRENT_BINARY_DIR}/glm53flash_uncounted_allocations.json" @ONLY)
    add_test(NAME glm53flash.uncounted_allocations
      COMMAND ${Python3_EXECUTABLE} "${_glm53flash_uncounted}"
        "${CMAKE_CURRENT_BINARY_DIR}/glm53flash_uncounted_allocations.json")
    set_tests_properties(glm53flash.uncounted_allocations PROPERTIES
      LABELS "glm53flash;cpu;repository" TIMEOUT 30)
  endif()
endif()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  DESTINATION share/licenses/gufo/extensions/glm53flash)
