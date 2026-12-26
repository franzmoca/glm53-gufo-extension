#ifndef GLM53FLASH_RUNTIME_GLM53_NEED_HPP_
#define GLM53FLASH_RUNTIME_GLM53_NEED_HPP_

#include <cstddef>
#include <cstdint>
#include <gufo/ext/component_cache_resources.hpp>
#include <gufo/ext/memory_need.hpp>
#include <optional>

namespace gufo::models::glm53 {

inline constexpr std::size_t kBatchTransferStreams = 8;

// GPU memory no walk counts: the HIP runtime, kernel code, hipBLAS handles,
// gufo's own three streams (two restore, one background), and the store's
// tables.  Held less counted, on one production load with an earlier gufo.
inline constexpr std::uint64_t kRuntimeBytes = std::uint64_t{496} << 20;

struct NeedParts {
  std::uint64_t weight_bytes = 0;
  std::uint64_t stage_bytes = 0;
  std::uint64_t vision_bytes = 0;
  std::uint64_t scratch_bytes = 0;
  std::uint64_t scratch_host_bytes = 0;
  std::uint64_t session_bytes = 0;
  std::uint64_t session_host_bytes = 0;
  std::uint32_t sessions = 1;
};

[[nodiscard]] constexpr ext::MemoryNeed Need(const NeedParts& p) noexcept {
  const std::uint64_t sessions = p.sessions;
  return {
      .weight_bytes = p.weight_bytes + p.vision_bytes,
      .buffer_bytes = p.scratch_bytes + p.stage_bytes +
                      kBatchTransferStreams * gufo::hip::kTransferStreamBytes +
                      kRuntimeBytes,
      .state_bytes =
          sessions * (p.session_bytes + gufo::hip::kTransferStreamBytes),
      .host_bytes = p.scratch_host_bytes + sessions * p.session_host_bytes,
      // A streamed load makes itself fit, and no resident load is measured.
      .error_bytes = std::nullopt,
  };
}

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_RUNTIME_GLM53_NEED_HPP_
