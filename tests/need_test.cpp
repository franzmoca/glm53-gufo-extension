#include <cstdint>
#include <cstdio>

#include "runtime/glm53_need.hpp"

namespace {

namespace glm = gufo::models::glm53;

constexpr std::uint64_t kMiB = std::uint64_t{1} << 20;
constexpr std::uint64_t kStream = gufo::hip::kTransferStreamBytes;
int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

constexpr std::uint64_t MiB(double mib) {
  return static_cast<std::uint64_t>(mib * static_cast<double>(kMiB));
}

constexpr glm::NeedParts kProduction{
    .weight_bytes = MiB(12307.3),
    .stage_bytes = 2'527'069'696,
    .scratch_bytes = MiB(5103.0),
    .scratch_host_bytes = 256 * 1024,
    .session_bytes = MiB(3290.1) + 2 * kStream,
    .session_host_bytes = MiB(10.5),
    .sessions = 1,
};

glm::NeedParts WithSessions(std::uint32_t sessions) {
  glm::NeedParts parts = kProduction;
  parts.sessions = sessions;
  return parts;
}

}  // namespace

int main() {
  const auto one = glm::Need(kProduction);
  const auto two = glm::Need(WithSessions(2));

  Check(one.weight_bytes == kProduction.weight_bytes, "weights are the plan's");
  Check(one.buffer_bytes ==
            kProduction.scratch_bytes + kProduction.stage_bytes +
                glm::kBatchTransferStreams * kStream + glm::kRuntimeBytes,
        "buffers are scratch, stages, the batch streams, and the runtime");
  Check(one.state_bytes == kProduction.session_bytes + kStream,
        "a session is its count and its transfer stream");
  Check(one.host_bytes ==
            kProduction.scratch_host_bytes + kProduction.session_host_bytes,
        "pinned memory is the scratch's and one session's");

  Check(
      two.state_bytes - one.state_bytes == kProduction.session_bytes + kStream,
      "a session adds its count and its transfer stream");
  Check(two.host_bytes - one.host_bytes == kProduction.session_host_bytes,
        "a session adds its pinned memory");
  Check(two.weight_bytes == one.weight_bytes &&
            two.buffer_bytes == one.buffer_bytes,
        "a session adds no weights or buffers");

  Check(one.ready_bytes() - one.gpu_bytes() == one.host_bytes,
        "pinned memory is outside gpu_bytes");

  glm::NeedParts eager = kProduction;
  eager.vision_bytes = MiB(1190);
  Check(glm::Need(eager).weight_bytes == one.weight_bytes + MiB(1190),
        "an eager encoder is a weight");

  Check(one.managed_bytes == 0 && one.growth_bytes == 0 &&
            one.later_bytes == 0 && !one.error_bytes.has_value(),
        "no managed, growth, later, or error");

  if (g_failures != 0)
    return 1;
  std::printf("need test passed\n");
  return 0;
}
