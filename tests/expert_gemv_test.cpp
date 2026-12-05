// MTP verify runs 2 to 8 tokens through the grouped routed-expert GEMVs and
// decode runs one token through the single-token GEMVs. Speculative decoding
// keeps greedy output identical to autoregressive decoding only if each token
// of a group sees exactly the single-token arithmetic: this test checks the
// fused gate/up SwiGLU and the down projection bit for bit, for every routed
// expert type of the UD-Q2_K_XL and UD-Q3_K_XL builds.
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "glm53_gemv.h"

namespace {

constexpr uint32_t kExperts = 16;
constexpr uint32_t kUsed = 8;
constexpr uint32_t kModel = 1024;  // d_model stand-in
constexpr uint32_t kFf = 512;      // d_ff_exp stand-in
constexpr float kLimit = 10.0F;

struct TypeCase {
  const char* name;
  int type;
  int block_bytes;
  int d_offset;     // FP16 super-block scale
  int dmin_offset;  // FP16 minimum scale, -1 when absent
};

const TypeCase kTypes[] = {
    {"Q2_K", 10, 84, 80, 82},  {"Q3_K", 11, 110, 108, -1},
    {"Q4_K", 12, 144, 0, 2},   {"Q6_K", 14, 210, 208, -1},
    {"IQ2_XS", 17, 74, 0, -1}, {"IQ3_XXS", 18, 98, 0, -1},
    {"IQ3_S", 21, 110, 0, -1}, {"IQ4_XS", 23, 136, 0, -1},
};

int g_failures = 0;

uint16_t RandomHalf(std::mt19937& rng) {
  // Normal FP16 scales in [2^-8, 2^-5) with a random sign.
  const auto exponent = static_cast<uint16_t>(7 + rng() % 3);
  return static_cast<uint16_t>((rng() & 1) << 15 | exponent << 10 |
                               (rng() & 0x3ff));
}

std::vector<uint8_t> RandomBlocks(const TypeCase& t, std::size_t blocks,
                                  std::mt19937& rng) {
  std::vector<uint8_t> data(blocks * t.block_bytes);
  for (auto& byte : data)
    byte = static_cast<uint8_t>(rng());
  for (std::size_t b = 0; b < blocks; ++b) {
    uint8_t* block = data.data() + b * t.block_bytes;
    const uint16_t d = RandomHalf(rng);
    std::memcpy(block + t.d_offset, &d, 2);
    if (t.dmin_offset >= 0) {
      const uint16_t dmin = RandomHalf(rng);
      std::memcpy(block + t.dmin_offset, &dmin, 2);
    }
  }
  return data;
}

template<typename T>
T* Device(const std::vector<T>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, host.size() * sizeof(T)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(T),
                  hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

std::vector<float> Host(const float* device, std::size_t n) {
  std::vector<float> out(n);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(out.data(), device, n * sizeof(float), hipMemcpyDeviceToHost);
  return out;
}

// Floats that differ in bits, and the first of them.
std::size_t Mismatches(const std::vector<float>& a, const std::vector<float>& b,
                       std::size_t* first) {
  std::size_t count = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    if (std::memcmp(&a[i], &b[i], sizeof(float)) != 0 && count++ == 0)
      *first = i;
  }
  return count;
}

void Check(const TypeCase& t, std::mt19937& rng, uint32_t tokens) {
  const std::size_t gate_bytes =
      static_cast<std::size_t>(kFf) * (kModel / 256) * t.block_bytes;
  const std::size_t down_bytes =
      static_cast<std::size_t>(kModel) * (kFf / 256) * t.block_bytes;
  const auto gate = RandomBlocks(t, gate_bytes / t.block_bytes * kExperts, rng);
  const auto up = RandomBlocks(t, gate_bytes / t.block_bytes * kExperts, rng);
  const auto down = RandomBlocks(t, down_bytes / t.block_bytes * kExperts, rng);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::uniform_real_distribution<float> weight(0.05F, 0.5F);
  std::vector<float> x(static_cast<std::size_t>(tokens) * kModel);
  for (auto& v : x)
    v = normal(rng);
  // Each token routes kUsed distinct experts of kExperts, so groups share
  // experts across tokens.
  const uint32_t slots = tokens * kUsed;
  std::vector<int32_t> ids(slots);
  std::vector<float> route_w(slots);
  for (uint32_t tok = 0; tok < tokens; ++tok) {
    std::vector<int32_t> pool(kExperts);
    for (uint32_t e = 0; e < kExperts; ++e)
      pool[e] = static_cast<int32_t>(e);
    std::shuffle(pool.begin(), pool.end(), rng);
    for (uint32_t j = 0; j < kUsed; ++j) {
      ids[tok * kUsed + j] = pool[j];
      route_w[tok * kUsed + j] = weight(rng);
    }
  }

  auto* d_gate = Device(gate);
  auto* d_up = Device(up);
  auto* d_down = Device(down);
  auto* d_x = Device(x);
  auto* d_ids = Device(ids);
  auto* d_w = Device(route_w);
  auto* d_act1 = Device(std::vector<float>(slots * kFf));
  auto* d_actn = Device(std::vector<float>(slots * kFf));
  auto* d_y1 = Device(std::vector<float>(slots * kModel));
  auto* d_yn = Device(std::vector<float>(slots * kModel));
  auto* d_plan = Device(
      std::vector<int32_t>(GLM53_EXPERT_PLAN_INTS(GLM53_EXPERT_PLAN_SLOTS)));
  int status = 0;
  // Decode: every token alone.
  for (uint32_t tok = 0; tok < tokens; ++tok) {
    const std::size_t s0 = static_cast<std::size_t>(tok) * kUsed;
    status |= glm53_gemv_experts_swiglu(
        t.type, d_gate, d_up, gate_bytes, d_ids + s0, kUsed,
        d_x + static_cast<std::size_t>(tok) * kModel, kModel, kUsed, d_w + s0,
        kLimit, d_act1 + s0 * kFf, kFf, kModel, nullptr, nullptr, 1, nullptr);
    status |= glm53_gemv_experts(t.type, d_down, down_bytes, d_ids + s0, kUsed,
                                 d_act1 + s0 * kFf, kFf, 1, d_y1 + s0 * kModel,
                                 kModel, kFf, nullptr, 1, nullptr);
  }
  // Verify: the tokens as one group; the down projection reads the decode
  // activations so each half is checked on its own.
  status |= glm53_expert_plan(d_ids, slots, d_plan, nullptr);
  status |= glm53_gemv_experts_grouped(
      t.type, d_gate, d_up, d_w, kLimit, gate_bytes, d_plan, slots, tokens, d_x,
      kModel, kUsed, d_actn, kFf, kModel, nullptr, nullptr, 1, nullptr);
  status |= glm53_gemv_experts_grouped(
      t.type, d_down, nullptr, nullptr, 0.0F, down_bytes, d_plan, slots, tokens,
      d_act1, kFf, 1, d_yn, kModel, kFf, nullptr, nullptr, 1, nullptr);
  if (status != 0) {
    std::printf("%-8s n=%u: launch failed\n", t.name, tokens);
    ++g_failures;
  } else {
    std::size_t first = 0;
    const auto a1 = Host(d_act1, slots * kFf);
    const auto an = Host(d_actn, slots * kFf);
    const auto y1 = Host(d_y1, slots * kModel);
    const auto yn = Host(d_yn, slots * kModel);
    const std::size_t bad_act = Mismatches(a1, an, &first);
    if (bad_act != 0) {
      std::printf(
          "%-8s n=%u: gate/up differs in %zu of %zu (first %zu: %.9g "
          "vs %.9g)\n",
          t.name, tokens, bad_act, a1.size(), first, a1[first], an[first]);
      ++g_failures;
    }
    const std::size_t bad_y = Mismatches(y1, yn, &first);
    if (bad_y != 0) {
      std::printf(
          "%-8s n=%u: down differs in %zu of %zu (first %zu: %.9g vs "
          "%.9g)\n",
          t.name, tokens, bad_y, y1.size(), first, y1[first], yn[first]);
      ++g_failures;
    }
  }
  for (void* p : {static_cast<void*>(d_gate), static_cast<void*>(d_up),
                  static_cast<void*>(d_down), static_cast<void*>(d_x),
                  static_cast<void*>(d_ids), static_cast<void*>(d_w),
                  static_cast<void*>(d_act1), static_cast<void*>(d_actn),
                  static_cast<void*>(d_y1), static_cast<void*>(d_yn),
                  static_cast<void*>(d_plan)}) {
    (void)hipFree(p);
  }
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::printf("no HIP device: skipped\n");
    return 77;
  }
  std::mt19937 rng(53);
  for (const auto& t : kTypes) {
    for (uint32_t tokens = 2; tokens <= GLM53_GEMV_MAX_TOKENS / 2; ++tokens)
      Check(t, rng, tokens);
  }
  if (g_failures != 0) {
    std::printf("%d failures\n", g_failures);
    return 1;
  }
  std::printf("glm53flash expert gemv: grouped == single for all types\n");
  return 0;
}
