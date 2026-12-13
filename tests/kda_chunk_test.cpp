// glm53_kda_chunk (chunked WY form) against glm53_kda_scan (the token
// recurrence) from the same state: the final state and every output must
// agree to 1e-5 relative (docs/models/glm-5.3-flash/MODEL.md).

#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#include "glm53_kda_wmma.h"
#include "glm53_ops.h"

namespace {

constexpr int kDim = 128;

float* Device(const std::vector<float>& host) {
  void* p = nullptr;
  if (hipMalloc(&p, host.size() * sizeof(float)) != hipSuccess)
    return nullptr;
  (void)hipMemcpy(p, host.data(), host.size() * sizeof(float),
                  hipMemcpyHostToDevice);
  return static_cast<float*>(p);
}

std::vector<float> Host(const float* p, std::size_t n) {
  std::vector<float> out(n);
  (void)hipDeviceSynchronize();
  (void)hipMemcpy(out.data(), p, n * sizeof(float), hipMemcpyDeviceToHost);
  return out;
}

double RelDiff(const std::vector<float>& a, const std::vector<float>& b) {
  double num = 0;
  double den = 0;
  for (std::size_t i = 0; i < a.size(); ++i) {
    num += (static_cast<double>(a[i]) - b[i]) * (a[i] - b[i]);
    den += static_cast<double>(b[i]) * b[i];
  }
  return std::sqrt(num / std::max(den, 1e-30));
}

// L2-normalized rows of 128 for heads * n rows.
std::vector<float> Unit(std::mt19937& rng, std::size_t rows) {
  std::normal_distribution<float> dist(0.0F, 1.0F);
  std::vector<float> x(rows * kDim);
  for (std::size_t r = 0; r < rows; ++r) {
    double ss = 0;
    for (int d = 0; d < kDim; ++d) {
      x[r * kDim + d] = dist(rng);
      ss += x[r * kDim + d] * x[r * kDim + d];
    }
    for (int d = 0; d < kDim; ++d)
      x[r * kDim + d] /= static_cast<float>(std::sqrt(ss));
  }
  return x;
}

// `shift` moves the decay gate: 3 is mostly mild, -3 near the -5 bound.
int Check(int heads, int n, std::mt19937& rng, float shift = 3.0F) {
  const std::size_t rows = static_cast<std::size_t>(heads) * n;
  std::normal_distribution<float> normal(0.0F, 1.0F);
  std::vector<float> state(static_cast<std::size_t>(heads) * kDim * kDim);
  for (auto& s : state)
    s = 0.1F * normal(rng);
  const auto q = Unit(rng, rows);
  const auto k = Unit(rng, rows);
  std::vector<float> v(rows * kDim), g(rows * kDim), beta(rows);
  for (auto& x : v)
    x = normal(rng);
  // The model's decay: lower_bound (-5) * sigmoid(.), mostly mild.
  for (auto& x : g)
    x = -5.0F / (1.0F + std::exp(-(normal(rng) - shift)));
  for (auto& b : beta)
    b = 1.0F / (1.0F + std::exp(-normal(rng)));
  float* s_scan = Device(state);
  float* s_chunk = Device(state);
  float* s_wmma = Device(state);
  float *dq = Device(q), *dk = Device(k), *dv = Device(v), *dg = Device(g),
        *db = Device(beta);
  float *o_scan = Device(v), *o_chunk = Device(v), *o_wmma = Device(v);
  void* scratch = nullptr;
  (void)hipMalloc(&scratch, glm53_kda_wmma_scratch_bytes(heads, n));
  int status =
      glm53_kda_scan(s_scan, dq, dk, dv, dg, db, o_scan, heads, n, nullptr);
  status |=
      glm53_kda_chunk(s_chunk, dq, dk, dv, dg, db, o_chunk, heads, n, nullptr);
  status |= glm53_kda_wmma(s_wmma, dq, dk, dv, dg, db, o_wmma, scratch, heads,
                           n, nullptr);
  const auto want_s = Host(s_scan, state.size());
  const auto got_s = Host(s_chunk, state.size());
  const auto wmma_s = Host(s_wmma, state.size());
  const auto want_o = Host(o_scan, v.size());
  const auto got_o = Host(o_chunk, v.size());
  const auto wmma_o = Host(o_wmma, v.size());
  const double ds = RelDiff(got_s, want_s);
  const double dout = RelDiff(got_o, want_o);
  const double wds = RelDiff(wmma_s, want_s);
  const double wdout = RelDiff(wmma_o, want_o);
  const bool ok =
      status == 0 && ds <= 1e-5 && dout <= 1e-5 && wds <= 2e-3 && wdout <= 2e-3;
  std::printf(
      "%s heads=%d n=%-4d shift=%+.0f chunk(%.2e, %.2e) wmma(%.2e, %.2e)\n",
      ok ? "PASS" : "FAIL", heads, n, shift, ds, dout, wds, wdout);
  for (float* p :
       {s_scan, s_chunk, s_wmma, dq, dk, dv, dg, db, o_scan, o_chunk, o_wmma})
    (void)hipFree(p);
  (void)hipFree(scratch);
  return ok ? 0 : 1;
}

}  // namespace

// GLM53_KDA_BENCH=1: times scan and chunk over 64 heads x 2048 tokens.
void Bench() {
  constexpr int kHeads = 64, kN = 2048;
  const std::size_t rows = static_cast<std::size_t>(kHeads) * kN;
  std::vector<float> zeros(rows * kDim, 0.01F);
  std::vector<float> st(static_cast<std::size_t>(kHeads) * kDim * kDim, 0.0F);
  float *s = Device(st), *x = Device(zeros), *o = Device(zeros);
  std::vector<float> gate(rows * kDim, -0.2F), b(rows, 0.5F);
  float *g = Device(gate), *db = Device(b);
  void* scratch = nullptr;
  (void)hipMalloc(&scratch, glm53_kda_wmma_scratch_bytes(kHeads, kN));
  hipEvent_t e0, e1;
  (void)hipEventCreate(&e0);
  (void)hipEventCreate(&e1);
  const char* names[3] = {"scan ", "chunk", "wmma "};
  for (int which = 0; which < 3; ++which) {
    float best = 1e9F;
    for (int rep = 0; rep < 5; ++rep) {
      (void)hipEventRecord(e0, nullptr);
      if (which == 0)
        (void)glm53_kda_scan(s, x, x, x, g, db, o, kHeads, kN, nullptr);
      else if (which == 1)
        (void)glm53_kda_chunk(s, x, x, x, g, db, o, kHeads, kN, nullptr);
      else
        (void)glm53_kda_wmma(s, x, x, x, g, db, o, scratch, kHeads, kN,
                             nullptr);
      (void)hipEventRecord(e1, nullptr);
      (void)hipEventSynchronize(e1);
      float ms = 0;
      (void)hipEventElapsedTime(&ms, e0, e1);
      best = std::min(best, ms);
    }
    std::printf("%s: %.2f ms for %d heads x %d tokens\n", names[which], best,
                kHeads, kN);
  }
  (void)hipFree(scratch);
}

int main() {
  if (std::getenv("GLM53_KDA_BENCH") != nullptr) {
    Bench();
    return 0;
  }
  int count = 0;
  if (hipGetDeviceCount(&count) != hipSuccess || count == 0) {
    std::printf("no HIP device\n");
    return 77;
  }
  std::mt19937 rng(53);
  int failures = 0;
  failures += Check(4, 1, rng);
  failures += Check(4, 16, rng);
  failures += Check(4, 100, rng);
  failures += Check(64, 300, rng);
  failures += Check(4, 100, rng, 0.0F);
  failures += Check(4, 100, rng, -3.0F);
  std::printf(failures == 0 ? "glm53flash kda_chunk: passed\n"
                            : "glm53flash kda_chunk: %d failures\n",
              failures);
  return failures == 0 ? 0 : 1;
}
