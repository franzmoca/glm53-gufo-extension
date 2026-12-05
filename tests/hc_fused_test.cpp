// The fused mHC coefficient + pre-norm launch (E48) against the two separate
// launches it replaces: pre, post, comb, xn and the FP16 copy bit for bit.
#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "glm53_ops.h"

namespace {

constexpr uint32_t kHc = 4;
constexpr uint32_t kMixes = (2 + kHc) * kHc;

template<typename T>
T* Upload(const std::vector<T>& v) {
  void* p = nullptr;
  (void)hipMalloc(&p, v.size() * sizeof(T));
  (void)hipMemcpy(p, v.data(), v.size() * sizeof(T), hipMemcpyHostToDevice);
  return static_cast<T*>(p);
}

template<typename T>
std::vector<T> Download(const T* p, size_t n) {
  std::vector<T> v(n);
  (void)hipMemcpy(v.data(), p, n * sizeof(T), hipMemcpyDeviceToHost);
  return v;
}

}  // namespace

int main() {
  int devices = 0;
  if (hipGetDeviceCount(&devices) != hipSuccess || devices == 0) {
    std::puts("hc_fused: no HIP device, skipped");
    return 77;
  }
  std::mt19937 rng(3);
  std::normal_distribution<float> normal(0.0F, 1.0F);
  constexpr uint32_t dim = 4096;
  int failures = 0;
  for (const uint32_t n : {1U, 3U, 8U, 37U}) {
    std::vector<float> mixes(n * kMixes), scale(3), base(kMixes),
        h(static_cast<size_t>(n) * kHc * dim), norm(dim);
    for (auto* v : {&mixes, &scale, &base, &h, &norm})
      for (float& x : *v)
        x = normal(rng);
    float* dm = Upload(mixes);
    float* ds = Upload(scale);
    float* db = Upload(base);
    float* dh = Upload(h);
    float* dn = Upload(norm);
    std::vector<float> zeros(static_cast<size_t>(n) * dim * 2, 0.0F);
    float* pre[2] = {Upload(zeros), Upload(zeros)};
    float* post[2] = {Upload(zeros), Upload(zeros)};
    float* comb[2] = {Upload(zeros), Upload(zeros)};
    float* xn[2] = {Upload(zeros), Upload(zeros)};
    auto* xh0 = reinterpret_cast<uint16_t*>(Upload(zeros));
    auto* xh1 = reinterpret_cast<uint16_t*>(Upload(zeros));
    uint16_t* xh[2] = {xh0, xh1};
    const float hc_eps = 1e-6F, eps = 1e-5F;
    const uint32_t iters = 20;
    if (glm53_hc_coeffs(dm, ds, db, pre[0], post[0], comb[0], hc_eps, iters, n,
                        nullptr) != 0 ||
        glm53_hc_pre_norm_half(dh, pre[0], dn, xn[0], xh[0], dim, n, eps,
                               nullptr) != 0 ||
        glm53_hc_coeffs_pre_norm_half(dm, ds, db, pre[1], post[1], comb[1],
                                      hc_eps, iters, dh, dn, xn[1], xh[1], dim,
                                      n, eps, nullptr) != 0 ||
        hipDeviceSynchronize() != hipSuccess) {
      std::fputs("FAIL: launch\n", stderr);
      return 1;
    }
    const auto same = [&](const float* a, const float* b, size_t count,
                          const char* what) {
      const auto x = Download(a, count);
      const auto y = Download(b, count);
      if (std::memcmp(x.data(), y.data(), count * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL: n %u %s differs\n", n, what);
        ++failures;
      }
    };
    same(pre[0], pre[1], n * kHc, "pre");
    same(post[0], post[1], n * kHc, "post");
    same(comb[0], comb[1], n * kHc * kHc, "comb");
    same(xn[0], xn[1], static_cast<size_t>(n) * dim, "xn");
    same(reinterpret_cast<float*>(xh[0]), reinterpret_cast<float*>(xh[1]),
         static_cast<size_t>(n) * dim / 2, "x_half");
    for (void* p : {static_cast<void*>(dm), static_cast<void*>(ds),
                    static_cast<void*>(db), static_cast<void*>(dh),
                    static_cast<void*>(dn), static_cast<void*>(pre[0]),
                    static_cast<void*>(pre[1]), static_cast<void*>(post[0]),
                    static_cast<void*>(post[1]), static_cast<void*>(comb[0]),
                    static_cast<void*>(comb[1]), static_cast<void*>(xn[0]),
                    static_cast<void*>(xn[1]), static_cast<void*>(xh0),
                    static_cast<void*>(xh1)})
      (void)hipFree(p);
  }
  if (failures != 0)
    return 1;
  std::puts("hc_fused: ok");
  return 0;
}
