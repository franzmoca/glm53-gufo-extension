#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#include <hipblaslt/hipblaslt.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <mutex>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "vision/encoder.hpp"
#include "vision/weights.hpp"

namespace gufo::models::glm53::vision {
namespace {

/// GEMM operand format: binary16 activations (and the BF16 weights converted
/// on upload, exact within its range), FP32 accumulation.
using Act = _Float16;

/// Binary16 of v, saturated to the finite range.
__device__ inline Act ToAct(float v) {
  return static_cast<Act>(fminf(fmaxf(v, -65504.0F), 65504.0F));
}

/// In place, BF16 weights to binary16 (values below 2^-24 flush to zero).
__global__ void Bf16ToHalf(std::uint16_t* data, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count)
    return;
  const float v = __uint_as_float(std::uint32_t{data[i]} << 16U);
  data[i] = __builtin_bit_cast(std::uint16_t, ToAct(v));
}

/// dst[i] += src[i].
__global__ void AddInPlace(float* dst, const float* src, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count)
    dst[i] += src[i];
}

/// Transpose the F32 merger [o][c][dy*2+dx] into binary16
/// [o][(dy*2+dx)*1024+c].
__global__ void TransposeMergerToHalf(const float* src, _Float16* dst,
                                      std::uint32_t width) {
  constexpr std::size_t kPatches = kMerge * kMerge;
  const std::size_t total = std::size_t{width} * kHidden * kPatches;
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= total)
    return;
  const std::size_t o = i / (kHidden * kPatches);
  const std::size_t rem = i % (kHidden * kPatches);
  const std::size_t p = rem / kHidden;
  const std::size_t c = rem % kHidden;
  dst[i] = ToAct(src[(o * kHidden + c) * kPatches + p]);
}

constexpr unsigned kThreads = 256;
constexpr unsigned kQkv = 3 * kHidden;
constexpr unsigned kGateUp = 2 * kFfn;
/// Rotary pairs per axis: dims [0, 16) rotate by row, [16, 32) by column,
/// each as the pair (i, i + 32).
constexpr unsigned kRopePairs = kHeadDim / 4;
constexpr unsigned kDimSteps = kHeadDim / 16;
constexpr unsigned kAttentionWaves = 4;
/// Blocks of 16 queries per attention wave and 16-key blocks per softmax
/// update, measured best on 31,824 patches (2 x 4, 4 x 2, 4 x 1 and 1 x 4
/// slower; 4 query blocks spill).
constexpr unsigned kQueryBlocks = 2;
constexpr unsigned kKeyBlocks = 2;
/// The QKV and gate/up GEMMs write binary16, which their consumers round
/// to anyway, with the bias added in FP32 before rounding (rounding first
/// moved the 20-row thumbnail prompt's KL from 0.02 to 0.19); the output
/// and down projections, added to the FP32 residual stream, write FP32.
using Narrow = _Float16;
/// Q, K and V sequences are padded to a multiple of this.
constexpr unsigned kKeyTile = 64;
// The padding covers whole query and key blocks.
static_assert(kKeyTile % (16 * kQueryBlocks) == 0 &&
              kKeyTile % (16 * kKeyBlocks) == 0);

using Half16 = __attribute__((__vector_size__(16 * sizeof(_Float16)))) _Float16;
using Float8 = __attribute__((__vector_size__(8 * sizeof(float)))) float;

void Check(hipError_t error) {
  if (error != hipSuccess)
    throw std::runtime_error(hipGetErrorString(error));
}

void CheckBlas(hipblasStatus_t status) {
  if (status != HIPBLAS_STATUS_SUCCESS) {
    throw std::runtime_error("GLM-5.3 vision hipBLAS failure: " +
                             std::to_string(status));
  }
}

struct Allocation {
  void* data{nullptr};
  Allocation() = default;
  explicit Allocation(std::size_t bytes) {
    if (bytes > 0)
      Check(hip::AllocateDevice(&data, bytes));
  }
  ~Allocation() {
    if (data != nullptr)
      (void)hipFree(data);
  }
  Allocation(const Allocation&) = delete;
  Allocation& operator=(const Allocation&) = delete;
  Allocation(Allocation&& other) noexcept
      : data(std::exchange(other.data, nullptr)) {}
  Allocation& operator=(Allocation&& other) noexcept {
    if (this != &other) {
      if (data != nullptr)
        (void)hipFree(data);
      data = std::exchange(other.data, nullptr);
    }
    return *this;
  }
  template<class T>
  T* As() const {
    return static_cast<T*>(data);
  }
};

/// y[rows][out] = x[rows][in] * W[out][in]^T (+ bias[out]), binary16
/// inputs, FP32 accumulation and FP32 or binary16 output, through
/// hipBLASLt; the bias is added in FP32 before the output is rounded. Its
/// first heuristic candidate for FP32 output runs at a quarter of the
/// fastest one on gfx1151 (as does hipBLAS's GemmEx), and per output type
/// and epilogue the fastest is the same solution for every encoder shape and
/// row count, so Tune times the candidates of one shape once per kind and
/// every plan takes that solution when hipBLASLt offers it.
class LtGemm {
public:
  LtGemm() = default;
  LtGemm(const LtGemm&) = delete;
  LtGemm& operator=(const LtGemm&) = delete;
  ~LtGemm() {
    for (auto& [key, plan] : plans_)
      Destroy(plan);
    if (handle_ != nullptr)
      (void)hipblasLtDestroy(handle_);
  }

  static constexpr std::size_t kWorkspaceBytes = std::size_t{32} << 20;

  /// Picks the solutions on a representative shape; false when hipBLASLt
  /// is unusable, and Run then always returns false.
  bool Tune(hipStream_t stream) {
    if (hipblasLtCreate(&handle_) != HIPBLAS_STATUS_SUCCESS) {
      handle_ = nullptr;
      return false;
    }
    workspace_ = Allocation(kWorkspaceBytes);
    bool any = false;
    for (const Kind kind : {Kind{HIP_R_32F, false}, Kind{HIP_R_16F, true}})
      any = Tune(stream, kind) || any;
    if (!any)
      workspace_ = {};
    return any;
  }

  void EnsureWorkspace() {
    if (workspace_.data == nullptr)
      workspace_ = Allocation(kWorkspaceBytes);
  }

  void ReleaseWorkspace() { workspace_ = {}; }

  [[nodiscard]] std::size_t WorkspaceBytes() const noexcept {
    return workspace_.data != nullptr ? kWorkspaceBytes : 0;
  }

  /// y of type `type` (FP32 or binary16); `bias` may be null. False when no
  /// tuned plan serves this kind and shape.
  bool Run(const void* w, const void* x, void* y, hipDataType type,
           const float* bias, unsigned rows, unsigned out, unsigned in,
           hipStream_t stream) {
    const Kind kind{type, bias != nullptr};
    const auto found = solutions_.find(kind);
    if (found == solutions_.end())
      return false;
    auto [it, inserted] =
        plans_.try_emplace(std::tuple{rows, out, in, type, kind.bias});
    Plan& plan = it->second;
    if (inserted) {
      plan.usable = Create(plan, rows, out, in, kind);
      plan.chosen = -1;
      for (std::size_t i = 0; plan.usable && i < plan.candidates.size(); ++i) {
        if (hipblaslt_ext::getIndexFromAlgo(plan.candidates[i].algo) ==
            found->second) {
          plan.chosen = static_cast<int>(i);
        }
      }
      if (plan.chosen < 0)
        plan.usable = false;
    }
    return plan.usable && Launch(plan, plan.candidates[plan.chosen].algo, w, x,
                                 y, bias, stream);
  }

private:
  static constexpr int kCandidates = 16;

  struct Kind {
    hipDataType type;
    bool bias;
    bool operator<(const Kind& other) const {
      return std::tie(type, bias) < std::tie(other.type, other.bias);
    }
  };

  struct Plan {
    hipblasLtMatmulDesc_t desc{nullptr};
    hipblasLtMatrixLayout_t a{nullptr}, b{nullptr}, c{nullptr};
    std::vector<hipblasLtMatmulHeuristicResult_t> candidates;
    int chosen{-1};
    bool usable{false};
  };

  bool Tune(hipStream_t stream, Kind kind) {
    constexpr unsigned kRows = 2048, kOut = 3 * kHidden, kIn = kHidden;
    Allocation w(std::size_t{kOut} * kIn * sizeof(_Float16));
    Allocation x(std::size_t{kRows} * kIn * sizeof(_Float16));
    Allocation y(std::size_t{kRows} * kOut * sizeof(float));
    Allocation bias(std::size_t{kOut} * sizeof(float));
    Check(hipMemsetAsync(w.data, 0, std::size_t{kOut} * kIn * 2, stream));
    Check(hipMemsetAsync(x.data, 0, std::size_t{kRows} * kIn * 2, stream));
    Check(hipMemsetAsync(bias.data, 0, std::size_t{kOut} * 4, stream));
    Plan plan;
    if (!Create(plan, kRows, kOut, kIn, kind)) {
      Destroy(plan);
      return false;
    }
    double best = 0;
    int solution = -1;
    for (auto& candidate : plan.candidates) {
      const auto run = [&] {
        return Launch(plan, candidate.algo, w.data, x.data, y.data,
                      kind.bias ? bias.As<float>() : nullptr, stream);
      };
      if (!run() || hipStreamSynchronize(stream) != hipSuccess)
        continue;
      const auto start = std::chrono::steady_clock::now();
      constexpr int kRepeats = 3;
      bool ok = true;
      for (int r = 0; r < kRepeats; ++r)
        ok = ok && run();
      if (!ok || hipStreamSynchronize(stream) != hipSuccess)
        continue;
      const double seconds = std::chrono::duration<double>(
                                 std::chrono::steady_clock::now() - start)
                                 .count();
      if (solution < 0 || seconds < best) {
        best = seconds;
        solution = hipblaslt_ext::getIndexFromAlgo(candidate.algo);
      }
    }
    Destroy(plan);
    if (solution >= 0)
      solutions_[kind] = solution;
    return solution >= 0;
  }

  bool Create(Plan& plan, unsigned rows, unsigned out, unsigned in,
              Kind kind) const {
    const hipblasOperation_t ta = HIPBLAS_OP_T, tb = HIPBLAS_OP_N;
    const std::size_t workspace = kWorkspaceBytes;
    const hipblasLtEpilogue_t epilogue =
        kind.bias ? HIPBLASLT_EPILOGUE_BIAS : HIPBLASLT_EPILOGUE_DEFAULT;
    const hipDataType bias_type = HIP_R_32F;
    hipblasLtMatmulPreference_t preference = nullptr;
    const auto ok_status = [](hipblasStatus_t status) {
      return status == HIPBLAS_STATUS_SUCCESS;
    };
    bool ok =
        ok_status(hipblasLtMatmulDescCreate(&plan.desc, HIPBLAS_COMPUTE_32F,
                                            HIP_R_32F)) &&
        ok_status(hipblasLtMatmulDescSetAttribute(
            plan.desc, HIPBLASLT_MATMUL_DESC_TRANSA, &ta, sizeof ta)) &&
        ok_status(hipblasLtMatmulDescSetAttribute(
            plan.desc, HIPBLASLT_MATMUL_DESC_TRANSB, &tb, sizeof tb)) &&
        ok_status(hipblasLtMatmulDescSetAttribute(
            plan.desc, HIPBLASLT_MATMUL_DESC_EPILOGUE, &epilogue,
            sizeof epilogue)) &&
        (!kind.bias || ok_status(hipblasLtMatmulDescSetAttribute(
                           plan.desc, HIPBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                           &bias_type, sizeof bias_type))) &&
        ok_status(
            hipblasLtMatrixLayoutCreate(&plan.a, HIP_R_16F, in, out, in)) &&
        ok_status(
            hipblasLtMatrixLayoutCreate(&plan.b, HIP_R_16F, in, rows, in)) &&
        ok_status(
            hipblasLtMatrixLayoutCreate(&plan.c, kind.type, out, rows, out)) &&
        ok_status(hipblasLtMatmulPreferenceCreate(&preference)) &&
        ok_status(hipblasLtMatmulPreferenceSetAttribute(
            preference, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &workspace,
            sizeof workspace));
    if (ok) {
      plan.candidates.resize(kCandidates);
      int found = 0;
      ok = ok_status(hipblasLtMatmulAlgoGetHeuristic(
               handle_, plan.desc, plan.a, plan.b, plan.c, plan.c, preference,
               kCandidates, plan.candidates.data(), &found)) &&
           found > 0;
      plan.candidates.resize(ok ? static_cast<std::size_t>(found) : 0);
    }
    if (preference != nullptr)
      (void)hipblasLtMatmulPreferenceDestroy(preference);
    return ok;
  }

  static void Destroy(Plan& plan) {
    if (plan.a != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(plan.a);
    if (plan.b != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(plan.b);
    if (plan.c != nullptr)
      (void)hipblasLtMatrixLayoutDestroy(plan.c);
    if (plan.desc != nullptr)
      (void)hipblasLtMatmulDescDestroy(plan.desc);
    plan = {};
  }

  bool Launch(const Plan& plan, const hipblasLtMatmulAlgo_t& algo,
              const void* w, const void* x, void* y, const float* bias,
              hipStream_t stream) const {
    constexpr float alpha = 1, beta = 0;
    if (bias != nullptr && hipblasLtMatmulDescSetAttribute(
                               plan.desc, HIPBLASLT_MATMUL_DESC_BIAS_POINTER,
                               &bias, sizeof bias) != HIPBLAS_STATUS_SUCCESS) {
      return false;
    }
    return hipblasLtMatmul(handle_, plan.desc, &alpha, w, plan.a, x, plan.b,
                           &beta, y, plan.c, y, plan.c, &algo, workspace_.data,
                           kWorkspaceBytes, stream) == HIPBLAS_STATUS_SUCCESS;
  }

  hipblasLtHandle_t handle_{nullptr};
  Allocation workspace_;
  std::map<Kind, int> solutions_;
  std::map<std::tuple<unsigned, unsigned, unsigned, hipDataType, bool>, Plan>
      plans_;
};

unsigned Blocks(std::size_t count) {
  return static_cast<unsigned>((count + kThreads - 1) / kThreads);
}

/// Sum over a kThreads block; every thread receives the total.
__device__ float BlockSum(float value, float* shared) {
  shared[threadIdx.x] = value;
  __syncthreads();
  for (unsigned stride = kThreads / 2; stride > 0; stride /= 2) {
    if (threadIdx.x < stride)
      shared[threadIdx.x] += shared[threadIdx.x + stride];
    __syncthreads();
  }
  const float total = shared[0];
  __syncthreads();
  return total;
}

struct Normalization {
  float mean[3];
  float std[3];
};

/// Standardized patches, each ordered channel, row, column like the patch
/// kernels, in 2 x 2 merge-block order: blocks row-major over the merged
/// grid, inside each dy then dx.
__global__ void Patchify(const std::uint8_t* pixels, float* patches,
                         unsigned width, unsigned columns, unsigned count,
                         Normalization norm) {
  const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= count * kPatchValues)
    return;
  const unsigned t = i / kPatchValues;
  const unsigned e = i % kPatchValues;
  const unsigned c = e / (kPatchSize * kPatchSize);
  const unsigned y = (e / kPatchSize) % kPatchSize;
  const unsigned x = e % kPatchSize;
  const unsigned block = t / (kMerge * kMerge);
  const unsigned within = t % (kMerge * kMerge);
  const unsigned blocks_x = columns / kMerge;
  const unsigned pcol = (block % blocks_x) * kMerge + within % kMerge;
  const unsigned prow = (block / blocks_x) * kMerge + within / kMerge;
  const unsigned px = pcol * kPatchSize + x;
  const unsigned py = prow * kPatchSize + y;
  const float v =
      static_cast<float>(pixels[(py * width + px) * 3 + c]) / 255.0F;
  patches[i] = (v - norm.mean[c]) / norm.std[c];
}

/// y[i] += bias[i % width].
__global__ void AddBias(float* y, const float* bias, unsigned width,
                        std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count)
    y[i] += bias[i % width];
}

/// hidden[i] += y[i] + bias[i % width].
template<class In>
__global__ void AddBiasResidual(float* hidden, const In* y, const float* bias,
                                unsigned width, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count)
    hidden[i] += static_cast<float>(y[i]) + bias[i % width];
}

/// y[row] = rms(x[row]) * weight as binary16; with `full` non-null also as
/// FP32.
__global__ void RmsNormHalf(const float* x, const float* weight, Act* y,
                            float* full, unsigned width) {
  __shared__ float shared[kThreads];
  const std::size_t base = std::size_t{blockIdx.x} * width;
  float sum = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    sum += x[base + j] * x[base + j];
  const float scale = rsqrtf(BlockSum(sum, shared) / width + kEps);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float v = x[base + j] * scale * weight[j];
    y[base + j] = ToAct(v);
    if (full != nullptr)
      full[base + j] = v;
  }
}

/// One block of three waves per token and head; wave 0, 1, 2 handles Q, K,
/// V after the QKV bias. Q and K are RMS-normalized over the head with their
/// weights and rotated; V is not. Q and K are written as binary16
/// [head][padded count][64], V transposed as [head][64][padded count], the
/// layouts FusedAttention reads. `cos`/`sin` hold [position][kRopePairs];
/// `rows`/`cols` give each patch's row and column.
template<class In>
__global__ void __launch_bounds__(96)
    QkvPost(const In* qkv, const float* bias, const float* q_norm,
            const float* k_norm, const float* cos, const float* sin,
            const std::uint16_t* rows, const std::uint16_t* cols, _Float16* q,
            _Float16* k, _Float16* vt, unsigned padded) {
  __shared__ float values[3][kHeadDim];
  const unsigned token = blockIdx.x / kHeads;
  const unsigned head = blockIdx.x % kHeads;
  const unsigned part = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned offset = part * kHidden + head * kHeadDim;
  const In* in = qkv + std::size_t{token} * kQkv + offset;
  float x[2];
  float sum = 0;
#pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    const unsigned d = lane + 32 * j;
    x[j] =
        static_cast<float>(in[d]) + (bias != nullptr ? bias[offset + d] : 0.0F);
    sum += x[j] * x[j];
  }
#pragma unroll
  for (unsigned o = 16; o > 0; o /= 2)
    sum += __shfl_xor(sum, o, 32);
  if (part == 2) {
#pragma unroll
    for (unsigned j = 0; j < 2; ++j) {
      const unsigned d = lane + 32 * j;
      vt[(std::size_t{head} * kHeadDim + d) * padded + token] =
          static_cast<_Float16>(x[j]);
    }
    return;
  }
  const float scale = rsqrtf(sum / kHeadDim + kEps);
  const float* weight = part == 0 ? q_norm : k_norm;
#pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    const unsigned d = lane + 32 * j;
    values[part][d] = x[j] * scale * weight[d];
  }
  // Only this wave's values are read below.
  __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
  __builtin_amdgcn_wave_barrier();
  __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  // Lane i rotates the pair (i, i + 32).
  const unsigned i = lane;
  const unsigned axis = i / kRopePairs;  // 0: row, 1: column
  const unsigned pair = i % kRopePairs;
  const unsigned position = axis == 0 ? rows[token] : cols[token];
  const float c = cos[position * kRopePairs + pair];
  const float s = sin[position * kRopePairs + pair];
  const float a = values[part][i];
  const float b = values[part][i + 32];
  _Float16* out =
      (part == 0 ? q : k) + (std::size_t{head} * padded + token) * kHeadDim;
  out[i] = static_cast<_Float16>(a * c - b * s);
  out[i + 32] = static_cast<_Float16>(b * c + a * s);
}

__device__ __forceinline__ Float8 Wmma(Half16 a, Half16 b, Float8 c) {
  return __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(a, b, c);
}

__device__ __forceinline__ Half16 LoadHalf16(const _Float16* p) {
  union {
    Half16 h;
    uint4 u[2];
  } value;
  value.u[0] = *reinterpret_cast<const uint4*>(p);
  value.u[1] = *reinterpret_cast<const uint4*>(p + 8);
  return value.h;
}

/// Bidirectional attention with an online softmax (scale 1/8), computed
/// transposed so that each lane owns one query. A wave holds kQueryBlocks
/// blocks of 16 queries of one head and walks tiles of kKeyBlocks x 16 keys:
/// S^T = K Q^T and O^T += V^T P^T on the matrix cores (binary16 operands,
/// FP32 accumulation), each K and V fragment loaded once for all query
/// blocks. Fragment layout (wave32 v_wmma_f32_16x16x16_f16): A holds row
/// L%16 and 16 contiguous k, B column L%16 and 16 contiguous k (both halves
/// of the wave alike), and accumulator element i is row 2i + L/16, column
/// L%16. So lane L holds eight keys of query L%16, its softmax state is two
/// floats, and the other eight keys come from lane L^16. Writes token-major
/// binary16 rows.
__global__ void __launch_bounds__(32 * kAttentionWaves)
    FusedAttention(const _Float16* q, const _Float16* k, const _Float16* vt,
                   Act* out, unsigned count, unsigned padded) {
  constexpr unsigned kQb = kQueryBlocks;
  constexpr unsigned kKb = kKeyBlocks;
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned head = blockIdx.y;
  const unsigned q0 = (blockIdx.x * kAttentionWaves + wave) * 16 * kQb;
  if (q0 >= count)
    return;
  const float kScale = 0.125F;  // 1 / sqrt(64)
  const unsigned row = lane % 16;
  const unsigned half = lane / 16;
  const _Float16* qh = q + std::size_t{head} * padded * kHeadDim;
  const _Float16* kh = k + std::size_t{head} * padded * kHeadDim;
  const _Float16* vh = vt + std::size_t{head} * kHeadDim * padded;
  Half16 query[kQb][kDimSteps];
#pragma unroll
  for (unsigned j = 0; j < kQb; ++j)
#pragma unroll
    for (unsigned s = 0; s < kDimSteps; ++s)
      query[j][s] =
          LoadHalf16(qh + std::size_t{q0 + j * 16 + row} * kHeadDim + s * 16);
  Float8 acc[kQb][kDimSteps] = {};
  float m[kQb], l[kQb];
#pragma unroll
  for (unsigned j = 0; j < kQb; ++j) {
    m[j] = -INFINITY;
    l[j] = 0.0F;
  }
  for (unsigned key0 = 0; key0 < count; key0 += 16 * kKb) {
    Float8 score[kQb][kKb] = {};
#pragma unroll
    for (unsigned b = 0; b < kKb; ++b) {
#pragma unroll
      for (unsigned s = 0; s < kDimSteps; ++s) {
        const Half16 key = LoadHalf16(
            kh + std::size_t{key0 + b * 16 + row} * kHeadDim + s * 16);
#pragma unroll
        for (unsigned j = 0; j < kQb; ++j)
          score[j][b] = Wmma(key, query[j][s], score[j][b]);
      }
    }
    // Keys past `count` (padding) take no weight.
    const bool partial = key0 + 16 * kKb > count;
#pragma unroll
    for (unsigned j = 0; j < kQb; ++j) {
      float maximum = -INFINITY;
#pragma unroll
      for (unsigned b = 0; b < kKb; ++b)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          float x = score[j][b][i] * kScale;
          if (partial && key0 + b * 16 + 2 * i + half >= count)
            x = -INFINITY;
          score[j][b][i] = x;
          maximum = fmaxf(maximum, x);
        }
      maximum = fmaxf(maximum, __shfl_xor(maximum, 16, 32));
      const float next = fmaxf(m[j], maximum);
      const float alpha = __expf(m[j] - next);
      m[j] = next;
      float sum = 0.0F;
#pragma unroll
      for (unsigned b = 0; b < kKb; ++b)
#pragma unroll
        for (unsigned i = 0; i < 8; ++i) {
          const float p = __expf(score[j][b][i] - next);
          score[j][b][i] = p;
          sum += p;
        }
      sum += __shfl_xor(sum, 16, 32);
      l[j] = l[j] * alpha + sum;
#pragma unroll
      for (unsigned c = 0; c < kDimSteps; ++c)
        acc[j][c] *= alpha;
    }
#pragma unroll
    for (unsigned b = 0; b < kKb; ++b) {
      // P^T for this key block: key 2i + h comes from the lane of half h.
      Half16 probabilities[kQb];
#pragma unroll
      for (unsigned j = 0; j < kQb; ++j) {
#pragma unroll
        for (unsigned t = 0; t < 4; ++t) {
          union {
            _Float16 h[2];
            int bits;
          } mine, other;
          mine.h[0] = static_cast<_Float16>(score[j][b][2 * t]);
          mine.h[1] = static_cast<_Float16>(score[j][b][2 * t + 1]);
          other.bits = __shfl_xor(mine.bits, 16, 32);
          const auto& even = half == 0 ? mine : other;
          const auto& odd = half == 0 ? other : mine;
          probabilities[j][4 * t + 0] = even.h[0];
          probabilities[j][4 * t + 1] = odd.h[0];
          probabilities[j][4 * t + 2] = even.h[1];
          probabilities[j][4 * t + 3] = odd.h[1];
        }
      }
#pragma unroll
      for (unsigned c = 0; c < kDimSteps; ++c) {
        const Half16 value =
            LoadHalf16(vh + std::size_t{c * 16 + row} * padded + key0 + b * 16);
#pragma unroll
        for (unsigned j = 0; j < kQb; ++j)
          acc[j][c] = Wmma(value, probabilities[j], acc[j][c]);
      }
    }
  }
#pragma unroll
  for (unsigned j = 0; j < kQb; ++j) {
    const unsigned token = q0 + j * 16 + row;
    if (token >= count)
      continue;
    const float inverse = 1.0F / l[j];
    Act* o = out + std::size_t{token} * kHidden + head * kHeadDim;
#pragma unroll
    for (unsigned c = 0; c < kDimSteps; ++c)
#pragma unroll
      for (unsigned i = 0; i < 8; ++i)
        o[c * 16 + 2 * i + half] = ToAct(acc[j][c][i] * inverse);
  }
}

/// silu(min(gate, limit)) * clamp(up, -limit, limit) from fused
/// [count][gate | up] rows of width 2 * `ffn` plus optional biases, as
/// binary16 [count][ffn] rows.
template<class In>
__global__ void SwiGluClamp(const In* gate_up, const float* gate_bias,
                            const float* up_bias, Act* output, unsigned ffn,
                            float limit, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count * ffn)
    return;
  const std::size_t row = i / ffn;
  const unsigned j = i % ffn;
  float gate = static_cast<float>(gate_up[row * 2 * ffn + j]);
  float up = static_cast<float>(gate_up[row * 2 * ffn + ffn + j]);
  if (gate_bias != nullptr) {
    gate += gate_bias[j];
    up += up_bias[j];
  }
  gate = fminf(gate, limit);
  up = fminf(fmaxf(up, -limit), limit);
  // A binary16 GEMM output may be infinite: silu(-inf) is 0, not NaN.
  const float silu = gate > -80.0F ? gate / (1.0F + __expf(-gate)) : 0.0F;
  output[i] = ToAct(silu * up);
}

/// out[i] = binary16(x[i] + bias[i % width]).
__global__ void ToHalfBias(const float* x, const float* bias, Act* out,
                           unsigned width, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count)
    out[i] = ToAct(x[i] + bias[i % width]);
}

/// LayerNorm (weight, bias) of each [width] row, then exact GELU, as
/// binary16; with `full` non-null also as FP32.
__global__ void LayerNormGeluHalf(const float* x, const float* weight,
                                  const float* bias, Act* y, float* full,
                                  unsigned width) {
  __shared__ float shared[kThreads];
  const std::size_t base = std::size_t{blockIdx.x} * width;
  float sum = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads)
    sum += x[base + j];
  const float mean = BlockSum(sum, shared) / width;
  float squares = 0;
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float d = x[base + j] - mean;
    squares += d * d;
  }
  const float scale = rsqrtf(BlockSum(squares, shared) / width + kEps);
  for (unsigned j = threadIdx.x; j < width; j += kThreads) {
    const float v = (x[base + j] - mean) * scale * weight[j] + bias[j];
    const float g = 0.5F * v * (1.0F + erff(v * 0.70710678118654752F));
    y[base + j] = ToAct(g);
    if (full != nullptr)
      full[base + j] = g;
  }
}

}  // namespace

struct Encoder::Impl {
  static constexpr std::size_t kSlabAlign = 256;

  static std::size_t AlignUp(std::size_t n) noexcept {
    return (n + kSlabAlign - 1) & ~(kSlabAlign - 1);
  }

  struct Layer {
    _Float16 *qkv{nullptr}, *out{nullptr}, *gate_up{nullptr}, *down{nullptr};
    float *ln1{nullptr}, *qkv_bias{nullptr}, *q_norm{nullptr}, *k_norm{nullptr},
        *out_bias{nullptr}, *ln2{nullptr}, *gate_up_bias{nullptr},
        *down_bias{nullptr};
  };

  std::unique_ptr<core::GgufReader> reader;
  Weights weights;
  std::size_t slab_bytes{0};
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  std::unique_ptr<LtGemm> lt;
  bool lt_tuned{false};
  bool uploaded{false};
  Allocation weights_slab;
  float* patch{nullptr};
  float* patch_bias{nullptr};
  float* post_ln{nullptr};
  _Float16* merger{nullptr};
  float* merger_bias{nullptr};
  _Float16* fc{nullptr};
  float* post_norm{nullptr};
  float* post_norm_bias{nullptr};
  _Float16* gate_up{nullptr};
  _Float16* down{nullptr};
  std::vector<Layer> layers;

  static std::unique_ptr<core::GgufReader> OpenReader(
      const std::filesystem::path& path) {
    std::string error;
    auto reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    return reader;
  }

  static std::size_t ComputeSlabBytes(const Weights& W) noexcept {
    std::size_t offset = 0;
    const auto add = [&](std::size_t bytes) {
      offset = AlignUp(offset + bytes);
    };
    // Contiguous BF16 -> binary16 group (converted with one Bf16ToHalf launch).
    for (unsigned l = 0; l < kLayers; ++l) {
      const LayerTensors& T = W.layers[l];
      add(T.qkv->size_bytes);
      add(T.out->size_bytes);
      add(T.gate->size_bytes + T.up->size_bytes);
      add(T.down->size_bytes);
    }
    add(W.fc->size_bytes);
    add(W.gate->size_bytes + W.up->size_bytes);
    add(W.down->size_bytes);
    // F32 weights/biases and transposed FP16 merger.
    add(W.patch0->size_bytes);
    add(W.patch_bias->size_bytes);
    for (unsigned l = 0; l < kLayers; ++l) {
      const LayerTensors& T = W.layers[l];
      add(T.ln1->size_bytes);
      add(T.qkv_bias->size_bytes);
      add(T.q_norm->size_bytes);
      add(T.k_norm->size_bytes);
      add(T.out_bias->size_bytes);
      add(T.ln2->size_bytes);
      add(T.gate_bias->size_bytes + T.up_bias->size_bytes);
      add(T.down_bias->size_bytes);
    }
    add(W.post_ln->size_bytes);
    add(std::size_t{W.output_width} * kMerge * kMerge * kHidden *
        sizeof(_Float16));
    add(W.merger_bias->size_bytes);
    add(W.post_norm->size_bytes);
    add(W.post_norm_bias->size_bytes);
    return offset;
  }

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : reader(OpenReader(path)),
        weights(Weights::Resolve(*reader, width)),
        slab_bytes(ComputeSlabBytes(weights)) {}

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    layers.clear();
    weights_slab = {};
    lt.reset();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  void ClearPointers() {
    layers.clear();
    patch = nullptr;
    patch_bias = nullptr;
    post_ln = nullptr;
    merger = nullptr;
    merger_bias = nullptr;
    fc = nullptr;
    post_norm = nullptr;
    post_norm_bias = nullptr;
    gate_up = nullptr;
    down = nullptr;
  }

  void UnloadWeights() {
    if (!uploaded)
      return;
    if (stream != nullptr)
      Check(hipStreamSynchronize(stream));
    ClearPointers();
    weights_slab = {};
    if (lt != nullptr)
      lt->ReleaseWorkspace();
    resident_bytes.store(0);
    uploaded = false;
  }

  void UploadWeights() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    if (!lt_tuned) {
      lt = std::make_unique<LtGemm>();
      if (!lt->Tune(stream))
        lt.reset();
      lt_tuned = true;
    } else if (lt != nullptr) {
      lt->EnsureWorkspace();
    }
    const Weights& W = weights;
    Allocation slab(slab_bytes);
    char* const base = slab.As<char>();
    std::size_t offset = 0;
    const auto alloc = [&](std::size_t bytes) -> char* {
      char* ptr = base + offset;
      offset = AlignUp(offset + bytes);
      return ptr;
    };
    const auto copy_parts =
        [&](std::initializer_list<const core::GgufTensorInfo*> parts) -> char* {
      std::size_t bytes = 0;
      for (const auto* part : parts)
        bytes += part->size_bytes;
      char* dst = alloc(bytes);
      std::size_t pos = 0;
      for (const auto* part : parts) {
        Check(hipMemcpyAsync(dst + pos, part->data, part->size_bytes,
                             hipMemcpyHostToDevice, stream));
        pos += part->size_bytes;
      }
      return dst;
    };

    layers.clear();
    layers.resize(kLayers);

    // 1. Upload all BF16 linear weights contiguously and convert in one pass.
    const std::size_t bf16_begin = offset;
    for (unsigned l = 0; l < kLayers; ++l) {
      const LayerTensors& T = W.layers[l];
      Layer& L = layers[l];
      L.qkv = reinterpret_cast<_Float16*>(copy_parts({T.qkv}));
      L.out = reinterpret_cast<_Float16*>(copy_parts({T.out}));
      L.gate_up = reinterpret_cast<_Float16*>(copy_parts({T.gate, T.up}));
      L.down = reinterpret_cast<_Float16*>(copy_parts({T.down}));
    }
    fc = reinterpret_cast<_Float16*>(copy_parts({W.fc}));
    gate_up = reinterpret_cast<_Float16*>(copy_parts({W.gate, W.up}));
    down = reinterpret_cast<_Float16*>(copy_parts({W.down}));
    const std::size_t bf16_end = offset;
    const std::size_t bf16_count = (bf16_end - bf16_begin) / 2;
    Bf16ToHalf<<<Blocks(bf16_count), kThreads, 0, stream>>>(
        reinterpret_cast<std::uint16_t*>(base + bf16_begin), bf16_count);

    // 2. Patch embedding (sum of the two still-image temporal kernels),
    // F32 norms/biases, and transposed binary16 merger.
    Allocation staging(std::max(W.merger->size_bytes, W.patch1->size_bytes));
    patch = reinterpret_cast<float*>(copy_parts({W.patch0}));
    Check(hipMemcpyAsync(staging.data, W.patch1->data, W.patch1->size_bytes,
                         hipMemcpyHostToDevice, stream));
    const std::size_t patch_elems = std::size_t{kHidden} * kPatchValues;
    AddInPlace<<<Blocks(patch_elems), kThreads, 0, stream>>>(
        patch, staging.As<float>(), patch_elems);
    patch_bias = reinterpret_cast<float*>(copy_parts({W.patch_bias}));
    for (unsigned l = 0; l < kLayers; ++l) {
      const LayerTensors& T = W.layers[l];
      Layer& L = layers[l];
      L.ln1 = reinterpret_cast<float*>(copy_parts({T.ln1}));
      L.qkv_bias = reinterpret_cast<float*>(copy_parts({T.qkv_bias}));
      L.q_norm = reinterpret_cast<float*>(copy_parts({T.q_norm}));
      L.k_norm = reinterpret_cast<float*>(copy_parts({T.k_norm}));
      L.out_bias = reinterpret_cast<float*>(copy_parts({T.out_bias}));
      L.ln2 = reinterpret_cast<float*>(copy_parts({T.ln2}));
      L.gate_up_bias =
          reinterpret_cast<float*>(copy_parts({T.gate_bias, T.up_bias}));
      L.down_bias = reinterpret_cast<float*>(copy_parts({T.down_bias}));
    }
    post_ln = reinterpret_cast<float*>(copy_parts({W.post_ln}));
    const std::size_t merger_elems =
        std::size_t{W.output_width} * kMerge * kMerge * kHidden;
    merger =
        reinterpret_cast<_Float16*>(alloc(merger_elems * sizeof(_Float16)));
    Check(hipMemcpyAsync(staging.data, W.merger->data, W.merger->size_bytes,
                         hipMemcpyHostToDevice, stream));
    TransposeMergerToHalf<<<Blocks(merger_elems), kThreads, 0, stream>>>(
        staging.As<float>(), merger, W.output_width);
    merger_bias = reinterpret_cast<float*>(copy_parts({W.merger_bias}));
    post_norm = reinterpret_cast<float*>(copy_parts({W.post_norm}));
    post_norm_bias = reinterpret_cast<float*>(copy_parts({W.post_norm_bias}));

    Check(hipGetLastError());
    Check(hipStreamSynchronize(stream));
    weights_slab = std::move(slab);
    resident_bytes.store(slab_bytes +
                         (lt != nullptr ? lt->WorkspaceBytes() : 0));
    uploaded = true;
  }

  /// y[rows][out] = x[rows][in] * W[out][in]^T with binary16 inputs and
  /// FP32 accumulation; y is FP32 or binary16. With `bias`, true when the
  /// GEMM added it (in FP32, before rounding y); false leaves it to the
  /// caller.
  template<class Out>
  bool Gemm(const void* w, const Act* x, Out* y, unsigned rows, unsigned out,
            unsigned in, const float* bias = nullptr) {
    const hipDataType type = std::is_same_v<Out, float> ? HIP_R_32F : HIP_R_16F;
    if (lt != nullptr && lt->Run(w, x, y, type, bias, rows, out, in, stream)) {
      return bias != nullptr;
    }
    constexpr float alpha = 1, beta = 0;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w, HIP_R_16F, in, x, HIP_R_16F, in, &beta,
                            y, type, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
    return false;
  }
};

Encoder::Encoder(const std::filesystem::path& path, std::uint32_t width)
    : impl_(std::make_unique<Impl>(path, width)) {}
Encoder::~Encoder() = default;

std::shared_ptr<Encoder> Encoder::Open(const std::filesystem::path& target,
                                       const std::filesystem::path& sidecar,
                                       std::uint32_t width) {
  if (!sidecar.empty())
    return std::make_shared<Encoder>(sidecar, width);
  auto directory = target.parent_path();
  for (unsigned level = 0; level < 2; ++level) {
    const auto path = directory / "mmproj-BF16.gguf";
    if (std::filesystem::is_regular_file(path))
      return std::make_shared<Encoder>(path, width);
    directory = directory.parent_path();
  }
  return {};
}

const Weights& Encoder::weights() const noexcept {
  return impl_->weights;
}

const std::string& Encoder::identity() const {
  std::call_once(impl_->identity_once, [&] {
    crypto::Sha256Hasher hash;
    for (const auto& region : impl_->reader->GetMappedRegions()) {
      hash.Update({static_cast<const std::uint8_t*>(region.data), region.size});
    }
    impl_->identity = hash.FinishHex();
  });
  return impl_->identity;
}

std::size_t Encoder::ResidentBytes() const noexcept {
  return impl_->resident_bytes.load();
}

std::size_t Encoder::WeightBytes() const noexcept {
  return impl_->slab_bytes + LtGemm::kWorkspaceBytes;
}

void Encoder::Upload() {
  impl_->UploadWeights();
}

void Encoder::Unload() {
  impl_->UnloadWeights();
}

Layout Encoder::LayoutOf(std::uint32_t width, std::uint32_t height) const {
  return LayoutFor(width, height, impl_->weights.min_pixels,
                   impl_->weights.max_pixels);
}

Encoder::Embedding::~Embedding() {
  if (data_ != nullptr)
    (void)hipFree(data_);
}

std::shared_ptr<const Encoder::Embedding> Encoder::Encode(
    const core::Image& canvas, const Observer& observer,
    const CancellationCheck& is_cancelled) {
  const auto check_cancelled = [&] {
    if (is_cancelled && is_cancelled())
      throw std::runtime_error("vision encoding cancelled");
  };
  check_cancelled();
  auto& I = *impl_;
  if (canvas.width == 0 || canvas.height == 0 ||
      canvas.width % kSideMultiple != 0 || canvas.height % kSideMultiple != 0 ||
      std::uint64_t{canvas.width} * canvas.height > I.weights.max_pixels ||
      canvas.pixels.size() != std::size_t{canvas.width} * canvas.height * 3) {
    throw std::invalid_argument("vision encoder requires a prepared canvas");
  }
  I.UploadWeights();
  const auto stream = I.stream;
  const unsigned columns = canvas.width / kPatchSize;
  const unsigned patch_rows = canvas.height / kPatchSize;
  const unsigned count = columns * patch_rows;
  const unsigned rows = count / (kMerge * kMerge);
  const unsigned width = I.weights.output_width;

  // Rotary tables per position and each patch's row and column, on the host.
  const unsigned positions = std::max(columns, patch_rows);
  std::vector<float> table(std::size_t{2} * positions * kRopePairs);
  for (unsigned p = 0; p < positions; ++p) {
    for (unsigned i = 0; i < kRopePairs; ++i) {
      const double angle =
          p * std::pow(double{kRopeTheta}, -2.0 * i / (kHeadDim / 2));
      table[p * kRopePairs + i] = static_cast<float>(std::cos(angle));
      table[(positions + p) * kRopePairs + i] =
          static_cast<float>(std::sin(angle));
    }
  }
  std::vector<std::uint16_t> place(std::size_t{2} * count);
  for (unsigned t = 0; t < count; ++t) {
    const unsigned block = t / (kMerge * kMerge);
    const unsigned within = t % (kMerge * kMerge);
    const unsigned blocks_x = columns / kMerge;
    place[t] = static_cast<std::uint16_t>((block / blocks_x) * kMerge +
                                          within / kMerge);
    place[count + t] = static_cast<std::uint16_t>((block % blocks_x) * kMerge +
                                                  within % kMerge);
  }

  const unsigned padded = (count + kKeyTile - 1) / kKeyTile * kKeyTile;
  const std::size_t projector_work = std::size_t{rows} * 2 * kProjectorFfn;
  const std::size_t tower_work =
      std::size_t{count} * std::max({kGateUp, kQkv, kPatchValues});
  Allocation pixels(canvas.pixels.size());
  Allocation rope(table.size() * sizeof(float));
  Allocation placement(place.size() * sizeof(std::uint16_t));
  Allocation hidden(std::size_t{count} * kHidden * sizeof(float));
  Allocation work(std::max(projector_work, tower_work) * sizeof(float));
  Allocation normed(
      std::max(std::size_t{count} * kFfn, std::size_t{rows} * kProjectorFfn) *
      sizeof(Act));
  // Q, K and transposed V; padding stays zero.
  const std::size_t head_values = std::size_t{kHeads} * padded * kHeadDim;
  Allocation qkv(3 * head_values * sizeof(_Float16));
  Check(
      hipMemsetAsync(qkv.data, 0, 3 * head_values * sizeof(_Float16), stream));
  Allocation attention(std::size_t{count} * kHidden * sizeof(Act));
  Allocation observed(observer ? std::size_t{count} * kHidden * sizeof(float)
                               : 0);
  Check(hipMemcpyAsync(pixels.data, canvas.pixels.data(), canvas.pixels.size(),
                       hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(rope.data, table.data(), table.size() * sizeof(float),
                       hipMemcpyHostToDevice, stream));
  Check(hipMemcpyAsync(placement.data, place.data(),
                       place.size() * sizeof(std::uint16_t),
                       hipMemcpyHostToDevice, stream));
  const float* cos = rope.As<float>();
  const float* sin = cos + std::size_t{positions} * kRopePairs;
  const auto* patch_row = placement.As<std::uint16_t>();
  const auto* patch_col = patch_row + count;

  const auto observe = [&](const std::string& stage, const float* data,
                           std::size_t size) {
    if (!observer)
      return;
    std::vector<float> copy(size);
    Check(hipMemcpyAsync(copy.data(), data, size * sizeof(float),
                         hipMemcpyDeviceToHost, stream));
    Check(hipStreamSynchronize(stream));
    observer(stage, copy);
  };

  // Patch embedding in FP32, as the F32 kernels are stored.
  Normalization norm{};
  for (unsigned c = 0; c < 3; ++c) {
    norm.mean[c] = I.weights.mean[c];
    norm.std[c] = I.weights.std[c];
  }
  Patchify<<<Blocks(std::size_t{count} * kPatchValues), kThreads, 0, stream>>>(
      pixels.As<std::uint8_t>(), work.As<float>(), canvas.width, columns, count,
      norm);
  constexpr float one = 1, zero = 0;
  CheckBlas(hipblasSgemm(I.blas, HIPBLAS_OP_T, HIPBLAS_OP_N, kHidden, count,
                         kPatchValues, &one, I.patch, kPatchValues,
                         work.As<float>(), kPatchValues, &zero,
                         hidden.As<float>(), kHidden));
  AddBias<<<Blocks(std::size_t{count} * kHidden), kThreads, 0, stream>>>(
      hidden.As<float>(), I.patch_bias, kHidden, std::size_t{count} * kHidden);
  observe("patch_bias", hidden.As<float>(), std::size_t{count} * kHidden);

  auto* q = qkv.As<_Float16>();
  auto* k = q + head_values;
  auto* vt = k + head_values;
  const dim3 attention_grid(
      (padded / (16 * kQueryBlocks) + kAttentionWaves - 1) / kAttentionWaves,
      kHeads);
  const float limit = I.weights.swiglu_clamp;
  for (unsigned l = 0; l < kLayers; ++l) {
    check_cancelled();
    const Impl::Layer& L = I.layers[l];
    RmsNormHalf<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), L.ln1, normed.As<Act>(), nullptr, kHidden);
    const bool qkv_biased = I.Gemm(L.qkv, normed.As<Act>(), work.As<Narrow>(),
                                   count, kQkv, kHidden, L.qkv_bias);
    QkvPost<<<count * kHeads, 96, 0, stream>>>(
        work.As<Narrow>(), qkv_biased ? nullptr : L.qkv_bias, L.q_norm,
        L.k_norm, cos, sin, patch_row, patch_col, q, k, vt, padded);
    FusedAttention<<<attention_grid, 32 * kAttentionWaves, 0, stream>>>(
        q, k, vt, attention.As<Act>(), count, padded);
    I.Gemm(L.out, attention.As<Act>(), work.As<float>(), count, kHidden,
           kHidden);
    AddBiasResidual<<<Blocks(std::size_t{count} * kHidden), kThreads, 0,
                      stream>>>(hidden.As<float>(), work.As<float>(),
                                L.out_bias, kHidden,
                                std::size_t{count} * kHidden);
    RmsNormHalf<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), L.ln2, normed.As<Act>(), nullptr, kHidden);
    const bool gate_biased =
        I.Gemm(L.gate_up, normed.As<Act>(), work.As<Narrow>(), count, kGateUp,
               kHidden, L.gate_up_bias);
    const float* gate_bias = gate_biased ? nullptr : L.gate_up_bias;
    SwiGluClamp<<<Blocks(std::size_t{count} * kFfn), kThreads, 0, stream>>>(
        work.As<Narrow>(), gate_bias,
        gate_bias != nullptr ? gate_bias + kFfn : nullptr, normed.As<Act>(),
        kFfn, limit, count);
    I.Gemm(L.down, normed.As<Act>(), work.As<float>(), count, kHidden, kFfn);
    AddBiasResidual<<<Blocks(std::size_t{count} * kHidden), kThreads, 0,
                      stream>>>(hidden.As<float>(), work.As<float>(),
                                L.down_bias, kHidden,
                                std::size_t{count} * kHidden);
    observe("layer_out-" + std::to_string(l), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }

  // post_ln; a block's four patch rows are one merger input row.
  RmsNormHalf<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), I.post_ln, normed.As<Act>(),
      observer ? observed.As<float>() : nullptr, kHidden);
  observe("vit_out", observed.As<float>(), std::size_t{count} * kHidden);
  I.Gemm(I.merger, normed.As<Act>(), work.As<float>(), rows, width,
         kMerge * kMerge * kHidden);
  // FC on the merged rows plus the merger bias, then LayerNorm and GELU.
  auto* half_rows = attention.As<Act>();  // rows * width <= count * kHidden
  ToHalfBias<<<Blocks(std::size_t{rows} * width), kThreads, 0, stream>>>(
      work.As<float>(), I.merger_bias, half_rows, width,
      std::size_t{rows} * width);
  float* fc_out = work.As<float>() + std::size_t{rows} * width;
  I.Gemm(I.fc, half_rows, fc_out, rows, width, width);
  LayerNormGeluHalf<<<rows, kThreads, 0, stream>>>(
      fc_out, I.post_norm, I.post_norm_bias, half_rows,
      observer ? observed.As<float>() : nullptr, width);
  observe("after_fc_proj", observed.As<float>(), std::size_t{rows} * width);
  I.Gemm(I.gate_up, half_rows, work.As<float>(), rows, 2 * kProjectorFfn,
         width);
  SwiGluClamp<<<Blocks(std::size_t{rows} * kProjectorFfn), kThreads, 0,
                stream>>>(work.As<float>(), nullptr, nullptr, normed.As<Act>(),
                          kProjectorFfn, limit, rows);
  auto embedding = std::shared_ptr<Embedding>(new Embedding);
  embedding->rows_ = rows;
  embedding->width_ = width;
  Check(hip::AllocateDevice(&embedding->data_,
                            std::size_t{rows} * width * sizeof(float)));
  I.Gemm(I.down, normed.As<Act>(), embedding->data_, rows, width,
         kProjectorFfn);
  Check(hipGetLastError());
  Check(hipStreamSynchronize(stream));
  check_cancelled();
  observe("after_ffn_proj", embedding->data_, std::size_t{rows} * width);
  return embedding;
}

}  // namespace gufo::models::glm53::vision
