#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <gufo/ext/experimental/managed_alloc.hpp>
#include <gufo/ext/gguf_reader.hpp>
#include <gufo/ext/sha256.hpp>
#include <mutex>
#include <stdexcept>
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

constexpr unsigned kThreads = 256;
constexpr unsigned kQkv = 3 * kHidden;
constexpr unsigned kGateUp = 2 * kFfn;
/// Rotary pairs per axis: dims [0, 16) rotate by row, [16, 32) by column,
/// each as the pair (i, i + 32).
constexpr unsigned kRopePairs = kHeadDim / 4;
constexpr unsigned kDimSteps = kHeadDim / 16;
constexpr unsigned kAttentionWaves = 4;
/// Keys per softmax update; key sequences are padded to whole tiles.
constexpr unsigned kKeyTile = 64;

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
__global__ void AddBiasResidual(float* hidden, const float* y,
                                const float* bias, unsigned width,
                                std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i < count)
    hidden[i] += y[i] + bias[i % width];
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
__global__ void __launch_bounds__(96)
    QkvPost(const float* qkv, const float* bias, const float* q_norm,
            const float* k_norm, const float* cos, const float* sin,
            const std::uint16_t* rows, const std::uint16_t* cols, _Float16* q,
            _Float16* k, _Float16* vt, unsigned padded) {
  __shared__ float values[3][kHeadDim];
  const unsigned token = blockIdx.x / kHeads;
  const unsigned head = blockIdx.x % kHeads;
  const unsigned part = threadIdx.x / 32;
  const unsigned lane = threadIdx.x % 32;
  const unsigned offset = part * kHidden + head * kHeadDim;
  const float* in = qkv + std::size_t{token} * kQkv + offset;
  float x[2];
  float sum = 0;
#pragma unroll
  for (unsigned j = 0; j < 2; ++j) {
    const unsigned d = lane + 32 * j;
    x[j] = in[d] + bias[offset + d];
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

/// Bidirectional attention with an online softmax (scale 1/8). Each wave
/// owns 16 queries of one head and walks 64-key tiles (four 16-key WMMA
/// blocks per softmax update): binary16 Q K^T on the matrix cores, FP32
/// softmax state, binary16 probabilities times V accumulated in FP32.
/// Fragment layout (wave32 v_wmma_f32_16x16x16_f16): A holds row L%16 and 16
/// contiguous k, B column L%16 and 16 contiguous k, and accumulator element
/// i is row 2i + L/16, column L%16. Writes token-major binary16 rows.
__global__ void __launch_bounds__(32 * kAttentionWaves)
    FusedAttention(const _Float16* q, const _Float16* k, const _Float16* vt,
                   Act* out, unsigned count, unsigned padded) {
  // Per-wave probability tiles: waves never exchange data.
  __shared__ __align__(16) _Float16 p_lds[kAttentionWaves][16][kKeyTile + 8];
  const unsigned lane = threadIdx.x % 32;
  const unsigned wave = threadIdx.x / 32;
  const unsigned head = blockIdx.y;
  const unsigned q0 = (blockIdx.x * kAttentionWaves + wave) * 16;
  if (q0 >= count)
    return;
  const float kScale = 0.125F;  // 1 / sqrt(64)
  const unsigned row = lane % 16;
  const unsigned half = lane / 16;
  const _Float16* qh = q + std::size_t{head} * padded * kHeadDim;
  const _Float16* kh = k + std::size_t{head} * padded * kHeadDim;
  const _Float16* vh = vt + std::size_t{head} * kHeadDim * padded;
  Half16 query[kDimSteps];
#pragma unroll
  for (unsigned s = 0; s < kDimSteps; ++s)
    query[s] = LoadHalf16(qh + std::size_t{q0 + row} * kHeadDim + s * 16);
  Float8 acc[kDimSteps] = {};
  float m[8], l[8];
#pragma unroll
  for (unsigned i = 0; i < 8; ++i) {
    m[i] = -INFINITY;
    l[i] = 0.0F;
  }
  constexpr unsigned kBlocks = kKeyTile / 16;
  for (unsigned key0 = 0; key0 < count; key0 += kKeyTile) {
    Float8 score[kBlocks] = {};
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
#pragma unroll
      for (unsigned s = 0; s < kDimSteps; ++s) {
        score[b] =
            Wmma(query[s],
                 LoadHalf16(kh + std::size_t{key0 + b * 16 + row} * kHeadDim +
                            s * 16),
                 score[b]);
      }
    }
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      float x[kBlocks];
      float maximum = -INFINITY;
#pragma unroll
      for (unsigned b = 0; b < kBlocks; ++b) {
        x[b] = key0 + b * 16 + row < count ? score[b][i] * kScale : -INFINITY;
        maximum = fmaxf(maximum, x[b]);
      }
#pragma unroll
      for (unsigned offset = 8; offset > 0; offset /= 2)
        maximum = fmaxf(maximum, __shfl_xor(maximum, offset, 32));
      const float next = fmaxf(m[i], maximum);
      const float alpha = __expf(m[i] - next);
      float sum = 0.0F;
#pragma unroll
      for (unsigned b = 0; b < kBlocks; ++b) {
        const float p = __expf(x[b] - next);
        sum += p;
        p_lds[wave][2 * i + half][b * 16 + row] = static_cast<_Float16>(p);
      }
#pragma unroll
      for (unsigned offset = 8; offset > 0; offset /= 2)
        sum += __shfl_xor(sum, offset, 32);
      l[i] = l[i] * alpha + sum;
      m[i] = next;
#pragma unroll
      for (unsigned c = 0; c < kDimSteps; ++c)
        acc[c][i] *= alpha;
    }
    // A wave's LDS accesses complete in order; the barriers only keep the
    // compiler from moving them across the exchange.
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
#pragma unroll
    for (unsigned b = 0; b < kBlocks; ++b) {
      const Half16 probabilities = LoadHalf16(&p_lds[wave][row][b * 16]);
#pragma unroll
      for (unsigned c = 0; c < kDimSteps; ++c) {
        acc[c] = Wmma(
            probabilities,
            LoadHalf16(vh + std::size_t{c * 16 + row} * padded + key0 + b * 16),
            acc[c]);
      }
    }
    __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
    __builtin_amdgcn_wave_barrier();
    __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
  }
#pragma unroll
  for (unsigned c = 0; c < kDimSteps; ++c) {
    const unsigned d = c * 16 + row;
#pragma unroll
    for (unsigned i = 0; i < 8; ++i) {
      const unsigned token = q0 + 2 * i + half;
      if (token < count)
        out[std::size_t{token} * kHidden + head * kHeadDim + d] =
            ToAct(acc[c][i] / l[i]);
    }
  }
}

/// silu(min(gate, limit)) * clamp(up, -limit, limit) from fused
/// [count][gate | up] rows of width 2 * `ffn` plus optional biases, as
/// binary16 [count][ffn] rows.
__global__ void SwiGluClamp(const float* gate_up, const float* gate_bias,
                            const float* up_bias, Act* output, unsigned ffn,
                            float limit, std::size_t count) {
  const std::size_t i = std::size_t{blockIdx.x} * blockDim.x + threadIdx.x;
  if (i >= count * ffn)
    return;
  const std::size_t row = i / ffn;
  const unsigned j = i % ffn;
  float gate = gate_up[row * 2 * ffn + j];
  float up = gate_up[row * 2 * ffn + ffn + j];
  if (gate_bias != nullptr) {
    gate += gate_bias[j];
    up += up_bias[j];
  }
  gate = fminf(gate, limit);
  up = fminf(fmaxf(up, -limit), limit);
  output[i] = ToAct(gate / (1.0F + __expf(-gate)) * up);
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
  struct Layer {
    Allocation qkv, out, gate_up, down;
    Allocation ln1, qkv_bias, q_norm, k_norm, out_bias, ln2, gate_up_bias,
        down_bias;
  };

  std::unique_ptr<core::GgufReader> reader;
  Weights weights;
  std::string identity;
  std::once_flag identity_once;
  std::atomic<std::size_t> resident_bytes{0};
  hipStream_t stream{nullptr};
  hipblasHandle_t blas{nullptr};
  bool uploaded{false};
  std::size_t uploaded_bytes{0};
  Allocation patch, patch_bias, post_ln, merger, merger_bias, fc, post_norm,
      post_norm_bias, gate_up, down;
  std::vector<Layer> layers;

  static std::unique_ptr<core::GgufReader> OpenReader(
      const std::filesystem::path& path) {
    std::string error;
    auto reader = core::GgufReader::OpenFile(path, &error);
    if (!reader)
      throw std::invalid_argument(error);
    return reader;
  }

  Impl(const std::filesystem::path& path, std::uint32_t width)
      : reader(OpenReader(path)), weights(Weights::Resolve(*reader, width)) {}

  ~Impl() {
    if (stream != nullptr)
      (void)hipStreamSynchronize(stream);
    layers.clear();
    if (blas != nullptr)
      (void)hipblasDestroy(blas);
    if (stream != nullptr)
      (void)hipStreamDestroy(stream);
  }

  /// Host bytes to a new device buffer (synchronously: `bytes` may die).
  Allocation UploadBytes(const void* data, std::size_t bytes) {
    Allocation buffer(bytes);
    Check(hipMemcpyAsync(buffer.data, data, bytes, hipMemcpyHostToDevice,
                         stream));
    Check(hipStreamSynchronize(stream));
    uploaded_bytes += bytes;
    return buffer;
  }

  Allocation Upload(std::initializer_list<const core::GgufTensorInfo*> parts) {
    std::size_t bytes = 0;
    for (const auto* part : parts)
      bytes += part->size_bytes;
    Allocation buffer(bytes);
    std::size_t offset = 0;
    for (const auto* part : parts) {
      Check(hipMemcpyAsync(static_cast<char*>(buffer.data) + offset, part->data,
                           part->size_bytes, hipMemcpyHostToDevice, stream));
      offset += part->size_bytes;
    }
    uploaded_bytes += bytes;
    return buffer;
  }

  /// BF16 GEMM weights, uploaded back to back and converted to binary16.
  Allocation UploadHalf(
      std::initializer_list<const core::GgufTensorInfo*> parts) {
    std::size_t bytes = 0;
    for (const auto* part : parts)
      bytes += part->size_bytes;
    Allocation buffer = Upload(parts);
    const std::size_t count = bytes / 2;
    Bf16ToHalf<<<Blocks(count), kThreads, 0, stream>>>(
        static_cast<std::uint16_t*>(buffer.data), count);
    return buffer;
  }

  void UploadWeights() {
    if (uploaded)
      return;
    if (stream == nullptr)
      Check(hipStreamCreateWithFlags(&stream, hipStreamNonBlocking));
    if (blas == nullptr)
      CheckBlas(hipblasCreate(&blas));
    CheckBlas(hipblasSetStream(blas, stream));
    uploaded_bytes = 0;
    const Weights& W = weights;
    // The two frames of a still image see the same pixels: one kernel.
    {
      std::vector<float> sum(std::size_t{kHidden} * kPatchValues);
      const auto* a = static_cast<const float*>(W.patch0->data);
      const auto* b = static_cast<const float*>(W.patch1->data);
      for (std::size_t i = 0; i < sum.size(); ++i)
        sum[i] = a[i] + b[i];
      patch = UploadBytes(sum.data(), sum.size() * sizeof(float));
    }
    patch_bias = Upload({W.patch_bias});
    layers.clear();
    layers.resize(kLayers);
    for (unsigned l = 0; l < kLayers; ++l) {
      const LayerTensors& T = W.layers[l];
      Layer& L = layers[l];
      L.qkv = UploadHalf({T.qkv});
      L.out = UploadHalf({T.out});
      L.gate_up = UploadHalf({T.gate, T.up});
      L.down = UploadHalf({T.down});
      L.ln1 = Upload({T.ln1});
      L.qkv_bias = Upload({T.qkv_bias});
      L.q_norm = Upload({T.q_norm});
      L.k_norm = Upload({T.k_norm});
      L.out_bias = Upload({T.out_bias});
      L.ln2 = Upload({T.ln2});
      L.gate_up_bias = Upload({T.gate_bias, T.up_bias});
      L.down_bias = Upload({T.down_bias});
    }
    post_ln = Upload({W.post_ln});
    // The merger [o][c][dy][dx] as a GEMM over a block's four patches,
    // [o][(dy * 2 + dx) * 1024 + c], in binary16.
    {
      const std::size_t width = W.output_width;
      constexpr std::size_t kIn = kMerge * kMerge * kHidden;
      std::vector<_Float16> half(width * kIn);
      const auto* m = static_cast<const float*>(W.merger->data);
      for (std::size_t o = 0; o < width; ++o)
        for (std::size_t c = 0; c < kHidden; ++c)
          for (std::size_t p = 0; p < kMerge * kMerge; ++p) {
            const float v = m[(o * kHidden + c) * kMerge * kMerge + p];
            half[o * kIn + p * kHidden + c] =
                static_cast<_Float16>(std::clamp(v, -65504.0F, 65504.0F));
          }
      merger = UploadBytes(half.data(), half.size() * sizeof(_Float16));
    }
    merger_bias = Upload({W.merger_bias});
    fc = UploadHalf({W.fc});
    post_norm = Upload({W.post_norm});
    post_norm_bias = Upload({W.post_norm_bias});
    gate_up = UploadHalf({W.gate, W.up});
    down = UploadHalf({W.down});
    Check(hipStreamSynchronize(stream));
    resident_bytes.store(uploaded_bytes);
    uploaded = true;
  }

  /// y[rows][out] = x[rows][in] * W[out][in]^T with binary16 inputs.
  void Gemm(const Allocation& w, const Act* x, float* y, unsigned rows,
            unsigned out, unsigned in) {
    constexpr float alpha = 1, beta = 0;
    CheckBlas(hipblasGemmEx(blas, HIPBLAS_OP_T, HIPBLAS_OP_N, out, rows, in,
                            &alpha, w.data, HIP_R_16F, in, x, HIP_R_16F, in,
                            &beta, y, HIP_R_32F, out, HIPBLAS_COMPUTE_32F,
                            HIPBLAS_GEMM_DEFAULT));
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

void Encoder::Upload() {
  impl_->UploadWeights();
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
                         kPatchValues, &one, I.patch.As<float>(), kPatchValues,
                         work.As<float>(), kPatchValues, &zero,
                         hidden.As<float>(), kHidden));
  AddBias<<<Blocks(std::size_t{count} * kHidden), kThreads, 0, stream>>>(
      hidden.As<float>(), I.patch_bias.As<float>(), kHidden,
      std::size_t{count} * kHidden);
  observe("patch_bias", hidden.As<float>(), std::size_t{count} * kHidden);

  auto* q = qkv.As<_Float16>();
  auto* k = q + head_values;
  auto* vt = k + head_values;
  const dim3 attention_grid(
      (padded / 16 + kAttentionWaves - 1) / kAttentionWaves, kHeads);
  const float limit = I.weights.swiglu_clamp;
  for (unsigned l = 0; l < kLayers; ++l) {
    check_cancelled();
    const Impl::Layer& L = I.layers[l];
    RmsNormHalf<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), L.ln1.As<float>(), normed.As<Act>(), nullptr,
        kHidden);
    I.Gemm(L.qkv, normed.As<Act>(), work.As<float>(), count, kQkv, kHidden);
    QkvPost<<<count * kHeads, 96, 0, stream>>>(
        work.As<float>(), L.qkv_bias.As<float>(), L.q_norm.As<float>(),
        L.k_norm.As<float>(), cos, sin, patch_row, patch_col, q, k, vt, padded);
    FusedAttention<<<attention_grid, 32 * kAttentionWaves, 0, stream>>>(
        q, k, vt, attention.As<Act>(), count, padded);
    I.Gemm(L.out, attention.As<Act>(), work.As<float>(), count, kHidden,
           kHidden);
    AddBiasResidual<<<Blocks(std::size_t{count} * kHidden), kThreads, 0,
                      stream>>>(hidden.As<float>(), work.As<float>(),
                                L.out_bias.As<float>(), kHidden,
                                std::size_t{count} * kHidden);
    RmsNormHalf<<<count, kThreads, 0, stream>>>(
        hidden.As<float>(), L.ln2.As<float>(), normed.As<Act>(), nullptr,
        kHidden);
    I.Gemm(L.gate_up, normed.As<Act>(), work.As<float>(), count, kGateUp,
           kHidden);
    const float* gate_bias = L.gate_up_bias.As<float>();
    SwiGluClamp<<<Blocks(std::size_t{count} * kFfn), kThreads, 0, stream>>>(
        work.As<float>(), gate_bias, gate_bias + kFfn, normed.As<Act>(), kFfn,
        limit, count);
    I.Gemm(L.down, normed.As<Act>(), work.As<float>(), count, kHidden, kFfn);
    AddBiasResidual<<<Blocks(std::size_t{count} * kHidden), kThreads, 0,
                      stream>>>(hidden.As<float>(), work.As<float>(),
                                L.down_bias.As<float>(), kHidden,
                                std::size_t{count} * kHidden);
    observe("layer_out-" + std::to_string(l), hidden.As<float>(),
            std::size_t{count} * kHidden);
  }

  // post_ln; a block's four patch rows are one merger input row.
  RmsNormHalf<<<count, kThreads, 0, stream>>>(
      hidden.As<float>(), I.post_ln.As<float>(), normed.As<Act>(),
      observer ? observed.As<float>() : nullptr, kHidden);
  observe("vit_out", observed.As<float>(), std::size_t{count} * kHidden);
  I.Gemm(I.merger, normed.As<Act>(), work.As<float>(), rows, width,
         kMerge * kMerge * kHidden);
  // FC on the merged rows plus the merger bias, then LayerNorm and GELU.
  auto* half_rows = attention.As<Act>();  // rows * width <= count * kHidden
  ToHalfBias<<<Blocks(std::size_t{rows} * width), kThreads, 0, stream>>>(
      work.As<float>(), I.merger_bias.As<float>(), half_rows, width,
      std::size_t{rows} * width);
  float* fc_out = work.As<float>() + std::size_t{rows} * width;
  I.Gemm(I.fc, half_rows, fc_out, rows, width, width);
  LayerNormGeluHalf<<<rows, kThreads, 0, stream>>>(
      fc_out, I.post_norm.As<float>(), I.post_norm_bias.As<float>(), half_rows,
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
