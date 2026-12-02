#ifndef GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_
#define GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_

// Single-sequence, one-token-per-step forward of the GLM-5.3 Flash trunk
// over resident weights. MLA layers attend the k-pool indexer's selection:
// the top indexer_top_k / kpool complete pools and the incomplete last one.

#include <hip/hip_runtime_api.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "runtime/glm53_model.hpp"

namespace gufo::models::glm53 {

class Decoder {
public:
  /// Called with a device pointer to `count` floats after each named step;
  /// `layer` is -1 outside the trunk layers. The stream is synchronized.
  using Tap = std::function<void(const char* name, int layer,
                                 const float* device, std::size_t count)>;

  ~Decoder();
  Decoder(const Decoder&) = delete;
  Decoder& operator=(const Decoder&) = delete;

  static std::unique_ptr<Decoder> Create(const Model& model,
                                         std::uint32_t max_context,
                                         std::string* error);

  /// Runs `token` at the next position; the logits stay on the device.
  bool Step(std::int32_t token, std::string* error);
  /// Copies the last step's logits (n_vocab floats).
  bool Logits(std::vector<float>* out, std::string* error) const;

  void set_tap(Tap tap) { tap_ = std::move(tap); }
  [[nodiscard]] std::uint32_t position() const noexcept { return pos_; }

private:
  explicit Decoder(const Model& model) : model_(model) {}

  float* Alloc(std::size_t floats);
  bool Matvec(const DeviceTensor& w, const float* x, float* y);
  bool HcPre(const DeviceTensor& fn, const DeviceTensor& scale,
             const DeviceTensor& base, const DeviceTensor& norm, int il,
             const char* pre_name, const char* norm_name);
  bool Kda(const LayerWeights& L, std::uint32_t slot, int il);
  bool Mla(const LayerWeights& L, std::uint32_t slot, int il);
  bool Indexer(const LayerWeights& L, std::uint32_t slot, int il);
  bool Ffn(const LayerWeights& L, int il);
  void Emit(const char* name, int layer, const float* p, std::size_t n);

  const Model& model_;
  hipStream_t stream_ = nullptr;
  std::uint32_t max_context_ = 0;
  std::uint32_t pos_ = 0;
  Tap tap_;
  bool failed_ = false;
  std::vector<void*> owned_;

  // Per-layer state: KDA layers own conv windows and the recurrent state,
  // MLA layers a latent cache.
  std::vector<std::uint32_t> slot_;
  std::vector<float*> conv_state_;  // [3 (q, k, v)][3][d_inner]
  std::vector<float*> kda_state_;   // [heads][128][128]
  std::vector<float*> mla_cache_;   // [max_context][kv_lora_rank]
  // k-pool indexer per MLA layer: normalized keys and gate logits per token,
  // pooled keys per complete pool.
  std::vector<float*> idx_keys_;    // [max_context][indexer_head_dim]
  std::vector<float*> idx_gates_;   // [max_context][indexer_head_dim]
  std::vector<float*> idx_pooled_;  // [max_context / kpool][indexer_head_dim]

  // Scratch
  float *x_ = nullptr, *h_ = nullptr, *flat_ = nullptr, *mixes_ = nullptr;
  float *pre_ = nullptr, *post_ = nullptr, *comb_ = nullptr;
  float *cur_ = nullptr, *xn_ = nullptr, *out_ = nullptr;
  float *q_ = nullptr, *k_ = nullptr, *v_ = nullptr;
  float *qc_ = nullptr, *kc_ = nullptr, *vc_ = nullptr;
  float *lr_ = nullptr, *f_ = nullptr, *g_ = nullptr, *g2_ = nullptr;
  float *beta_ = nullptr, *o_ = nullptr, *gated_ = nullptr;
  float *qa_ = nullptr, *qabs_ = nullptr, *kv_ = nullptr, *scores_ = nullptr;
  float *lat_ = nullptr, *vout_ = nullptr;
  float *ik_ = nullptr, *iq_ = nullptr, *iw_ = nullptr, *pool_scores_ = nullptr;
  std::int32_t* cells_ = nullptr;
  std::uint32_t* n_cells_ = nullptr;
  std::uint32_t max_cells_ = 0;
  float *router_ = nullptr, *weights_ = nullptr;
  std::int32_t* ids_ = nullptr;
  float *gate_ = nullptr, *up_ = nullptr, *act_ = nullptr, *y_ = nullptr;
  float *shared_ = nullptr, *mean_ = nullptr, *logits_ = nullptr;
  std::vector<float> embed_host_;
};

}  // namespace gufo::models::glm53

#endif  // GLM53FLASH_RUNTIME_GLM53_DECODE_HPP_
