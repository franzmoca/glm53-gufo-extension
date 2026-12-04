#include "vision/weights.hpp"

#include <stdexcept>
#include <string>
#include <variant>
#include <vector>

namespace gufo::models::glm53::vision {

Weights Weights::Resolve(const core::GgufReader& reader,
                         std::uint32_t output_width) {
  const auto fail = [](const std::string& what) {
    throw std::invalid_argument("GLM-5.3 vision sidecar: " + what);
  };
  if (reader.GetMetadataString("general.architecture") != "clip" ||
      reader.GetMetadataString("general.type") != "mmproj" ||
      reader.GetMetadataBool("clip.has_vision_encoder") != true ||
      reader.GetMetadataString("clip.projector_type") != "glm5v") {
    fail("not a glm5v projector");
  }
  const auto expect = [&](std::string_view key, std::uint64_t value) {
    if (reader.GetMetadataUint64(key) != value)
      fail("unexpected " + std::string(key));
  };
  expect("clip.vision.projection_dim", output_width);
  expect("clip.vision.patch_size", kPatchSize);
  expect("clip.vision.embedding_length", kHidden);
  expect("clip.vision.feed_forward_length", kFfn);
  expect("clip.vision.block_count", kLayers);
  expect("clip.vision.attention.head_count", kHeads);
  expect("clip.vision.spatial_merge_size", kMerge);
  if (reader.GetMetadataFloat32("clip.vision.attention.layer_norm_epsilon") !=
      kEps) {
    fail("unexpected layer_norm_epsilon");
  }
  if (reader.GetMetadataBool("clip.use_silu") != true)
    fail("the FFN is not SwiGLU");
  Weights w;
  w.output_width = output_width;
  const auto clamp = reader.GetMetadataFloat32("clip.vision.swiglu_clamp");
  if (!clamp || !(*clamp > 0))
    fail("missing clip.vision.swiglu_clamp");
  w.swiglu_clamp = *clamp;
  for (const auto key : {"clip.vision.image_mean", "clip.vision.image_std"}) {
    const auto* value = reader.FindMetadata(key);
    const auto* array =
        value ? std::get_if<std::vector<double>>(&value->value) : nullptr;
    if (array == nullptr || array->size() != 3)
      fail("missing " + std::string(key));
    auto& out = std::string_view(key).ends_with("mean") ? w.mean : w.std;
    for (std::size_t c = 0; c < 3; ++c)
      out[c] = static_cast<float>((*array)[c]);
  }
  const auto min_pixels =
      reader.GetMetadataUint64("clip.vision.image_min_pixels");
  const auto max_pixels =
      reader.GetMetadataUint64("clip.vision.image_max_pixels");
  if (!min_pixels || !max_pixels || *min_pixels == 0 ||
      *max_pixels < *min_pixels) {
    fail("missing pixel budget");
  }
  w.min_pixels = *min_pixels;
  w.max_pixels = *max_pixels;

  const auto require = [&](const std::string& name,
                           std::vector<std::uint64_t> shape,
                           core::GgmlType type) {
    const auto* tensor = reader.FindTensor(name);
    if (tensor == nullptr || tensor->dimensions != shape ||
        tensor->type != type || tensor->data == nullptr ||
        tensor->size_bytes !=
            tensor->ElementCount() * (type == core::GgmlType::kF32 ? 4 : 2)) {
      fail("invalid tensor " + name);
    }
    return tensor;
  };
  constexpr auto kF32 = core::GgmlType::kF32;
  constexpr auto kBF16 = core::GgmlType::kBF16;
  const std::uint64_t width = output_width;
  w.patch0 = require("v.patch_embd.weight",
                     {kPatchSize, kPatchSize, 3, kHidden}, kF32);
  w.patch1 = require("v.patch_embd.weight.1",
                     {kPatchSize, kPatchSize, 3, kHidden}, kF32);
  w.patch_bias = require("v.patch_embd.bias", {kHidden}, kF32);
  for (std::uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = "v.blk." + std::to_string(l) + ".";
    auto& L = w.layers[l];
    L.ln1 = require(p + "ln1.weight", {kHidden}, kF32);
    L.qkv = require(p + "attn_qkv.weight", {kHidden, 3 * kHidden}, kBF16);
    L.qkv_bias = require(p + "attn_qkv.bias", {3 * kHidden}, kF32);
    L.q_norm = require(p + "attn_q_norm.weight", {kHeadDim}, kF32);
    L.k_norm = require(p + "attn_k_norm.weight", {kHeadDim}, kF32);
    L.out = require(p + "attn_out.weight", {kHidden, kHidden}, kBF16);
    L.out_bias = require(p + "attn_out.bias", {kHidden}, kF32);
    L.ln2 = require(p + "ln2.weight", {kHidden}, kF32);
    L.gate = require(p + "ffn_gate.weight", {kHidden, kFfn}, kBF16);
    L.gate_bias = require(p + "ffn_gate.bias", {kFfn}, kF32);
    L.up = require(p + "ffn_up.weight", {kHidden, kFfn}, kBF16);
    L.up_bias = require(p + "ffn_up.bias", {kFfn}, kF32);
    L.down = require(p + "ffn_down.weight", {kFfn, kHidden}, kBF16);
    L.down_bias = require(p + "ffn_down.bias", {kHidden}, kF32);
  }
  w.post_ln = require("v.post_ln.weight", {kHidden}, kF32);
  w.merger =
      require("mm.patch_merger.weight", {kMerge, kMerge, kHidden, width}, kF32);
  w.merger_bias = require("mm.patch_merger.bias", {width}, kF32);
  w.fc = require("mm.model.fc.weight", {width, width}, kBF16);
  w.post_norm = require("mm.post_norm.weight", {width}, kF32);
  w.post_norm_bias = require("mm.post_norm.bias", {width}, kF32);
  w.gate = require("mm.gate.weight", {width, kProjectorFfn}, kBF16);
  w.up = require("mm.up.weight", {width, kProjectorFfn}, kBF16);
  w.down = require("mm.down.weight", {kProjectorFfn, width}, kBF16);
  // Anything else (position embeddings, a pre-norm, extra biases) would
  // change the graph.
  constexpr std::uint64_t kTensors = 3 + 14 * kLayers + 9;
  if (reader.GetTensorCount() != kTensors)
    fail("unexpected tensors");
  return w;
}

}  // namespace gufo::models::glm53::vision
