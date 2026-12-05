#ifndef GLM53FLASH_RUNTIME_GLM53_MTP_SAMPLING_HPP_
#define GLM53FLASH_RUNTIME_GLM53_MTP_SAMPLING_HPP_

// Sampled MTP proposals with p/q acceptance and residual correction, after
// Gufo's Qwen3.8 Flash-Next mtp_sampling.hpp (MIT, see LICENSES/gufo.txt).
// The proposal q is the request's sampling transform over the MTP head's top
// candidates; the target p is the full-row distribution AR would draw from.
// Accepting with probability min(1, p/q) and drawing rejections from
// max(p - q, 0) keeps every emitted token distributed exactly as p.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <gufo/ext/sampling.hpp>
#include <numeric>
#include <span>
#include <stdexcept>

namespace gufo::models::glm53 {

inline constexpr std::size_t kMtpCandidates = 64;

struct MtpProposal {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> probabilities{};
  std::size_t size{0};
  sampling::TokenId token{0};
  float probability{0.0F};
};

/// The `count` largest finite logits, largest first.
struct MtpCandidates {
  std::array<sampling::TokenId, kMtpCandidates> ids{};
  std::array<float, kMtpCandidates> values{};
  std::size_t size{0};
};

inline MtpCandidates TopMtpCandidates(std::span<const float> logits,
                                      std::size_t count) {
  count = std::min({count, kMtpCandidates, logits.size()});
  if (count == 0)
    throw std::invalid_argument("invalid MTP candidate count");
  // Running top-count over the row: a min-heap of (value, id).
  std::array<std::pair<float, sampling::TokenId>, kMtpCandidates> heap{};
  std::size_t used = 0;
  const auto greater = [](const auto& a, const auto& b) {
    return a.first > b.first || (a.first == b.first && a.second < b.second);
  };
  for (std::size_t i = 0; i < logits.size(); ++i) {
    const float v = logits[i];
    if (!std::isfinite(v))
      continue;
    if (used < count) {
      heap[used++] = {v, static_cast<sampling::TokenId>(i)};
      std::push_heap(heap.begin(), heap.begin() + used, greater);
    } else if (v > heap[0].first) {
      std::pop_heap(heap.begin(), heap.begin() + used, greater);
      heap[used - 1] = {v, static_cast<sampling::TokenId>(i)};
      std::push_heap(heap.begin(), heap.begin() + used, greater);
    }
  }
  if (used == 0)
    throw std::invalid_argument("MTP logits are not finite");
  std::sort_heap(heap.begin(), heap.begin() + used, greater);
  MtpCandidates out;
  out.size = used;
  for (std::size_t i = 0; i < used; ++i) {
    out.values[i] = heap[i].first;
    out.ids[i] = heap[i].second;
  }
  return out;
}

/// A deterministic request's choice among the MTP candidates (penalties,
/// top_k 1), with the raw softmax probability of that choice over the
/// candidates as its confidence.
inline sampling::TokenId PickMtpDraft(const MtpCandidates& c,
                                      const sampling::SamplerState& sampler,
                                      float* confidence) {
  const auto distribution = sampler.Distribution(
      std::span(c.values).first(c.size), std::span(c.ids).first(c.size));
  const sampling::TokenId index = distribution.best_token();
  double total = 0.0;
  for (std::size_t i = 0; i < c.size; ++i)
    total += std::exp(static_cast<double>(c.values[i] - c.values[0]));
  *confidence = static_cast<float>(
      std::exp(static_cast<double>(c.values[index] - c.values[0])) / total);
  return c.ids[index];
}

inline sampling::TokenId PickMtpDraft(std::span<const float> logits,
                                      std::size_t count,
                                      const sampling::SamplerState& sampler,
                                      float* confidence) {
  return PickMtpDraft(TopMtpCandidates(logits, count), sampler, confidence);
}

/// The `count` largest of `n` (id, logit) candidates in any order, largest
/// first, as TopMtpCandidates would select them from the full row.
inline MtpCandidates SortMtpCandidates(const std::int32_t* ids,
                                       const float* logits, std::size_t n,
                                       std::size_t count) {
  std::array<std::size_t, 256> order{};
  n = std::min(n, order.size());
  std::iota(order.begin(), order.begin() + n, std::size_t{0});
  const auto before = [&](std::size_t a, std::size_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && ids[a] < ids[b]);
  };
  count = std::min({count, kMtpCandidates, n});
  std::partial_sort(order.begin(), order.begin() + count, order.begin() + n,
                    before);
  MtpCandidates out;
  for (std::size_t i = 0; i < count; ++i) {
    if (!std::isfinite(logits[order[i]]))
      break;
    out.ids[out.size] = static_cast<sampling::TokenId>(ids[order[i]]);
    out.values[out.size] = logits[order[i]];
    ++out.size;
  }
  if (out.size == 0)
    throw std::invalid_argument("MTP candidates are not finite");
  return out;
}

/// Draws a proposal from the sampler's transform of the `count` largest
/// logits. Integer masses summing to 2^24 make the exported F32 q sum to
/// exactly one and equal the distribution the draw used.
inline MtpProposal SampleMtpProposal(const MtpCandidates& c,
                                     const sampling::SamplerState& sampler,
                                     std::uint64_t* rng) {
  const std::size_t used = c.size;
  const auto& ids = c.ids;
  const auto& values = c.values;
  const auto distribution = sampler.Distribution(std::span(values).first(used),
                                                 std::span(ids).first(used));
  constexpr std::uint32_t units = 1U << 24;
  std::array<std::uint32_t, kMtpCandidates> mass{};
  MtpProposal proposal;
  proposal.size = distribution.entries().size();
  std::uint32_t total = 0;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    const auto& entry = distribution.entries()[i];
    proposal.ids[i] = ids[entry.token];
    mass[i] = static_cast<std::uint32_t>(std::floor(entry.value * units));
    total += mass[i];
  }
  mass[0] += units - total;
  const auto draw = static_cast<std::uint32_t>(sampling::Uniform(rng) * units);
  std::uint32_t cumulative = 0;
  bool selected = false;
  for (std::size_t i = 0; i < proposal.size; ++i) {
    proposal.probabilities[i] = static_cast<float>(mass[i]) / units;
    cumulative += mass[i];
    if (!selected && draw < cumulative) {
      proposal.token = proposal.ids[i];
      proposal.probability = proposal.probabilities[i];
      selected = true;
    }
  }
  if (!selected)
    throw std::logic_error("MTP proposal draw selected nothing");
  return proposal;
}

inline MtpProposal SampleMtpProposal(std::span<const float> logits,
                                     std::size_t count,
                                     const sampling::SamplerState& sampler,
                                     std::uint64_t* rng) {
  return SampleMtpProposal(TopMtpCandidates(logits, count), sampler, rng);
}

struct MtpVerification {
  sampling::TokenId token;
  bool accepted;
};

/// Accepts the proposal with probability min(1, p/q), else draws from the
/// residual max(p - q, 0). Neither accepts the token into the sampler.
inline MtpVerification VerifyMtpProposal(std::span<const float> logits,
                                         const MtpProposal& proposal,
                                         sampling::SamplerState& sampler) {
  if (proposal.size == 0 || proposal.probability <= 0)
    throw std::invalid_argument("invalid MTP proposal");
  const auto target = sampler.Distribution(logits);
  if (sampler.Uniform() * proposal.probability <
      target.probability(proposal.token))
    return {proposal.token, true};
  return {target.SampleResidual(
              std::span(proposal.ids).first(proposal.size),
              std::span(proposal.probabilities).first(proposal.size),
              sampler.mutable_rng_state()),
          false};
}

}  // namespace gufo::models::glm53

#endif
