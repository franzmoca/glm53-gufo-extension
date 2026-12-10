#ifndef GLM53FLASH_RUNTIME_GLM53_DRAFT_POLICY_HPP_
#define GLM53FLASH_RUNTIME_GLM53_DRAFT_POLICY_HPP_

// MTP draft length from measured costs (after ds41 E18/E87/E139). The policy
// holds the wall time of one MTP draft step and of a verify pass of each
// width (a fixed table, so that seeded sampled replies replay; learned online
// only for experiments), and learns per session the acceptance rate of
// drafts by their confidence
// (argmax drafts: the MTP head's top probability; sampled drafts: q of the
// drawn token). After each draft step it drafts another token only while
// that raises the expected tokens per millisecond of the whole cycle, and it
// verifies the prefix of the drafts with the best expected rate. A block
// drafter (DFlash2) pays one pass for all its drafts: UseBlockDraft makes
// that a fixed cost of the cycle and the drafts themselves free, so width is
// priced by the verify pass alone.

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::models::glm53 {

class DraftPolicy {
public:
  static constexpr std::size_t kMaxRows = 8;  // anchor + drafts
  static constexpr std::size_t kBins = 10;

  DraftPolicy() {
    // Served Bartowski IQ3_XXS with streamed experts and tails
    // (median ms, E39): every verify row routes to its own experts, so
    // width costs ~15 ms a row. Acceptance starts equal to confidence.
    verify_ms_ = {0.0, 69.2, 87.6, 103.3, 117.9, 134.2, 149.6, 165.0, 187.4};
    for (auto& mode : bins_) {
      for (std::size_t b = 0; b < kBins; ++b) {
        mode[b] = {(static_cast<double>(b) + 0.5) / kBins * kPrior, kPrior};
      }
    }
  }

  /// Calibrated probability that a draft with this confidence is accepted,
  /// given that the drafts before it were.
  [[nodiscard]] double Acceptance(float confidence, bool sampled) const {
    const Bin& b = bins_[sampled ? 1 : 0][BinOf(confidence)];
    return b.accepted / b.weight;
  }

  /// Acceptance from a logistic model of the draft's features (E49), fitted
  /// offline on served Bartowski IQ3_XXS traces (`GLM53_ACCEPT_TRACE`) of a corpus
  /// disjoint from the evaluation one: the drawn token's confidence, the
  /// head's top two probabilities and entropy over its candidates, and the
  /// draft's depth in the cycle. Unlike the confidence bins it sees depth
  /// (deeper drafts of equal confidence are accepted less) and, for sampled
  /// drafts, the head's own certainty rather than q of the draw.
  [[nodiscard]] static double LearnedAcceptance(float confidence, float p1,
                                                float p2, float entropy,
                                                std::size_t depth,
                                                bool sampled) {
    static constexpr std::array<std::array<double, 6>, 2> kWeights = {{
        {0.156, 0.435, 0.435, 0.220, -0.151, -1.080},
        {0.160, 0.069, 1.029, 0.514, 0.295, -1.188},
    }};
    const auto logit = [](double p) {
      p = std::clamp(p, 1e-4, 1.0 - 1e-4);
      return std::log(p / (1.0 - p));
    };
    const auto& w = kWeights[sampled ? 1 : 0];
    const double z =
        w[0] + w[1] * logit(confidence) + w[2] * logit(p1) +
        w[3] * logit(static_cast<double>(p2) + 1e-4) + w[4] * entropy +
        w[5] * static_cast<double>(std::min<std::size_t>(depth, 4)) / 4.0;
    return 1.0 / (1.0 + std::exp(-z));
  }

  /// DFlash2 acceptance from a logistic model of the selector's top-16
  /// softmax features (`p1`, `p2`, `entropy`) and draft depth (`0..6`), fitted
  /// on 7-draft served Bartowski IQ3_XXS traces of a disjoint corpus. Handles
  /// DFlash2's selector overconfidence below 0.99 and depth-0 advantage, for
  /// both deterministic and sampled targets.
  [[nodiscard]] static double LearnedDflashAcceptance(float p1, float p2,
                                                      float entropy,
                                                      std::size_t depth,
                                                      bool sampled_target) {
    static constexpr std::array<std::array<double, 6>, 2> kWeights = {{
        {-0.783, 0.953, 0.382, 0.284, -0.099, 0.475},
        {-0.603, 0.922, 0.360, -0.178, 0.318, 0.317},
    }};
    const auto logit = [](double p) {
      p = std::clamp(p, 1e-4, 1.0 - 1e-4);
      return std::log(p / (1.0 - p));
    };
    const auto& w = kWeights[sampled_target ? 1 : 0];
    const double z =
        w[0] + w[1] * logit(p1) + w[2] * logit(static_cast<double>(p2) + 1e-4) +
        w[3] * entropy +
        w[4] * static_cast<double>(std::min<std::size_t>(depth, 6)) / 6.0 +
        w[5] * (depth == 0 ? 1.0 : 0.0);
    return 1.0 / (1.0 + std::exp(-z));
  }

  /// Called after drafting `accept.size()` tokens whose calibrated
  /// acceptances are `accept`: whether to draft one more (up to `cap`).
  [[nodiscard]] bool Continue(std::span<const double> accept,
                              std::size_t cap) const {
    const std::size_t k = accept.size();
    if (k >= cap || k + 2 > kMaxRows)
      return false;
    double p = 1.0;
    double tokens = 1.0;
    for (const double a : accept) {
      p *= a;
      tokens += p;
    }
    const double now =
        fixed_ms_ + static_cast<double>(k) * draft_ms_ + verify_ms_[k + 1];
    const double next_p = p * accept.back();
    const double later =
        fixed_ms_ + static_cast<double>(k + 1) * draft_ms_ + verify_ms_[k + 2];
    return (tokens + next_p) * now > tokens * later;
  }

  /// Whether to draft at all this cycle: while one draft's expected tokens
  /// per millisecond, at the recent first-draft acceptance, beat a plain
  /// step's. Every kProbe-th cycle drafts anyway to keep that estimate
  /// current; `cycle` counts the session's decode steps, so the choice
  /// depends on the reply alone, never on timing.
  [[nodiscard]] bool ShouldDraft(bool sampled, std::uint64_t cycle) const {
    const double a = first_accept_[sampled ? 1 : 0];
    return (1.0 + a) * verify_ms_[1] >= fixed_ms_ + draft_ms_ + verify_ms_[2] ||
           cycle % kProbe == 0;
  }

  /// The number of drafts (0..accept.size()) to verify; 0 runs a plain step.
  /// With `allow_zero` unset, at least one.
  [[nodiscard]] std::size_t Width(std::span<const double> accept,
                                  bool allow_zero = false) const {
    const double sunk =
        fixed_ms_ + static_cast<double>(accept.size()) * draft_ms_;
    double p = 1.0;
    double tokens = 1.0;
    std::size_t best = 0;
    double best_rate = allow_zero ? 1.0 / (sunk + verify_ms_[1]) : 0.0;
    for (std::size_t w = 1; w <= accept.size() && w + 1 <= kMaxRows; ++w) {
      p *= accept[w - 1];
      tokens += p;
      const double rate = tokens / (sunk + verify_ms_[w + 1]);
      if (rate > best_rate) {
        best_rate = rate;
        best = w;
      }
    }
    return best;
  }

  /// Replaces the cost table: one draft step, then verify passes of 1, 2,
  /// ... rows (missing widths extend the last step).
  void SetCosts(double draft_ms, std::span<const double> verify_ms) {
    if (draft_ms > 0)
      draft_ms_ = draft_ms;
    for (std::size_t r = 1; r <= kMaxRows && r <= verify_ms.size(); ++r)
      verify_ms_[r] = verify_ms[r - 1];
    for (std::size_t r = verify_ms.size() + 1;
         r <= kMaxRows && verify_ms.size() >= 2; ++r)
      verify_ms_[r] =
          verify_ms_[r - 1] + (verify_ms_[r - 1] - verify_ms_[r - 2]);
  }

  /// Prices drafting as one pass of `block_ms` per cycle, whatever its
  /// number of drafts.
  void UseBlockDraft(double block_ms) {
    block_ = true;
    fixed_ms_ = block_ms;
    draft_ms_ = 0.0;
  }
  [[nodiscard]] bool block() const noexcept { return block_; }

  /// One draft step's wall time, or a whole block pass's.
  void ObserveDraftStep(double ms) {
    if (block_) {
      fixed_ms_ += kCostRate * (ms - fixed_ms_);
      return;
    }
    draft_ms_ += kCostRate * (ms - draft_ms_);
  }

  void ObserveVerify(std::size_t rows, double ms) {
    if (rows == 0 || rows > kMaxRows)
      return;
    verify_ms_[rows] += kCostRate * (ms - verify_ms_[rows]);
    // Keep the cost non-decreasing in width: a wider pass reads at least
    // the same weights.
    for (std::size_t r = rows + 1; r <= kMaxRows; ++r)
      verify_ms_[r] = std::max(verify_ms_[r], verify_ms_[r - 1]);
    for (std::size_t r = rows; r > 1; --r)
      verify_ms_[r - 1] = std::min(verify_ms_[r - 1], verify_ms_[r]);
  }

  /// Verified drafts' confidences; the first `accepted` were accepted and,
  /// when `rejected` is set, the next one was rejected.
  void ObserveOutcome(std::span<const float> confidence, std::size_t accepted,
                      bool rejected, bool sampled) {
    auto& mode = bins_[sampled ? 1 : 0];
    const std::size_t seen =
        std::min(confidence.size(), accepted + (rejected ? 1 : 0));
    if (seen != 0) {
      double& first = first_accept_[sampled ? 1 : 0];
      first += kFirstRate * ((accepted != 0 ? 1.0 : 0.0) - first);
    }
    for (std::size_t i = 0; i < seen; ++i) {
      Bin& b = mode[BinOf(confidence[i])];
      b.accepted = b.accepted * kDecay + (i < accepted ? 1.0 : 0.0);
      b.weight = b.weight * kDecay + 1.0;
    }
  }

  [[nodiscard]] double draft_ms() const noexcept { return draft_ms_; }
  [[nodiscard]] double verify_ms(std::size_t rows) const {
    return verify_ms_[rows];
  }

private:
  struct Bin {
    double accepted;
    double weight;
  };
  static constexpr double kPrior = 4.0;  // pseudo-observations per bin
  static constexpr double kDecay = 0.995;
  static constexpr double kCostRate = 0.05;
  static constexpr double kFirstRate = 0.1;
  static constexpr std::uint64_t kProbe = 4;

  static std::size_t BinOf(float confidence) {
    const auto b = static_cast<std::ptrdiff_t>(confidence * kBins);
    return static_cast<std::size_t>(
        std::clamp<std::ptrdiff_t>(b, 0, kBins - 1));
  }

  double draft_ms_ = 5.4;
  double fixed_ms_ = 0.0;  // per cycle (a block drafter's pass)
  bool block_ = false;
  std::array<double, kMaxRows + 1> verify_ms_{};
  std::array<std::array<Bin, kBins>, 2> bins_{};
  std::array<double, 2> first_accept_{0.6, 0.6};
};

}  // namespace gufo::models::glm53

#endif
