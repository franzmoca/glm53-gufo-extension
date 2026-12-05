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
// verifies the prefix of the drafts with the best expected rate.

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>

namespace gufo::models::glm53 {

class DraftPolicy {
public:
  static constexpr std::size_t kMaxRows = 8;  // anchor + drafts
  static constexpr std::size_t kBins = 10;

  DraftPolicy() {
    // Priors from served Bartowski IQ3_XXS: ~68 ms per decode pass growing
    // ~3% a row, ~4 ms per MTP draft step; acceptance equal to confidence.
    for (std::size_t r = 1; r <= kMaxRows; ++r)
      verify_ms_[r] = 68.0 * (1.0 + 0.03 * static_cast<double>(r - 1));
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
    const double now = static_cast<double>(k) * draft_ms_ + verify_ms_[k + 1];
    const double next_p = p * accept.back();
    const double later =
        static_cast<double>(k + 1) * draft_ms_ + verify_ms_[k + 2];
    return (tokens + next_p) * now > tokens * later;
  }

  /// The number of drafts (1..accept.size()) to verify.
  [[nodiscard]] std::size_t Width(std::span<const double> accept) const {
    const double sunk = static_cast<double>(accept.size()) * draft_ms_;
    double p = 1.0;
    double tokens = 1.0;
    std::size_t best = 1;
    double best_rate = 0.0;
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

  void ObserveDraftStep(double ms) {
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

  static std::size_t BinOf(float confidence) {
    const auto b = static_cast<std::ptrdiff_t>(confidence * kBins);
    return static_cast<std::size_t>(
        std::clamp<std::ptrdiff_t>(b, 0, kBins - 1));
  }

  double draft_ms_ = 4.0;
  std::array<double, kMaxRows + 1> verify_ms_{};
  std::array<std::array<Bin, kBins>, 2> bins_{};
};

}  // namespace gufo::models::glm53

#endif
