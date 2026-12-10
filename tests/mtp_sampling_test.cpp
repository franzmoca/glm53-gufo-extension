// Checks that sampled MTP proposals with p/q acceptance and residual
// correction emit tokens distributed as the target sampler's p, for drafts
// close to and far from the target, under several sampling configurations.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <gufo/ext/sampling.hpp>
#include <span>
#include <vector>

#include "runtime/glm53_draft_policy.hpp"
#include "runtime/glm53_mtp_sampling.hpp"

namespace {

namespace glm = gufo::models::glm53;
namespace sampling = gufo::sampling;

int g_failures = 0;

void Check(bool ok, const char* what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL: %s\n", what);
    ++g_failures;
  }
}

// Total-variation distance between the empirical emission frequencies and p.
double EmittedDistance(const std::vector<float>& target,
                       const std::vector<float>& draft,
                       const sampling::SamplingConfig& config,
                       std::size_t candidates, int trials) {
  const std::size_t vocab = target.size();
  const std::vector<sampling::TokenId> history = {0, 1, 2, 5, 5};
  sampling::SamplerState verifier(config, history);
  const auto p = verifier.Distribution(target);
  std::vector<double> counts(vocab, 0.0);
  std::uint64_t rng = 0x9e3779b97f4a7c15ULL;
  int accepted = 0;
  for (int t = 0; t < trials; ++t) {
    const glm::MtpProposal q =
        glm::SampleMtpProposal(draft, candidates, verifier, &rng);
    const glm::MtpVerification v = glm::VerifyMtpProposal(target, q, verifier);
    counts[v.token] += 1.0;
    accepted += v.accepted ? 1 : 0;
  }
  double tv = 0.0;
  for (std::size_t i = 0; i < vocab; ++i) {
    tv += std::abs(counts[i] / trials -
                   p.probability(static_cast<sampling::TokenId>(i)));
  }
  std::printf("  accept %.3f  tv %.4f\n",
              static_cast<double>(accepted) / trials, tv / 2);
  return tv / 2;
}

}  // namespace

int main() {
  constexpr std::size_t kVocab = 200;
  constexpr int kTrials = 200000;
  std::vector<float> target(kVocab);
  std::vector<float> near(kVocab);
  std::vector<float> far(kVocab);
  for (std::size_t i = 0; i < kVocab; ++i) {
    const double x = static_cast<double>(i);
    target[i] = static_cast<float>(4.0 * std::exp(-x / 6.0) + std::sin(x));
    near[i] = target[i] + static_cast<float>(0.3 * std::cos(3.0 * x));
    far[i] = static_cast<float>(4.0 * std::exp(-(kVocab - x) / 6.0));
  }
  sampling::SamplingConfig plain;
  plain.temperature = 1.0F;
  plain.seed = 1234;
  sampling::SamplingConfig filtered = plain;
  filtered.temperature = 0.8F;
  filtered.min_p = 0.05F;
  sampling::SamplingConfig topk = plain;
  topk.top_k = 20;
  topk.top_p = 0.9F;
  sampling::SamplingConfig penalized = filtered;
  penalized.repeat_penalty = 1.3F;
  penalized.presence_penalty = 0.5F;
  // Sampling noise: TV over 200 bins at 200K draws is about 0.013 or less; a
  // missing correction (emitting q, or p restricted to q) is far above 0.03.
  for (const auto* config : {&plain, &filtered, &topk, &penalized}) {
    for (const auto* draft : {&target, &near, &far}) {
      for (const std::size_t candidates : {std::size_t{8}, std::size_t{64}}) {
        Check(EmittedDistance(target, *draft, *config, candidates, kTrials) <
                  0.03,
              "emitted tokens follow the target distribution");
      }
    }
  }
  // Deterministic drafts follow the request's penalties.
  {
    std::vector<float> row(kVocab, 0.0F);
    row[7] = 5.0F;
    row[9] = 4.9F;
    sampling::SamplingConfig greedy;
    greedy.repeat_penalty = 1.5F;
    const std::vector<sampling::TokenId> none;
    const std::vector<sampling::TokenId> seven = {7};
    float confidence = 0.0F;
    Check(glm::PickMtpDraft(row, 64, sampling::SamplerState(greedy, none),
                            &confidence) == 7,
          "unpenalized draft is the argmax");
    Check(confidence > 0.3F && confidence < 0.6F, "draft confidence");
    Check(glm::PickMtpDraft(row, 64, sampling::SamplerState(greedy, seven),
                            &confidence) == 9,
          "penalized draft skips the repeated token");
  }
  // The width policy drafts deeper when drafts are likely accepted and a
  // wider verify is cheap, and stops when they are not.
  {
    glm::DraftPolicy policy;
    for (int i = 0; i < 200; ++i) {
      for (std::size_t rows = 1; rows <= 8; ++rows)
        policy.ObserveVerify(rows, 60.0 + 2.0 * static_cast<double>(rows));
      policy.ObserveDraftStep(4.0);
    }
    const std::vector<double> sure = {0.95, 0.95};
    const std::vector<double> unsure = {0.95, 0.05};
    Check(policy.Continue(sure, 4), "continue after confident drafts");
    Check(!policy.Continue(unsure, 4), "stop after an unlikely draft");
    Check(!policy.Continue(sure, 2), "stop at the cap");
    Check(policy.Width(unsure) == 1, "verify only the likely prefix");
    for (int i = 0; i < 400; ++i) {
      const std::vector<float> c = {0.95F};
      policy.ObserveOutcome(c, 0, true, false);
    }
    Check(!policy.ShouldDraft(false, 1), "skip drafting after rejections");
    Check(policy.ShouldDraft(false, 4), "probe every fourth cycle");
    Check(policy.ShouldDraft(true, 1), "sampled drafts keep their estimate");
    Check(policy.Acceptance(0.95F, false) < 0.1,
          "acceptance calibrates to outcomes");
    Check(policy.Acceptance(0.95F, true) > 0.9,
          "sampled and argmax drafts calibrate apart");
  }
  // The learned acceptance model (E49): a probability that rises with the
  // head's confidence and falls with depth.
  {
    using glm::DraftPolicy;
    const double sure =
        DraftPolicy::LearnedAcceptance(0.95F, 0.95F, 0.02F, 0.3F, 0, false);
    const double unsure =
        DraftPolicy::LearnedAcceptance(0.3F, 0.3F, 0.25F, 2.5F, 0, false);
    const double deep =
        DraftPolicy::LearnedAcceptance(0.95F, 0.95F, 0.02F, 0.3F, 3, false);
    Check(sure > 0.85 && sure < 1.0, "confident drafts are likely accepted");
    Check(unsure > 0.0 && unsure < 0.5, "unsure drafts are likely rejected");
    Check(deep < sure, "deeper drafts are accepted less");
    const double df_sure =
        DraftPolicy::LearnedDflashAcceptance(0.995F, 0.003F, 0.03F, 0, false);
    const double df_unsure =
        DraftPolicy::LearnedDflashAcceptance(0.45F, 0.30F, 1.5F, 0, false);
    const double df_deep =
        DraftPolicy::LearnedDflashAcceptance(0.75F, 0.15F, 0.8F, 2, false);
    const double df_d0 =
        DraftPolicy::LearnedDflashAcceptance(0.75F, 0.15F, 0.8F, 0, false);
    const double df_samp =
        DraftPolicy::LearnedDflashAcceptance(0.55F, 0.25F, 1.2F, 0, true);
    const double df_det =
        DraftPolicy::LearnedDflashAcceptance(0.55F, 0.25F, 1.2F, 0, false);
    Check(df_sure > 0.90 && df_sure < 1.0,
          "DFlash2 confident drafts are likely accepted");
    Check(df_unsure > 0.0 && df_unsure < 0.5,
          "DFlash2 unsure drafts are likely rejected");
    Check(df_deep < df_d0, "DFlash2 depth 0 is accepted more than deeper");
    Check(df_samp < df_det,
          "DFlash2 argmax drafts are accepted less on sampled targets");
  }
  if (g_failures != 0) {
    std::fprintf(stderr, "%d failure(s)\n", g_failures);
    return 1;
  }
  std::puts("mtp_sampling: ok");
  return 0;
}
