# Changelog

Notable user-facing changes are recorded here. Versions follow `version` in
[extension.json](extension.json).

## Unreleased

### Added

* **memory need:** the server announces the GPU memory the model will hold
  before it allocates any, so a streamed load reports about 22 GiB, not the
  137 GiB of the GGUF. It needs Gufo 80fa3189. That Gufo keeps the
  streamed-expert cache out of the need, so the announced need is right on a
  streamed load.

### Performance

Measured on streamed `UD-Q3_K_XL` with every expert cached, with identical
greedy replies ([#1](https://github.com/franzmoca/glm53-gufo-extension/pull/1),
E72 to E75 in [EXPERIMENTS.md](docs/models/glm-5.3-flash/EXPERIMENTS.md)):

* **prefill:** the k-pool scorer reads each pooled key once per 64 queries:
  +6.0% on a 53K-token prompt, +1.4% at 13K (E72).
* **decode:** the k-pool scorer keeps the query in registers: +4.7% after a
  53K-token prompt, +1.4% after 13K (E75).
* **mtp:** drafts screen a Q6_K output head too, as in `UD-Q3_K_XL`: +2.1% to
  +2.9% decode for about 151 MiB more memory. `GLM53_DRAFT_SCREEN=0` turns it
  off (E73).
* **prefill, opt-in:** `GLM53_ROUTED_PASS=1` runs a long prompt's routed
  experts once per pass: +6.1% to +6.5% for 1,216 MiB more memory (E74).

### Fixed

* **reasoning effort:** requests with no effort or `medium` render `High`, and
  `minimal` renders `Low`. All three rendered `Max`, the most expensive
  effort. To keep the old behavior, send `max`
  ([#2](https://github.com/franzmoca/glm53-gufo-extension/pull/2)).
