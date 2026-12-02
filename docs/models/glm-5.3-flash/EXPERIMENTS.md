# GLM-5.3 Flash experiments

Accuracy is measured against `tools/oracle/fp64_ref.py` (the quantized
model's float64 forward, PLAN.md "Correctness oracle"). Any change of about
1e-5 inside the model grows to a logits KL near 0.03 through near-tied expert
choices, so ulp-level changes are judged by per-layer relative error
(`compare_dump.py`, `l_out-N`), not by end KL. Prefill speed is the decode
probe on the first 2,048 tokens of the markdown text, one chunk of 2,048,
UD-Q2_K_XL resident.

| # | Experiment | Result | Status |
|---|---|---|---|
| E1 | MMQ partial sums from quantized activations | Q5_K batched error 6.4e-3 → 2.5e-3 on real data | retained |
| E2 | Prefill kernels: grid bound, tiled attention, tiled small GEMM, FP16 dense and routed | 139 → 373 tok/s; end KL 0.0255 → 0.0194 | retained |
| E3 | Chunked (WY) KDA on SIMD lanes | state within 2e-7 of the scan, 24.7 vs 19.1 ms | kept unused |
| E4 | WMMA FP16 prefill: MLA, 64-token KDA, k-pool scorer, fused mHC post-norm | 2K 373 → 489, 8K 306 → 470, 16K 456 tok/s; KL 0.0194 → 0.0179 | retained |
| E5 | Resident serving, MTP (blk.45) + KDA rollback + prompt lookup, HIP-graphed decode & decode kernel tuning | AR `pp2048` 506.5 / `tg128` 15.6 tok/s; MTP `tg128` 35.7 tok/s | retained |

## E1: MMQ partial sums from quantized activations

Chunked prefill had twice the token-by-token error at layer 0 (3.0e-2 against
1.5e-2 relative, vs FP64). Switching one weight type at a time to the vector
kernel isolated Q5_K. On layer 0's real `attn_q` and its inputs
(`glm53_matmul_probe`), MMQ's error was 6.4e-3 against mmvq's 2.4e-3. A
float64 emulation of both kernels' roundings reproduced both numbers and
showed the cause: MMQ subtracts the min/offset term with the sum of the
unquantized activations while the scaled term uses the quantized ones, so
their rounding no longer cancels; FP16 scale products are harmless. The
quantizer now stores `d * sum(q)` for the DS4 and D2S6 layouts (as mmvq
effectively does): 2.46e-3 on the same data. Upstream llama.cpp master
(`18264f8ee`) has the same code. Random test activations did not show the
effect, so the check is the real-data probe.

## E2: prefill kernels

Each step kept decode logits byte-identical (the n = 1 paths are unchanged)
and was checked per layer against FP64 on 256 tokens and end to end on 2,820.

| Step | 2,048 tokens | Accuracy |
|---|---|---|
| Chunked forward through MMQ (chunk 256) | 139 tok/s | = token by token |
| Routed grid bounded by the real expert buckets (+ tile width) | 176 tok/s (chunk 2,048) | row bound byte-identical; tile width 2e-5 at layer 3 |
| MLA attention: one block per query over 64 heads | 234 tok/s | layer 3 unchanged |
| Tiled GEMM for the F32 router and rank-128 Q8_0 projections | 274 tok/s | layers 0-3 within 1% |
| FP16 matrix-core dense projections (ds41 `dense_f16`) | 291 tok/s | layer 0 1.5e-2 → 1.0e-3 |
| FP16 routed experts (ds41 `routed_f16`, device plan) | 370 tok/s | layer 3 5.5e-3 → 1.6e-3 |

End to end on 2,820 tokens: KL 0.0194, top-1 92.7% (positions past 2,051:
0.0174, 91.8%), against 0.0255 / 92.0% for MMQ prefill and 0.0253 / 92.1% for
token-by-token decode.

## E3: chunked KDA on SIMD lanes

`glm53_kda_chunk` runs the KDA recurrence in the WY form, 16 tokens per chunk:
the unit-lower-triangular correction system is inverted once per chunk and
shared by the state rows, which split over four blocks per head. Against
`glm53_kda_scan` it agrees to 1-2e-7 (state) and 3e-7 (outputs), including
partial chunks and decays near the -5 bound (`tests/kda_chunk_test.cpp`, the
PLAN's 1e-5 gate). It is slower: 24.7 ms against the scan's 19.1 ms for
64 heads x 2,048 tokens (`GLM53_KDA_BENCH=1`). A phase ablation found no
dominant phase (each 2-6 ms, fixed overhead 1.2 ms): the kernel is latency
bound at one 50 KB workgroup per CU. Prefill keeps the scan; the kernel is the
base for a matrix-core version with 64-token chunks.

## E4: WMMA FP16 prefill (MLA, 64-token KDA, k-pool scorer, fused mHC)

Four prefill optimizations ported/adapted from kyojin (MIT license) onto
`gfx1151` FP16 wave32 matrix cores, keeping all `n = 1` decode paths
untouched (decode logits byte-identical):

1. **WMMA MLA attention (`glm53_mla_attn_wmma`)**: 16 waves (512 threads) per
   query over all 64 heads and 512-dim no-RoPE latent, reading an FP16 copy of
   the latent cache (`mla_cache_f16_`). Microbenchmark (`n = 2048`, 2,048
   cells): 209.9 → 32.1 ms (6.5× faster), relative error 2.2–2.8e-4 vs FP32
   (`tests/mla_wmma_test.cpp`). 8K prefill: 306 → 419 tok/s.
2. **WMMA 64-token chunked KDA (`glm53_kda_wmma`)**: two-stage HIP kernel
   (4×16 block inversion + fused state recurrence keeping the 128×128 FP32
   state in registers, 8 waves per head). Microbenchmark (64 heads × 2,048
   tokens): 19.2 → 8.7 ms (2.2× faster than scan), state/output relative error
   2.1–4.1e-4 across partial chunks and extreme decay (`tests/kda_chunk_test.cpp`).
   8K prefill: 419 → 446 tok/s.
3. **WMMA k-pool scorer (`KpoolScoresWmmaKernel`)** + **fused mHC post-norm
   (`glm53_hc_post_norm`)**: heads (32) as the WMMA M dimension over 16 pools
   per wave (512 pools per block), plus fusing `hc_post` with the next layer's
   unit-weight RMSNorm. 8K prefill: 446 → 470 tok/s.

End-to-end prefill speeds (`glm53_decode_probe`, chunk 2,048, UD-Q2_K_XL
resident):
- 2,048 tokens: **489.4 tok/s** (4.18 s, up from 373 tok/s)
- 8,192 tokens: **470.3 tok/s** (17.42 s, up from 306 tok/s)
- 16,384 tokens: **455.7 tok/s** (35.95 s)

FP64 oracle gate on 2,820 markdown tokens (`compare_dump.py --split 2051`):
- All 2,820 positions: mean KL **0.0179**, top-1 **93.0%** (vs E2's 0.0194 / 92.7%)
- Positions < 2,051: mean KL **0.0184**, top-1 **93.6%**
- Positions >= 2,051 (sparse): mean KL **0.0165**, top-1 **91.5%**

## E5: resident serving, MTP speculation and decode optimization

1. **P3 serving (`runner.cpp`, `continuation_adapter.cpp`, `provider.cpp`)**:
   - Registered `glm53` `HipTextModelRunner` with component cache continuation
     (11 MLA layers' latent + indexer rows as append-row components, 34 KDA
     recurrent + conv states + logits + metadata as private state; derived FP16
     MLA shadow and pooled indexer keys rebuilt on restore).
   - Shared `DecoderScratch` across serial sessions (reducing per-session GPU
     memory at 8K context from ~4 GB to ~520 MB so multi-session serving fits
     alongside the 101.2 GiB resident weights).
   - Fixed `stable_prefix_bytes` in `chat_template.cpp` so cancelled turns
     retain their cached prefix.
   - Functional suites green: `conversation`, `reasoning-budget`, `text-cancel`,
     `thinking-tool-cancel`, `legacy-tool-cancel`, `cache-persist`,
     `disk-spacing`, and all five `-disk` persistence suites.
2. **P4 MTP speculation (`blk.45`)**:
   - Implemented `DraftMtp`, `VerifyTokens` (with per-token KDA + conv snapshot
     kernels `glm53_kda_scan_snap` / `glm53_conv_snap` and `Keep` rollback),
     and `gufo::speculative::PromptLookup`.
   - Routed small verify batches (`n <= 8`) through `mmvq` / `MlaAttnKernel` /
     `KpoolScoresKernel` instead of 64-column WMMA tiles.
3. **P7 decode optimization**:
   - Single-launch HIP graph capture for `n == 1` decode using device-side
     `*d_pos` MLA/indexer kernels (`glm53_mla_cache_write_pos`,
     `glm53_kpool_scores_pos`, `glm53_kpool_select_pos`).
   - Removed duplicate `glm53_moe_combine` when taps are disabled, fused
     `hc_post_norm` in decode, vectorized 1-block-per-row FP32 matvec
     (`MatvecF32WideKernel`), parallelized `MoeRouteKernel`, and upgraded
     `MlaAttnKernel` to 512 threads with `float4` loads.
   - `gufo bench -p 2048 -n 128 -d 0` (`UD-Q2_K_XL` resident):
     - AR (`--speculative off`): `pp2048` **506.5 tok/s**, `tg128` **15.63 tok/s** (up from 13.87 tok/s)
     - MTP (`--speculative mtp`, 2 drafts): `pp2048` **453.5 tok/s**, `tg128` **35.74 tok/s** (2.29× AR)

## E6: FP32-activation decode GEMVs and split-K WMMA MLA decode

1. **Dense & routed-expert decode GEMVs (`glm53_gemv.hip.cpp`, `glm53_expert_gemv.hip.cpp`, `glm53_gemv_tasks.hpp`)**:
   - Ported `ds41-gufo-extension`'s `gfx1151` FP32-activation GEMVs for `n <= 8`
     (`Q8_0`, `Q4_K`, `Q5_K`, `Q6_K` dense + paired Q/K + fused dense/shared
     SwiGLU; `Q2_K`, `Q4_K`, `IQ2_XS`, `IQ3_XXS` routed experts with fused
     gate+up+SwiGLU and device-planned grouped verify).
   - Eliminates `quantize_q8_1` overhead in decode and verify while keeping
     FP32 activation precision (`t128` vs FP64 oracle: `n = 1` mean KL **0.0416**,
     `pos0` KL **1e-6**; `n = 3` mean KL **0.0416**, `pos0` KL **1e-6**, vs
     prefill `wmma_long` mean KL **0.0398**, `pos0` KL **4.4e-5**).
   - `gufo bench -p 2048 -n 128 -d 0` after GEMVs: AR `tg128` **15.63 → 17.19 tok/s**,
     MTP `tg128` **35.74 → 41.48 tok/s**.
2. **Split-K WMMA FP16 MLA decode (`glm53_mla_attn_wmma_splitk` in `glm53_mla_wmma.hip.cpp`)**:
   - Splits each decode/verify query's attended cells across 16 workgroups
     (all 64 heads together, reading the FP16 latent cache once instead of
     128× in FP32) followed by a 64-block log-sum-exp combine.
   - Unit test (`tests/mla_wmma_test.cpp`): `rel = 2.6e-4`, `max_abs = 6.4e-6`
     at `n = 1` and `n = 3` (2,051 cells) vs FP32 reference.
   - `gufo bench -p 2048 -n 128 -d 0` after split-K MLA:
     - AR (`--speculative none`): `pp2048` **503.8 tok/s**, `tg128` **19.09 tok/s** (+37.6% over 13.87 baseline)
     - MTP (`--speculative mtp`, 2 drafts): `pp2048` **451.9 tok/s**, `tg128` **55.34 tok/s** (2.90× AR)
