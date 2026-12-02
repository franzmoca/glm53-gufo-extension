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


## E7: Prefill FP16 activation pipeline, fused KDA decode, IQ4_XS/Q6_K expert GEMVs and MTP overhead removal

Kernel traces (`rocprofv3`) on `UD-Q2_K_XL` plus a survey of sibling Gufo
extensions (`ds41`, `hy4`, `gemma4`, `ling32`) identified four concrete bottlenecks:

1. **Prefill `DenseF16` alignment & FP16 activation pipeline (`glm53_dense_f16.hip.cpp`, `glm53_decode.cpp`)**:
   - Relaxed `dense_f16_kernel` to any `M > 0` (bounds-checked row load/store),
     routing `hc_attn_fn`/`hc_ffn_fn` (`M = 24`) and KDA/indexer Q8_0 matrices
     (`M = 32..128`) onto `dense_f16_kernel<Q8>` instead of `mul_mat_q` +
     `quantize_mmq_q8_1` (previously 210 ms / 5.1% of `pp2048`).
   - Wired `glm53_dense_f16_pair` and `GLM53_DENSE_X_HALF` for multi-consumer
     `xn_` and `lr_` projections in KDA, MLA, and dense/shared FFN.
2. **Expert GEMVs (`IQ4_XS`, `Q6_K`) & batched small matvec (`glm53_expert_gemv.hip.cpp`, `glm53_ops.hip.cpp`)**:
   - Added `Format<23>` (`IQ4_XS`) and `Format<14>` (`Q6_K`) to `glm53_expert_gemv`
     (removing the `mul_mat_vec_q_moe<23>` fallback on `UD-Q2_K_XL` and preparing
     for `UD-Q3_K_XL` streamed down experts).
   - Replaced per-token `MatvecSmallKernel` with `MatvecF32WideBatchKernel` /
     `MatvecSmallBatchKernel` (`n <= 16`) that read `W` once across all tokens
     in a verify batch (previously 77.2 ms / 5.1% of MTP).
3. **Fused KDA decode/verify & single-launch rollback (`glm53_ops.hip.cpp`)**:
   - Fused Q/K/V depthwise conv1d + SiLU + optional verify snapshots into one
     `glm53_conv_qkv` launch with `float4` weight loads.
   - Fused `KdaPrep` + register-resident 128x128 recurrence (with coalesced
     `float4` warp-transpose stores `WriteKdaStateCoalesced` from `ling32`) +
     per-head RMSNorm*sigmoid into one `glm53_kda_fused_decode` launch (cutting
     6 launches -> 2 per KDA layer).
   - Replaced 136 `hipMemcpyAsync` rollback calls in `Keep()` with one
     `glm53_kda_rollback` launch.
4. **MTP drafting & MLA split-K tuning (`glm53_ops.hip.cpp`, `glm53_decode.cpp`)**:
   - Added 2-stage GPU `glm53_draft_argmax` (eliminating 619 KB D2H logits copy
     and CPU scan on every draft step).
   - Skipped redundant step-0 `RunMtp` in `Keep()` when `DraftMtp` already
     populated `pos_ - 1` for the same anchor token.
   - Tuned `glm53_mla_attn_wmma_splitk` from 16 -> 10 splits.

- **FP64 oracle (`t128.txt`)**:
  - `chunk=1` (AR decode): mean KL **0.00034** (down 120x from `0.0416`), median **0.00001**, top-1 **99.2%**.
  - `chunk=128` (prefill): mean KL **0.03773** (was `0.0398`).
  - `chunk=3` (verify): mean KL **0.03911** (was `0.0416`).
  - Greedy continuation with fused KDA + HIP graph is byte-identical to `GLM53_NO_GRAPH=1`.
- **Release `./result/bin/gufo bench -p 2048 -n 128 -d 0` (`nix build`)**:
  - AR (`--speculative none`): `pp2048` **515.6 tok/s** (+11.3% over 463.1), `tg128` **19.22 tok/s**.
  - MTP (`--speculative mtp`, 2 drafts): `pp2048` **454.8 tok/s** (+13.5% over 400.7), `tg128` **56.90 tok/s** (dev build up to 58.79 tok/s; ~3.0x AR).


## E8: Routed FP16 IQ4_XS + paired IQ3_XXS + coalesced LDS stores, Q3_K expert GEMV, and n==1 side-stream shared expert

1. **Prefill routed FP16 (`glm53_routed_f16.hip.cpp`, `glm53_routed_f16.h`)**:
   - Added `Format<23>` (`IQ4_XS`) and enabled paired `Format<18>` (`IQ3_XXS`),
     removing the remaining `mul_mat_q<18>`/`<23>` fallbacks and
     `BoundRoutedGrid()` host syncs on `UD-Q2_K_XL` (and preparing `UD-Q3_K_XL`).
   - Replaced scattered 4-byte stores in `routed_f16_kernel` with coalesced
     128-bit `float4` / 64-bit `half4` stores transposed through the idle `act`
     LDS buffer.
   - FP64 oracle (`t128.txt`, `chunk=128`): mean KL dropped **0.03773 → 0.02876**,
     top-1 agree **85.2% → 89.1%**.
2. **Decode & verify (`glm53_expert_gemv.hip.cpp`, `glm53_decode.cpp`)**:
   - Added `Format<11>` (`Q3_K`) to `glm53_expert_gemv` (removing `mmvq<11>` in
     `blk.45` MTP).
   - Overlapped shared expert (`ffn_gate_shexp`+`up_shexp`+`down_shexp`) on a
     non-blocking `side_stream_` for `n == 1` AR decode (+2.7% AR: `18.93` →
     `19.44 tok/s`, byte-identical logits). Gated to `n == 1` only because
     `n > 1` `split_gemv_kernel` shares `SplitScratch` and saturates all 40 CUs
     (overlapping `n > 1` regressed MTP `57.6` → `49.8 tok/s`).
   - Re-enabled `n == 1` HIP graph capture when `mtp_enabled_` is set.
3. **Real-prompt served corpus (`./result/bin/gufo serve llm`, greedy, 192 tok, `--think off`)**:
   - Exact greedy match between AR, MTP-2, and MTP-3 on all 4 prompts.
   - AR decode: **19.46–19.90 tok/s**; MTP-2: **25.91–32.28 tok/s** (1.33×–1.63×,
     mean ~29.5 tok/s = **1.50×** AR); MTP-3 (`min_p=0.5`): up to **33.05 tok/s** (1.66×).
   - Served markdown prefill: **459.1 tok/s** (2,796 tok), **454.8 tok/s** (13,196 tok).


## E9: End-to-end FP16 prefill pipeline (MLA, KDA, FFN, HcPreNorm), routed kPair revert, and factored KDA intra-chunk

1. **Reverted LDS transpose on `routed_f16` `kPair` only (`glm53_routed_f16.hip.cpp`)**:
   - Kept coalesced `float4` LDS stores on `!kPair` down projections (`405 ms`)
     while reverting `kPair` (`IQ2_XS` gate+up) back to direct stores, recovering
     **−158 ms** (`910 ms → 752 ms`).
2. **Direct FP16 activation pipeline across MLA, KDA, FFN, and mHC (`glm53_ops.hip.cpp`, `glm53_decode.cpp`)**:
   - Added `glm53_hc_pre_norm_half` (fuses `HcPre` + `RmsNorm` + `x_half_`
     output, also cutting 90 launches/tok in AR decode).
   - Added `glm53_kda_out_half` and `glm53_swiglu_half` so `attn_output`,
     `ffn_down`, and `ffn_down_shexp` receive `GLM53_DENSE_X_HALF` directly.
   - Chained `GLM53_DENSE_OUT_HALF` → `GLM53_DENSE_X_HALF` across MLA
     (`attn_q_b → attn_k_b` and `attn_v_b → attn_output`) with zero extra
     conversion passes.
3. **Factored diagonal `exp2` + parallel 4-block inverse in `KdaIntraWmmaKernel` (`glm53_kda_wmma.hip.cpp`)**:
   - Factored `exp2(g_i - g_j) = exp2(g_i - g_mid) * exp2(g_mid - g_j)` across
     two 64-dim halves (16× fewer `exp2f` calls, pure FMA dot products, zero
     extra LDS) and parallelized all 4 diagonal forward substitutions across 64
     threads (`321 ms → 302 ms`, `glm53flash.kda_chunk` passes).
4. **Negative result tested & reverted**: `Q8NarrowMKernel<24>` (scalar `int8`
   loads for `hc_fn`) took `404 ms` vs `dense_f16_kernel<Q8>`'s `158 ms` and
   was removed.

- **FP64 oracle (`t128.txt`, `chunk=128`)**: mean KL **0.03232**, top-1 **89.1%**.
- **Timings (quiet host, `UD-Q2_K_XL`)**:
  - `gufo bench` AR: `pp2048` **549.0 tok/s** (520.4 immediately post-build), `tg128` **19.60 tok/s**; MTP `tg128` **58.13 tok/s**.
  - `glm53_decode_probe` real markdown: `t2048` **540.2 tok/s** (was 489.4), `t8k` **511.1 tok/s** at `chunk=2048` / **521.4 tok/s** at `chunk=4096` (was 470.3).
