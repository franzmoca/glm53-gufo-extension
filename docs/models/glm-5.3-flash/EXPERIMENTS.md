# GLM-5.3 Flash experiments

Accuracy is measured against `tools/oracle/fp64_ref.py` (the quantized
model's float64 forward, MODEL.md "Correctness reference"). Any change of about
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
| E10 | Streamed experts (`--stream-experts`) through Gufo's expert store; routed FP16 Q6_K down and IQ4_XS gate/up | Q2 streamed logits byte-identical to resident; `UD-Q3_K_XL` smoke `tg128` 14.2 AR / 43.0 MTP tok/s | retained |
| E11 | Cache seed from public imatrix expert counts (Unsloth, AesSedai) | no better than an unranked seed on our text (82.3% hits unranked, 78.4–82.0% seeded) | no built-in ranking; histogram file support kept |
| E12 | Verify rows bit-identical to decode: IQ4_XS gate/up fixed-order sums; tap-free probe logits | Q3 chunk 3 == chunk 1 bitwise, AR == MTP; Q2 AR KL vs FP64 0.00614 → 0.00604 | retained |
| E13 | Fused KDA decode against the unfused chain, against FP64 | rounding noise, not a defect: 512 tokens mean KL 0.00668 fused, 0.00762 unfused | fused kept |
| E14 | Router-predicted expert prefetch (streamed `UD-Q3_K_XL`, 48 GiB cache) | 512-token prefill +11%, 2,048-token batches neutral, decode -5%; found nondeterministic k-pool cell order past 2,048 tokens | prompt batches predict, decode and verify do not; cell order fixed |
| E15 | Expert tails on a second NVMe (`UD-Q3_K_XL`, 48 GiB cache) | prefill +60-87%, decode +28-35%, logits identical | kept; pack a tails file wherever a second drive exists |
| E16 | Streamed decode with tails: decode-batch prediction, cached experts computed during reads | prediction +3.9%, hit/miss split +4.5%, logits identical; eviction tuning <1 point against Belady's 11 | both kept; eviction parameters unchanged |
| E17 | Streamed prompt passes: 8,192 tokens in 2,048-token slices, KDA/MLA workspace overlay, `use_cap` 16; MTP drafts | server prefill +37% on 14,700 tokens, decode unchanged after short prompts and -5% after long ones; 2 drafts best | kept |
| E18 | Shared expert on the side stream after routing, for decode and verify batches | served streamed decode 17.09 -> 17.68 tok/s (+3.5%), probe decode +2.5%, results unchanged | kept |
| E19 | IQ4_XS routed down GEMV pairs rows | kernel 180 -> 171 us, streamed decode 11.69 -> 11.83 tok/s, results unchanged | kept |
| E20 | Sliced passes predict each block from its first slice's routes | server prefill on 14,700 tokens 361.4 -> 369.5 tok/s, decode after it 16.89 -> 16.80 | kept |
| E21 | KDA low-rank projections of prompt batches on the side stream | prefill streamed 366.9 -> 373.6 tok/s, resident 495.5 -> 501.0, results unchanged | kept |
| E22 | `Policy::use_cap` 256 | server decode after a 14,700-token prompt 16.76 -> 18.17 tok/s (+8.4%), prefill 369.4 -> 363.1, short prompts unchanged | kept |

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
MODEL.md's 1e-5 gate). It is slower: 24.7 ms against the scan's 19.1 ms for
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


## E10: Streamed experts (`UD-Q3_K_XL`), routed FP16 Q6_K and IQ4_XS pairs

1. **Expert store (`runtime/glm53_model.cpp`, `runtime/glm53_decode.cpp`)**:
   - `LoadOptions::stream_experts` leaves the trunk's routed experts
     (`blk.3`–`blk.44`, 42 layers × 288) out of the upload and declares them
     to `<gufo/ext/experimental/expert_stream.hpp>`: three pieces per expert
     (gate, up, down) at their offsets in the shard files, table width 288,
     256-byte read margin (the FP16 routed kernel reads whole words past a
     210-byte Q6_K block). The MTP layer's experts (3.2 GiB) stay resident.
   - `Decoder::Ffn` calls `Store::Prepare` after `glm53_moe_route` and passes
     the per-piece tables to the expert GEMVs (single and grouped) and the
     routed FP16 kernel. MMQ fallbacks take no tables and fail on a streamed
     layer instead of reading a null base. The n == 1 HIP graph is off while
     streaming (Prepare runs on the host between layers).
   - Runner: `--stream-experts`, `--expert-cache-bytes`, and a
     `TextRunnerExpertCacheClaim` (2 GiB headroom, one full-context
     checkpoint as the prompt cache's share per session), so Gufo sizes the
     cache after the sessions. `GLM53_EXPERT_TRACE` writes a routing trace.
     `glm53_decode_probe --stream-experts [--expert-cache-bytes N]`.
2. **Routed FP16 kernel (`glm53_routed_f16.hip.cpp`)**: `Format<14>` (Q6_K)
   for down projections (`blk.11`, `blk.12`, `blk.44` of `UD-Q3_K_XL`), and
   IQ4_XS as a gate/up pair (`blk.11`), which fell back to MMQ before.
   Every `UD-Q3_K_XL` trunk layer now prefills on the FP16 kernels.

- **Streamed against resident (`UD-Q2_K_XL`, `t128.txt`)**: logits are
  byte-identical at chunk 1 (single GEMV), 3 (grouped GEMV) and 128 (routed
  FP16), with the whole model cached and with a 16 GiB cache (23.5% and
  58.4% route hits, so most experts come from stage reads). Resident logits
  are unchanged by the kernel change.
- **`UD-Q3_K_XL` streamed, path agreement (`t128.txt`, KL against chunk 1)**:
  chunk 128 mean KL **0.01357**, top-1 **92.2%** (Q2: 0.02433 / 89.1%).
  Measured with `--dump`, whose taps switch kernels (E12); the chunk-3
  figures first recorded here were that artifact. Not yet measured against
  the FP64 oracle.
- **Smoke run, not a benchmark card** (`result/bin/gufo bench -p 2048 -n 128
  -d 0 --stream-experts`, one run per mode, cache seeded without a ranking:
  9,597 experts, 99.4 GiB in 62.9 s, 79.7% hits in the first prefill, 99.7%
  in decode): AR `pp2048` **303.1**, `tg128` **14.2 tok/s**; MTP `pp2048`
  **293.1**, `tg128` **43.0 tok/s**. Resident weights 12.45 GB.
- **Greedy AR against MTP**: one C++ prompt (160 tokens) diverged at a near
  tie on `UD-Q3_K_XL` (` (classic` against ` - Classic`); fixed in E12.
- **Open for P5**: a static expert ranking from routing traces, router
  prediction and prefetch (`Store::Predict`), the MTP experts' placement,
  `.expert-tails`, the FP64 oracle on `UD-Q3_K_XL`, and a measured card.


## E11: Expert-cache seed from public imatrix counts

GGUF imatrix files hold each routed expert's calibration token count
(`blk.N.ffn_gate_exps.weight.counts`). Two were found for GLM-5.3 Flash:
Unsloth's (`unsloth/GLM-5.3-Flash-GGUF`, about 820K tokens, MIT) and
AesSedai's (`AesSedai/GLM-5.3-Flash-GGUF`, about 410K tokens, no license
stated). No routed expert is unused; per-layer normalized routing entropy
is 0.94–1.00, the busiest expert of a layer takes a median 4.3× (up to
14.7×) the mean share.

- In sample, seeding 79% of the experts by either file predicts 91% hits.
  Across the two files the per-layer rankings agree weakly (median
  Spearman 0.35): one file's ranking scores 83.6–83.9% on the other's
  counts.
- On our own text (`UD-Q3_K_XL` streamed, the 2,820-token markdown
  document, chunk 2,048, 64 generated tokens, default cache of about
  99.8 GiB, one run each), total route hits: unranked seed **82.3%**,
  Unsloth ranking **78.4%**, both files merged **81.4%**, both merged
  with equal slots per layer **82.0%**.
- Decision: no built-in ranking. `tools/glm53/expert_rank.py` writes a
  `GLM53_EXPERT_HISTOGRAM_V1` file from imatrix files; the loader seeds
  the cache from `MODEL.gguf.expert-histogram` beside the first shard
  when present. A ranking from our own routing traces remains open.

## E12: MTP verify rows bit-identical to decode

1. **Measurement**: `glm53_decode_probe --dump` installs a tap even with a
   `--dump-regex` matching nothing, and taps switch kernels: 2-8 token
   chunks run the chunked FP16 KDA (`glm53_kda_wmma`) instead of the fused
   recurrence serving runs, and the mHC kernels run unfused. Every earlier
   chunk-3 figure (E7's verify KL 0.039, E10's) measured that path, and
   E7's AR figure (0.00034) the unfused one. `--logits-only` writes the
   logits without a tap.
2. **Cause**: on the tap-free path, resident `UD-Q2_K_XL` chunk 3 equals
   chunk 1 bit for bit, but streamed `UD-Q3_K_XL` did not (mean KL 1.2e-4,
   max 0.0046), from `blk.11`'s routed experts on. `tests/expert_gemv_test`
   (new: grouped against single-token expert GEMVs, every expert type,
   2-8 tokens) found only IQ4_XS as a gate/up pair differing, in about
   1.7% of outputs: the single-token fused pass accumulates over x in
   registers (`AccR`), the grouped pass over x in memory (`Acc`), and
   `-ffast-math` reassociated the two differently.
3. **Fix**: `#pragma clang fp reassociate(off)` in IQ4_XS's decode and
   accumulation, as `Iq1Dot` already has.

- `UD-Q3_K_XL` streamed: chunk 3 logits equal chunk 1 bit for bit; greedy
  AR equals MTP on the C++ prompt of E10 and two more (192 tokens).
- `UD-Q2_K_XL` resident AR logits change (IQ4_XS down projections), against
  FP64 on `t128` (first 128 positions of `fp64_long`): mean KL
  **0.00614 → 0.00604**, top-1 93.0% both.
- The tap-free AR path is at mean KL 0.0060 against FP64 on these 128
  tokens, the tapped (unfused) one at 0.00034; E13 shows this is not a
  defect of the fused kernels.
- `gufo bench -p 512 -n 128 --speculative none`, resident Q2, two runs
  (not ABBA): `tg128` 19.85, 19.85 tok/s (card: 19.60).

## E13: Fused KDA decode accuracy

E12 found the serving AR path (tap-free) at mean KL 0.0060 against FP64 on
`t128` and the tapped path at 0.00034. Turning off one fusion at a time on
the tap-free path (resident `UD-Q2_K_XL`, chunk 1): unfused mHC 0.00621,
unfused KDA (`kda_prep` + `kda_scan` + `kda_out` instead of
`glm53_kda_fused_decode`) **0.00033**, both 0.00037. So the whole gap is
the fused KDA.

- Layer by layer from identical inputs, fused and unfused KDA outputs
  differ by 2.8e-7 relative at `blk.0` (summation order: four-product
  partial sums and shuffle reductions against sequential sums), 8e-6 at
  `l_out-20`, then 3e-2 at `l_out-30`, where a near-tied expert choice
  flips. The math is the same.
- On 512 tokens (`t512`, first 512 positions of `fp64_long`), mean KL
  against FP64: fused **0.00668** (positions < 128: 0.00604, >= 128:
  0.00689), unfused **0.00762** (0.00033, 0.01005); top-1 94.1% against
  96.7%. Which path lands near FP64 depends on where each flips an expert,
  not on a systematic error, and neither is better over the longer text.
- Decision: keep the fused kernel. Single short prompts cannot rank
  kernels by end KL; per-layer relative error (as the header of this file
  says) or long texts can.

## E14: Router-predicted expert prefetch

As ds41 does (its `STREAMING.md`, "Prefetch from router predictions"): in
the store's read overlap of block `il`, the decoder runs block `il + 1`'s
router on block `il`'s FFN input, copies the ids to pinned memory and records
an event; the store's thread then reads the predicted uncached experts in
the background, and block `il + 1`'s prepare adopts the reads of the experts
it routes. The last dense block predicts the first MoE block for batches of
at least 1,024 tokens, whose predictions are wide. A prediction only steers
reads: logits are bit-identical with and without it in every run below.
`GLM53_NO_PREDICT=1` turns it off.

Streamed `UD-Q3_K_XL`, `--expert-cache-bytes` 48 GiB, `glm53_decode_probe`,
ABBA (off, on, on, off); the arms agree to within 0.5%:

| Workload | Off | On | Change |
| --- | ---: | ---: | ---: |
| 512-token prompt (one batch) | 33.6 tok/s | 37.3 tok/s | +11% |
| 256 decoded tokens after it | 5.39 tok/s | 5.12 tok/s | -5% |
| 2,820-token prompt (2,048 + 772) | 79.1 tok/s | 79.1 tok/s | none |

- Decode reads 309 MiB per token without prediction and 408 MiB with it:
  the stale router mispredicts, and the GPU work a prediction can hide its
  reads behind (about 24 ms per token, the store's route wait) is less than
  half of the 54 ms read wait. Decode and verify batches (up to 16 tokens)
  therefore never predict.
- A 2,048-token batch routes nearly every expert of a layer, and its wide
  prediction (41 GiB of the run's reads) saved no time. Not investigated
  further; a larger prefetch stage is the first suspect.
- While checking identity on the 2,820-token prompt, two identical resident
  runs differed at every position from 2,048 on (up to 4.5 in a logit, 1.1%
  of top-1 tokens). From there the indexer keeps 512 of the k-pools, and
  `KpoolSelectKernel` and `KpoolSelectPosKernel` appended the kept pools and
  ties through a shared atomic counter, so MLA attention summed its cells in
  a different order on every run, and decode and verify could disagree.
  Both now write the kept pools in ascending order through a block scan
  (`SelectTopPools`), ties lowest index first; repeated runs are
  bit-identical.

## E15: Expert tails on a second drive

`tools/glm53/pack_expert_tails.py` copies the back half of every streamed
expert projection (blk.3 to blk.44, 4 KiB-aligned cuts) into one file in
Gufo's expert-store tails format, 62.6 GiB for `UD-Q3_K_XL`. Linked as
`MODEL-00001-of-00004.gguf.expert-tails`, the loader attaches it
(`Store::AttachTails`, which checks the header against the layout and
samples tails against the GGUF), and each miss reads its head from the GGUF
drive and its tail from the second drive at once. The model is on a Samsung
990 PRO and the tails on a KIOXIA EXCERIA BASIC (both PCIe 4.0 x4).

Streamed `UD-Q3_K_XL`, 48 GiB cache, `glm53_decode_probe`, ABBA (off, on,
on, off), prediction as in E14; logits bit-identical in all eight runs:

| Workload | Without | With | Change |
| --- | ---: | ---: | ---: |
| 512-token prompt | 37.0 tok/s | 69.1 tok/s | +87% |
| 256 decoded tokens after it | 5.40 tok/s | 6.91 tok/s | +28% |
| 2,820-token prompt | 78.3 tok/s | 125.4 tok/s | +60% |
| 32 decoded tokens after it | 4.06 tok/s | 5.47 tok/s | +35% |

- Bytes read per token do not change (309 MiB in decode); the read wait
  falls from 51.6 to 30.1 ms per token in decode and from 12.0 to 6.5 ms in
  the long prompt, close to half: the two drives read in parallel.
- Decode read wait (30 ms) is now close to the GPU work a prediction can
  hide behind (25 ms), so E14's decision for decode batches deserves a
  re-measurement with tails.

## E16: Streamed decode with tails

With tails (E15) a decode token's read wait comes close to the GPU work a
prediction hides behind, so E14's decode rule was measured again, and the
layer's cached experts now compute while its misses are read. Streamed
`UD-Q3_K_XL`, 48 GiB cache, tails attached, 512-token prompt then 256
decoded tokens, ABBA; logits bit-identical to the E15 runs in every arm.

- **Decode-batch prediction** (predict the next layer when this one waited
  on reads): 6.88 -> 7.14 tok/s (+3.9%), reads 309 -> 400 MiB per token,
  read wait 30.4 -> 23.1 ms per token (whole-run averages). Without tails
  it lost 5% (E14), so decode and verify batches predict only when the
  loader attached a tails file (`Model::expert_tails`).
- **Cached experts during the reads.** A decode or verify batch whose
  routes both hit and miss gets `hit_ids` and `miss_ids` from the store
  (route positions kept, the other side's rows -1). The overlap callback
  now runs the expert GEMVs over `hit_ids` while the store reads, and
  `Ffn` runs them over `miss_ids` after `Prepare`; -1 rows are skipped, so
  each row keeps the single-pass arithmetic. Decode 6.94 -> 7.25 tok/s
  (+4.5%).
- **Eviction.** A trace of the 2,820-token prompt plus 512 decoded tokens
  (`GLM53_EXPERT_TRACE`) replayed with Gufo's `evict_sim.py`: decode misses
  19.3% for the store's frequency-class rule (`classlru:2048/1/16/0/4/0`),
  17.5% for the older decayed score, 22.0% for LRU and 7.9% for Belady's
  offline optimum. Half-life, clock rows, prefill uses and the per-use cap
  move it between 18.4% and 19.5%: the gap to Belady needs knowledge of
  future reuse, not tuning, so the policy stays at Gufo's defaults.
- Streaming itself adds no decode cost: `UD-Q2_K_XL` streamed with every
  expert cached (92 GiB) decodes at 19.4 tok/s against 19.5 resident, and
  the HIP graph (off while streaming) makes no difference resident either.

## E17: Streamed prompt passes

Streamed `UD-Q3_K_XL` with tails. Probe runs fit the cache to free memory
as serving does unless a size is given; server runs (`gufo serve`, fresh
server per arm, MTP, fitted cache of about 98 GiB) send one greedy
request.

**MTP drafts while streaming.** Server, 36-token prompt, 512 tokens,
arms 0-1-2-3-3-2-1-0, replies identical: no MTP 8.73 tok/s, 1 draft 9.81
(77% accepted), 2 drafts 9.91 (67%), 3 drafts 9.69 (62%). The default of 2
stays.

**Pass size.** A streamed prompt pass reads nearly every uncached routed
expert of each layer once, so longer passes read less. At a fixed 89 GiB
cache (probe, 8,458 tokens, then 256 decoded) 2,048-token passes prefill at
222 tok/s and 8,192-token passes at 347 tok/s, decode 10.24 against 10.17
tok/s. But the decoder's workspaces grow with the pass (about 1.5 MB per
token): with the cache fitted, 8,192-token passes leave 8.7 GiB less cache
and decode after a 14,700-token prompt drops 16% (server: prefill 260 ->
363 tok/s, decode 17.34 -> 14.63); 4,096-token passes cost 2.9 GiB, +18%
prefill and -8% decode.

**Sliced passes.** `Decoder::RunTrunkSliced` runs a pass longer than the
workspaces layer by layer: each slice's attention and router in order (the
recurrent state and the latent cache carry over as between passes), one
`Prepare` over the whole pass, then each slice's experts, shared expert and
residual update. Only the residual streams, the FFN input, routes and
router logits span the pass; the MTP block's prompt pass runs per slice.
Logits are bit-identical to one unsliced pass (512 tokens in 128-token
slices, `UD-Q2_K_XL` resident and `UD-Q3_K_XL` streamed). Serving streams
with 8,192-token passes in 2,048-token slices; resident serving keeps
2,048-token passes.

**KDA/MLA overlay.** A block is either KDA or MLA, so their workspaces now
share one arena: about 0.36 MB less per slice row (0.74 GB at 2,048 rows),
logits unchanged; decode about 1% faster in both pass sizes.

| Fitted cache, probe, 8,458 tokens then 256 | Prefill | Decode |
| --- | ---: | ---: |
| 2,048-token passes | 268.5 tok/s | 11.93 tok/s |
| 8,192-token passes, 2,048-token slices | 362.5 tok/s | 11.63 tok/s |

Server, 14,700-token prompt then 256 tokens, ABBA against the E16 build:
prefill 259.6 -> 355.8 tok/s (+37%), replies identical. The decode that
follows starts at 89.0% route hits instead of 91.9% and runs 16.15 against
17.3 tok/s. With a 36-token prompt the two builds decode alike (17.09
against 17.10 tok/s), so the loss is the cache state a long prompt leaves,
not the larger buffers.

- `Policy::recent_rows` 16, 512 or 2,048 changes nothing (hit rates
  identical to 0.1 point).
- `Policy::use_cap` 16 (from 4) brings an 8,192-token pass's use counts
  near four 2,048-token passes': decode 16.15 -> 16.37 tok/s (hits at
  decode start 89.0 -> 89.7%). Kept; decode and verify batches never reach
  the cap.
- Net for a long prompt: 16 s saved on 14,700 tokens. The decode loss is
  the cache's warm-up after the prompt, not a per-token rate (E20).

## E18: Shared expert after routing

Kernel trace of streamed `UD-Q3_K_XL` decode (rocprofv3, 128 tokens, cache
fitted): the trunk's Q8_0 GEMVs and the routed expert GEMVs run at 195-230
GB/s, near the 233 GB/s of the output head, so the kernels are not the
loss. Per MoE block, routing to the first expert GEMV takes 187 us
(median) for 31 MB of weights (140 us at the head's rate), the experts to
the combine 438 us for 87 MB (387 us). In that first window the
single-token shared expert ran on the side stream alongside the F32 router
matvec (4.7 MB in 78 us, 21 us alone) and the route kernel (45 us, 8 us
alone), and the GPU then idled about 35 us while the host prepared the
routed experts.

The shared expert now starts on the side stream once the routes are
queued: the router reads alone and the shared expert covers the host's
preparation. MTP verify batches (up to 8 tokens) take the same side path;
its kernels are the ones `stream_` ran, so logits are unchanged (decode
text identical in every arm; greedy AR == MTP on the 14,700-token prompt).

| Streamed `UD-Q3_K_XL`, cache fitted | Before | After |
| --- | ---: | ---: |
| Probe AR, 8,458-token prompt then 256 (ABBA) | 11.53 tok/s | 11.82 tok/s |
| Server MTP, 36-token prompt, 512 tokens (ABBA x2) | 17.09 tok/s | 17.68 tok/s |

Cache size near the fit (probe AR, same workload, ABBA): 96 GiB 11.12
tok/s, 99.2 GiB 11.52 tok/s, so 3.2 GiB more cache (the MTP layer's
experts) is worth about 3.6% of decode.

Resident `UD-Q2_K_XL` single-token decode is unchanged (19.88 against
19.89 tok/s): without streaming, no host preparation waits between the
router and the experts.

## E19: Paired rows in the IQ4_XS down GEMV

`UD-Q3_K_XL`'s routed down projections (IQ4_XS, 2,048 -> 4,096) ran at
195 GB/s against 213 GB/s for the IQ3_XXS gate/up pair. A microbenchmark
of one decode token's 8 experts (35.7 MB): 2 blocks loaded ahead 180.4
us, 4 ahead 176.0, 8 ahead 222.3; rows paired (a lane group takes rows r
and r + 4, loading x once for both, as IQ1 does) 171.0 us, 4 ahead and
paired 187.7. Every variant keeps each row's summation order: outputs are
bit-identical. The gate/up pair stays at 2 ahead (1: 251.7 us, 2: 241.1,
4: 251.9).

Probe, streamed, fitted cache, 8,458-token prompt then 256 (ABBA): decode
11.69 -> 11.83 tok/s, decode text identical.

## E20: Prompt-pass prediction from the first slice

A streamed 8,458-token pass (one 8,192-token pass in 2,048-token slices)
waits about 0.3 ms per token on reads (2.6 s of 23 s) with 80% of the read
bytes prefetched. The prediction routed block il + 1 on block il's FFN
input, an extra router pass over the whole pass per block, for a stale
route set.

- A larger prefetch stage (`prefetch_stage_rows` 192 from 96): with the
  stale prediction nothing changes; with true routes 97% of the bytes are
  prefetched but the read wait stays (0.34 ms/token) and the stage's extra
  GiB leaves less cache (prefill 372.4 -> 367.2 tok/s). The reads are bound
  by the time between the prediction and the Prepare, not by the stage.
- A sliced pass knows its first slice's true routes while the later
  slices' attention runs: phase A now records them as the block's
  prediction, and the stale router pass is gone. Probe ABBA: prefill 363.5
  -> 373.2 tok/s; server ABBA (14,700-token prompt, then 256 tokens):
  prefill 361.4 -> 369.5 tok/s, decode after it 16.89 -> 16.80 tok/s
  (replies identical). Unsliced passes keep the stale prediction.

**Decode after a long prompt.** At the same cache (98 GiB, probe, 8,458
tokens, ABBA) decode after 2,048-token passes starts at 94.7% route hits,
after sliced 8,192-token passes at 92.5%; the hits meet within about 256
tokens. The admission rule's divisor (a large batch admits experts routed
at least `n_tokens / 32` times; 8, 32 and 128 tried) changes neither. Over
1,024 decoded tokens the loss stays at about 1.3 s:

| 8,458-token prompt, 98 GiB cache | Prefill | 1,024 decoded |
| --- | ---: | ---: |
| 2,048-token passes | 31.8 s | 81.5 s (12.56 tok/s) |
| 8,192-token passes, 2,048-token slices | 23.0 s | 82.9 s (12.36 tok/s) |

So a long prompt gains its prefill saving less about a second, however
long the reply.

## E21: KDA low-rank projections beside q, k and v

Kernel trace of the streamed 8,458-token prefill: the dense FP16 launches
with 64 or 128 output rows (KDA's `ssm_f_a`, `ssm_g_a`, `ssm_beta`) run 2 to
16 workgroups on 40 CUs, about 2.5 TFLOPS, and take about 1 s together. For
prompt batches they now run on the side stream once the FP16 input is
ready, beside the q, k and v projections, and the stream joins before the
gate preparation; g's low-rank rows take the second half of `lr_`. The
kernels are unchanged: logits bit-identical (`UD-Q2_K_XL`, 512 tokens in
128-token slices).

| 8,458-token prompt, probe, ABBA | Before | After |
| --- | ---: | ---: |
| Streamed `UD-Q3_K_XL`, 8,192-token passes in 2,048 slices | 366.9 tok/s | 373.6 tok/s |
| Resident `UD-Q2_K_XL`, 2,048-token passes | 495.5 tok/s | 501.0 tok/s |

Larger slices instead (4,096): prefill 371.2 -> 374.7 tok/s, but 1.8 GiB
less cache and decode 11.81 -> 11.45 tok/s; slices stay at 2,048.

The attention's mHC pre-mix ([16384 -> 24] Q8 over FP32 streams, 16
workgroups per 2,048-token slice) run once over the whole sliced pass
instead of per slice: logits bit-identical, prefill 374.4 against 375.0
tok/s over 5 ABBA arms each, no measurable change; not kept.

The FP32 small-batch GEMM (`GemmSmallKernel`: prompt batches' router and
indexer weights, 0.63 s of the trace) with each thread's 4 x 4 outputs on
adjacent rows and tokens, read from shared memory as float4 (same K order:
logits bit-identical): prefill 8,458 tokens streamed 372.4 -> 376.1 tok/s,
resident 500.4 -> 499.4, within noise; not kept.

A microbenchmark of the routed IQ3_XXS gate/up kernel (evenly spread
routes, 288 experts): 16 slots per expert 9.06 ms (17.1 TFLOPS), 32 11.51
ms, 48 14.58 ms, 64 17.71 ms (34.9 TFLOPS). An expert tile costs about 30
us of weight reads plus about 10 us per 16 live slots, so 128-slot tiles
would gain only on experts routed over 64 times per slice: at most about
8% of the routed time.
A prototype with 128-slot tiles (the same kernel with 8 accumulator tiles
per projection, staging and epilogue generalized) measured 118 us per
expert at 48 slots, 146 at 64, 208 at 96 and 292 at 128, against 51 and 61
us for one 64-slot tile and about 123 for two: twice the accumulators cost
the kernel its occupancy. Wider tiles would need another split of rows
across waves; not pursued.

## E22: Use counts of long prompt passes

Each Prepare adds at most `use_cap` of a batch's routes to an expert's
decayed use count, which ranks the experts for eviction. Four 2,048-token
passes could add 4 x 16 for an expert one 8,192-token pass credited 16, so
after a sliced prompt the prompt's experts ranked lower against the rest
and decode started from a worse cache (E20). Probe, 8,458-token prompt, 98
GiB cache, ABBA:

| `use_cap` | Prefill | Decode, 256 tokens | Route hits, first 4 intervals |
| ---: | ---: | ---: | --- |
| 16 | 366.6 tok/s | 11.58 tok/s | 92.5 94.4 96.1 96.5 |
| 64 | 371.6 tok/s | 12.05 tok/s | 94.5 95.2 96.3 96.7 |
| 256 | 372.5 tok/s | 12.15 tok/s | 94.9 95.7 96.3 96.6 |
| 1,024 | 369.4 tok/s | 12.03 tok/s | 94.9 95.7 96.3 96.6 |
| 8,192 | 373.2 tok/s | 12.13 tok/s | 94.9 95.7 96.3 96.6 |

(2,048-token passes with cap 16, E20: 94.7% at the start.) The cap is now
256; decode and verify batches route each expert at most a few times, so
only prompt passes see it.

Server ABBA (fitted cache, replies identical): 14,700-token prompt then 256
tokens, prefill 369.4 -> 363.1 tok/s, decode 16.76 -> 18.17 tok/s; 36-token
prompt then 512 tokens, decode 17.28 -> 17.30 tok/s.

Two more server ABBA rounds on the 14,700-token prompt: cap 16 against 256,
prefill 370.5 against 362.5 tok/s, decode 16.82 against 18.26; cap 64
against 256, prefill 365.4 against 367.9, decode 17.37 against 18.25. Over
all eight cap-256 runs prefill averages 365.2 tok/s (-1.4% against cap 16):
the second pass of a two-pass prompt meets the first pass's experts ranked
higher. That costs about 0.6 s on this prompt against about 1.2 s saved over
the first 256 decoded tokens.

## E23: Decode budget (P7 sizing)

Streamed `UD-Q3_K_XL`, probe, 36-token prompt then 256 greedy tokens
(autoregressive, 11.96 tok/s), kernel trace over the last 10 s (warm cache):

- The non-expert trunk is 8.33 GiB of `Q8_0`, read once per token. Its GEMVs
  are about 45 ms of each token. Alone (48 rotating copies, so nothing is
  cached) the `Q8_0` GEMV reads 220-225 GB/s for the attention matrices
  and the shared expert's down projection, and 207 GB/s for its fused
  gate/up. A plain read kernel reaches 241 GB/s on this machine, so the
  kernel itself has at most about 7% left.
- The routed expert GEMVs (`IQ3_XXS` gate/up, `IQ4_XS` down) are about
  20 ms per token, also at read bandwidth.
- The GPU is idle 16% of the window, about 13 ms per token. Most of that
  is about six waits of about 1 ms per token for routed experts read on a
  cache miss (copies after a host read), and 0.6 ms at the token boundary.
  Gaps between launches inside a layer (6-9 us each) total about 1.7%.
- Small kernels (mHC pre/post, KDA step, router, MoE route and combine)
  are about 6 ms per token together.

So decode is bound by bytes read: trunk plus experts is about 12 GB per
token, 53 ms at 225 GB/s, against about 80 ms measured. The rest is cache
misses (cache size and prediction, E14-E16, E20, E22) and the small
kernels. HIP graphs are already in use. The P7 items "MoE route round trip"
and "launch gaps" are each worth under 2% here.

The mHC chain between sublayers (post-norm, the 16,384 -> 24 mix GEMV,
coefficients, pre-norm) takes about 28 us per sublayer in decode, about
2.6 ms per token. Its four kernels are mostly single-workgroup kernels; the
gaps between them total about 5 us. The coefficients computed by the
pre-norm kernel's first thread (one launch fewer, logits bit-identical):
probe ABBA, 4 runs each, 12.37 tok/s against 12.37 (HEAD's cold first run
left out), greedy output identical; not kept. A faster chain needs the
norms reduced across workgroups, which changes rounding.

## E24: Vision encoder reference (P6 steps 1-2)

`tools/oracle/mtmd_dump.cpp` runs an image prompt through llama.cpp's mtmd
(CPU build) and writes each image's embedding rows, the named encoder
intermediates and the prompt's logits. `tools/oracle/vision_ref.py` is the
encoder in float64 over the dequantized sidecar.

`test-1.jpeg` from llama.cpp (640 x 488: a 644 x 504 canvas, 1,656 patches,
414 rows), saved losslessly as PNG so both sides decode the same pixels:

| Stage | Cosine | Relative L2 | Worst row cosine |
| --- | ---: | ---: | ---: |
| Patch embedding | 1.000000 | 0.0003 | |
| Block 0 | 0.999999 | 0.0011 | |
| Block 11 | 0.999953 | 0.0097 | |
| Block 17 | 0.993361 | 0.115 | 0.27 (patch 739, norm 346 against a median 41) |
| Block 23 | 0.998971 | 0.045 | |
| ViT output (`post_ln`) | 0.999639 | 0.027 | 0.87 |
| Projector output | 0.999696 | 0.025 | 0.95 (median 0.99994) |

The gap grows in a few high-norm patches. With the reference's matmul inputs
rounded to BF16 as ggml's CPU path does, the reference moves as far from
itself (projector output relative L2 0.0275) as llama.cpp is from it; flash
attention off changes nothing. These outlier patches are sensitive to rounding
in any implementation. The structure matches (median rows 0.99997), and
the GPU encoder's gate is end-to-end KL rather than an embedding bound.
The JPEG decoded by stb_image instead of PIL: projector output relative L2
0.068.

GPU encoder (`vision/encoder.hip`: binary16 GEMM operands through hipBLAS,
FP32 accumulation and residual stream, WMMA flash attention), stage outputs
against the float64 reference on the same PNG:

| Stage | Relative L2 |
| --- | ---: |
| Patch embedding | 5.0e-7 |
| Block 0 / 11 / 23 | 1.3e-4 / 1.4e-3 / 0.022 |
| ViT output | 0.011 |
| Projector output | 0.0079 (llama.cpp CPU: 0.025) |

Resizing matches Pillow's bicubic, which llama.cpp copies: patch embeddings
within 6e-7 of the reference for an image enlarged to the minimum budget
(101 x 77 -> 140 x 106 on a 140 x 112 canvas, 20 rows) and one reduced
under the maximum (3301 x 2513 -> 2856 x 2174 on 2856 x 2184, 7,956 rows).
The 101 x 77 image against llama.cpp: projector output relative L2 0.036,
the same row count. One encode: 277 ms for 1,656 patches (414 rows), 12.1 s
for 31,824 patches.

## E25: Image prompts in the runner (P6 step 4)

`vision/prompt.cpp` renders the chat with each image as
`<|begin_of_image|><|image|><|end_of_image|>`, expands the one `<|image|>`
to the image's rows and lays each image out under the sidecar's pixel
budget. The cache identity hashes the encoder, and each image's position,
layout and decoded pixels; the identity of a prefix ending at an image's
first row covers only the images before it, so text before the first image
shares the text-only cache. Prefill encodes an image when a step first
reaches its rows (`Decoder::set_input_rows` copies them over the
placeholder embeddings) and drops it once the prompt is past it. The MTP
layer keeps the placeholder embeddings.

Logits on llama.cpp's tokens for `test-1` (428 positions, image rows at
4-417, the last 10 positions text), all through this decoder unless noted,
against the same decoder fed the float64 reference rows:

| Image rows | Mean KL, text positions | Top-1 |
| --- | ---: | ---: |
| GPU encoder | 0.035 | 9/10 |
| llama.cpp's | 0.044 | 8/10 |
| llama.cpp end to end (its rows, its decoder) | 0.057 | 9/10 |

Positions inside the image predict the next placeholder and are not scored.
Greedy replies (40 tokens) agree in substance and differ in wording:
"a front page of The New York Times" (reference rows), "a vintage copy"
(GPU rows), "a historical front page" (llama.cpp rows).

Server (`UD-Q2_K_XL` resident, sidecar found beside the model, 1.13 GB
resident): the first request prefills 436 tokens in 1.65 s including the
encode; the same request again reuses all 436 tokens with the same reply;
the same text with a different image reuses nothing (no checkpoint ends
before the image); a follow-up turn reuses 497 of 510 tokens.

## E26: Image prompt accuracy and suites (P6 step 5)

Five image prompts (`UD-Q2_K_XL`, thinking closed, 64 greedy tokens): the
`test-1` page (414 rows) described (c1) and its headlines transcribed (c4),
a 101 x 77 thumbnail of it (20 rows, c2), a 1100 x 837 scan of the same page
(1,200 rows, c3), and both images compared (c5, 1,636 tokens). Three arms
run on llama.cpp's tokens: llama.cpp end to end (`mtmd_dump --generate`),
this build end to end (GPU encoder rows through `glm53_decode_probe
--rows`), and this decoder fed llama.cpp's rows. `tools/oracle/fp64_ref.py
--rows` with `vision_ref.py`'s float64 rows is the truth.

Mean KL against float64 over the text positions after the last image, and
top-1 agreement:

| Case | llama.cpp | This build | This decoder, llama.cpp rows |
| --- | ---: | ---: | ---: |
| c1 | 0.091 | 0.039 | 0.051 |
| c2 | 0.279 | 0.069 | 0.128 |
| c3 | 0.060 | 0.020 | 0.021 |
| c4 | 0.057 | 0.035 | 0.046 |
| c5 | 0.089 | 0.078 | 0.093 |
| Mean / top-1 | 0.115 / 59 of 66 | 0.048 / 59 of 66 | 0.068 / 60 of 66 |

Greedy replies are not identical to llama.cpp's: the common prefix is
4-24 of 64 tokens for this build and 4-24 for this decoder fed
llama.cpp's own rows, so the decoders diverge on image prompts without any
encoder difference. Every reply is correct and they differ in wording ("a
vintage copy" against "a vintage front page"); all three transcribe c4's
three headlines exactly. This build is the closer to float64 on four of the
five prompts, and llama.cpp on none.

Functional suites (`tests/functional/run.py`, `result/bin/gufo serve llm
--mmproj`): `image-inputs`, `tool-images` and `messages-image-counts` pass,
as do `image-count`'s cancel cases. `image-count` fails one case: with
`reasoning_effort: low` and a JSON schema, GLM-5.3 Flash closes `<think>` at
once (text-only requests do the same), and the suite requires reasoning.
`image-detail` expects Qwen's token counts for `detail: low`; GLM, as in
llama.cpp, has no low-detail layout and ignores the field. Run after the
other suites, `image-count`'s first control request captured only its
stable-prefix checkpoint, so the repeat reused 55 of 58 tokens; alone it
captures both and the repeat reuses all 58. Not yet explained.

## E27: Vision encoder speed

One encode, `glm53_vision_probe --repeat`, before and after:

| Image | Before | After |
| --- | ---: | ---: |
| 640 x 488 (1,656 patches, 414 rows) | 277 ms | 76 ms |
| 3301 x 2513 (31,824 patches, 7,956 rows) | 12.7 s | 4.13 s |

The large image's 12.7 s was 7.0 s of attention (about 14 TFLOPS) and
5.3 s of hipBLAS GEMMs. hipBLAS's GemmEx (binary16 in, FP32 out) chose a
generic kernel at 5-6 TFLOPS for every encoder shape.

- GEMMs go through hipBLASLt. Its first heuristic candidate for FP32 output
  is as slow as hipBLAS, but one solution runs at 26 TFLOPS for every
  encoder shape and row count (1,656 to 31,824 rows). The encoder times the
  candidates once on one shape when it uploads, then uses that solution in
  every plan; hipBLAS remains the fallback.
- QKV and gate/up write binary16 (about 43 TFLOPS), with their biases added
  in FP32 inside the GEMM (hipBLASLt's bias epilogue). Their consumers round
  to binary16 anyway. Adding the bias after rounding instead moved the
  20-row thumbnail prompt's KL from 0.02 to 0.19. The output and down
  projections feed the FP32 residual stream and keep FP32 output.
- Attention is computed transposed (S^T = K Q^T, O^T += V^T P^T), so each
  lane owns one query. The softmax max and sum become lane-local plus one
  cross-half shuffle, and P^T goes to the next WMMA through four shuffles
  instead of LDS. A wave holds two blocks of 16 queries, which share each K
  and V fragment, and updates its softmax every 32 keys. Swept: 2 x 4
  blocks 5.20 s, 2 x 2 4.39 s, 4 x 2 11.9 s, 4 x 1 7.9 s, 1 x 4 7.8 s
  (more query blocks spill). Base-2 softmax with a skipped rescale was
  slower (4.98 s). Attention went from 7.0 s to 3.2 s.

Accuracy: projector output against the float64 reference, relative L2
0.0085 (before 0.0079; llama.cpp 0.025). E26's FP64-scored prompts c1-c4,
mean KL over text positions:

| Build | c1 | c2 | c3 | c4 | Mean |
| --- | ---: | ---: | ---: | ---: | ---: |
| Before | 0.039 | 0.069 | 0.020 | 0.035 | 0.041 |
| After | 0.046 | 0.041 | 0.032 | 0.026 | 0.036 |

`image-inputs` and `tool-images` pass on `result/bin/gufo`.

## E28: MTP cache-only path, GEMV slice clamping and `kCols=3`, KDA coalesced reads

Four targeted prefill, decode, and speculative-decode fixes:

1. **MTP cache-only path (`runtime/glm53_decode.cpp`)**: `RunMtp` called with
   `compute_logits == false` (all of prefill `Forward` and post-verify `Keep`)
   discarded `h_out` (`mean_`), yet ran `blk.45`'s full Q/attention/V/O and
   288-expert MoE FFN (which fell back to MMQ + host-synced `BoundRoutedGrid`
   for `Q2_K`/`Q3_K`/`Q4_K`). When `!compute_logits && !tap_`, `RunMtp` now
   populates only `blk.45`'s MLA latent cache and indexer key/pool caches.
2. **GEMV slicing, `kCols = 3`, and load-ahead (`kernels/rocm/glm53_gemv.hip.cpp`)**:
   clamped default `slices` to `blocks_per_row` (removing idle waves/WGs on
   `K = 256/512/1536`), guarded `split_gemv_kernel` scratch/atomics with
   `if constexpr (S > 1)`, added `kCols = 3` (keeping default MTP-2 verify
   `n = 3` on `gemv_kernel` for `Q8_0`/`Q6_K` instead of `split_gemv_kernel`),
   and enabled `SplitRaw` 1-block load-ahead for `kCols > 1`.
3. **KDA WMMA cleanups (`kernels/rocm/glm53_kda_wmma.hip.cpp`)**: restricted
   Phases 2 and 4 to `j <= a`, padded `scratch.inter` stride to `kLDR` (136),
   added `target("no-real-true16")`, and set `permlanex16(..., true, true)`.
   Microbenchmark (`glm53flash.kda_chunk`): `8.57 ms` (was `8.7 ms`).
4. **Coalesced KDA decode state reads (`kernels/rocm/glm53_ops.hip.cpp`)**:
   added `ReadKdaStateCoalesced` (4-lane warp-transpose inverse of
   `WriteKdaStateCoalesced`) in `KdaFusedDecodeKernel`.

All 5 `glm53flash.*` unit tests pass. Greedy 128-token output on resident
`UD-Q2_K_XL` is identical across `baseline AR == new AR == new MTP`.

ABBA benchmark (`result/bin/gufo bench -p 2048 -n 128 -d 0`, resident
`UD-Q2_K_XL`, fresh process per arm):

| Mode | Metric | Baseline (A1 / A2) | After (B1 / B2) | Change |
| --- | --- | ---: | ---: | ---: |
| MTP (2 drafts) | `pp2048` | 489.65 / 491.08 (490.4) | 554.26 / 552.70 (553.5) | +12.9% |
| MTP (2 drafts) | `tg128` | 58.69 / 58.72 (58.70) | 61.61 / 61.58 (61.59) | +4.9% |
| AR (`none`) | `pp2048` | 553.95 / 552.94 (553.4) | 553.66 / 555.67 (554.7) | +0.2% |
| AR (`none`) | `tg128` | 19.59 / 19.60 (19.60) | 19.82 / 19.82 (19.82) | +1.2% |

## E29: Routed FP16 prefetch/VGPR/LUT, `hipblasSgemm` F32 router, register-cached mHC, MLA WMMA overlap

Four prefill and verify kernel improvements on top of E28:

1. **Routed FP16 (`kernels/rocm/glm53_routed_f16.hip.cpp`)**: replaced
   `__syncthreads()` in the K-stage loop with `lds_barrier()`; replaced
   `Format<23>` (`IQ4_XS`) `lut[16]` with a bank-conflict-free paired
   `uint32_t lut2[256]`; for wide formats (`kWords >= 32`: `IQ4_XS`, `Q6_K`),
   switched to 1-ahead weight prefetch and per-sub-block half-wave swaps
   (`swap_halves`) to cut VGPR pressure.
2. **F32 prefill router/indexer (`kernels/rocm/glm53_ops.hip.cpp`)**: routed
   `glm53_matvec_small` (`type == 0`, `n > 16`) through `hipblasSgemm`
   instead of scalar `GemmSmallKernel<false>`.
3. **mHC norms (`kernels/rocm/glm53_ops.hip.cpp`, `runtime/glm53_decode.cpp`)**:
   register-cached the per-thread intermediates in `HcPostNormKernel` and
   `HcPreNormHalfKernel` to remove redundant DRAM round-trips, and added
   `glm53_hc_post_norm_half` so prefill writes `flat_` directly as FP16 for
   `hc_*_fn`.
4. **MLA WMMA (`kernels/rocm/glm53_mla_wmma.hip.cpp`)**: added
   `target("no-real-true16")`, set `Perm16` `permlanex16(..., true, true)`,
   moved `wK()` after PV with `LdsBarrier()`, and reversed causal query
   block order in prefill.

A `kCols = 3` specialization in `glm53_expert_gemv.hip.cpp` was tested and
reverted because `-ffast-math` reassociated `Q2_K`/`Q4_K` by 1 ulp against
single-token decode (`glm53flash.expert_gemv`).

All 5 `glm53flash.*` unit tests pass. Greedy 128-token output on resident
`UD-Q2_K_XL` is identical across `E28 AR == E29 AR == E29 MTP`.

ABBA benchmark (`result/bin/gufo bench -p 2048 -n 128 -d 0`, resident
`UD-Q2_K_XL`, fresh process per arm; B1 MTP `pp2048` 515.4 reflected the
first cold rocBLAS library load):

| Mode | Metric | E28 (A1 / A2) | E29 (B1 / B2) | Change |
| --- | --- | ---: | ---: | ---: |
| MTP (2 drafts) | `pp2048` | 553.58 / 555.36 (554.5) | 515.38* / 559.00 | +0.8% (warm) |
| MTP (2 drafts) | `tg128` | 61.64 / 61.60 (61.62) | 62.18 / 62.13 (62.15) | +0.9% |
| AR (`none`) | `pp2048` | 554.90 / 554.57 (554.7) | 557.52 / 558.00 (557.8) | +0.6% |
| AR (`none`) | `tg128` | 19.82 / 19.82 (19.82) | 19.82 / 19.82 (19.82) | neutral |

## E30: hipBLAS pre-init, vectorized Q8_0 K=128 decode/verify, zero-copy KDA rollback, and streamed `UD-Q3_K_XL` card

Three improvements on top of E29, plus ABBA measurement on streamed `UD-Q3_K_XL`:

1. **Pre-initialized hipBLAS handle (`glm53_ops_init`)**: creates the
   `hipblasHandle_t` in `Decoder::Create` instead of lazily inside the first
   prefill pass.
2. **Vectorized Q8_0 `K = 128` decode/verify (`MatvecQ8K128BatchKernel` in
   `kernels/rocm/glm53_ops.hip.cpp`)**: 4 lanes per row (64 rows/block),
   loading 9 aligned `uint32_t` words per 34-byte Q8_0 block instead of 32
   scalar byte loads for `ssm_f_b` and `ssm_g_b` (68 launches, 75.7 MB/tok).
3. **Zero-copy KDA rollback (`glm53_kda_fused_decode_snaps`,
   `runtime/glm53_decode.cpp`)**: allocates each verify KDA snapshot slot as an
   independent 4 MiB buffer (`std::array<float*, kVerifyMax - 1>`). When the
   decoder has exclusive scratch (`scratch_.use_count() == 1 && !tap_`), `Keep`
   pointer-swaps `kda_state_` with the kept snapshot slot in O(1) instead of
   copying 136 MiB on GPU, rolling back only `conv_state` (9.6 MB).

Fusing `KdaOutHalf` into `KdaFusedHWmmaKernel` (`glm53_kda_wmma_out_half`) was
also tested and reverted: the extra barriers and VGPR pressure inside the chunk
loop regressed `pp2048` by ~0.2% (`558.0 → 556.7 tok/s`).

All 5 `glm53flash.*` unit tests pass. Greedy 128-token replies are identical
across `E29 AR == E30 AR == E30 MTP` on resident `UD-Q2_K_XL`, and across
`666aff1 MTP == E30 MTP == E30 AR` on streamed `UD-Q3_K_XL`.

Resident `UD-Q2_K_XL` ABBA (`result/bin/gufo bench -p 2048 -n 128 -d 0`,
E29 vs E30):

| Mode | Metric | E29 (A1 / A2) | E30 (B1 / B2) | Change |
| --- | --- | ---: | ---: | ---: |
| AR (`none`) | `tg128` | 19.82 / 19.81 (19.81) | 19.88 / 19.89 (19.89) | +0.4% |
| MTP (2 drafts) | `tg128` | 62.10 / 62.13 (62.12) | 62.07 / 62.09 (62.08) | neutral (bench ~100% accept) |

Streamed `UD-Q3_K_XL` ABBA (`--stream-experts --expert-cache-bytes 96636764160`
[90 GiB], `-p 2048 -n 128 -d 0`, cumulative `666aff1` baseline vs E30):

| Mode | Metric | Baseline `666aff1` (A1 / A2) | E30 (B1 / B2) | Change |
| --- | --- | ---: | ---: | ---: |
| MTP (2 drafts) | `pp2048` | 322.56 / 321.41 (322.0) | 333.54 / 333.04 (333.3) | +3.5% |
| MTP (2 drafts) | `tg128` | 45.98 / 46.02 (46.00) | 48.87 / 48.19 (48.53) | +5.5% |
| AR (`none`) | `pp2048` | 328.92 / 329.53 (329.2) | 333.21 / 331.74 (332.5) | +1.0% |
| AR (`none`) | `tg128` | 14.64 / 14.66 (14.65) | 14.82 / 14.82 (14.82) | +1.2% |

Note: with the 1.13 GB vision sidecar auto-loaded beside `UD-Q3_K_XL`, the
default 2 GiB `kExpertHeadroomBytes` granted ~97.7 GiB and triggered kernel
page-reclaim thrashing during seeding (>15 min stall); capping at 90 GiB seeded
in 17.3 s.

## E31: Streamed `UD-Q3_K_XL` cache expansion (lazy vision upload, skip `blk.45` in AR, stream `blk.45` MTP experts)

Three changes freeing 4.25–4.45 GiB of VRAM for the streamed expert cache
without changing `kExpertHeadroomBytes` (2 GiB):

1. **Lazy vision upload (`runner.cpp`)**: when `--stream-experts` is set and
   `--mmproj` was not explicitly passed, skip eager `encoder->Upload()` at
   startup (`vision_bytes = 0`; the 1.13 GB sidecar uploads lazily on the
   first image prompt).
2. **Skip `blk.45` in AR (`runtime/glm53_model.hpp`, `runtime/glm53_model.cpp`,
   `runner.cpp`)**: `LoadOptions::load_mtp = false` when `--speculative none`,
   avoiding uploading 3.39 GiB (`UD-Q3_K_XL`) / 2.59 GiB (`UD-Q2_K_XL`) of
   unused MTP weights.
3. **Stream `blk.45` MTP experts (`runtime/glm53_model.cpp`,
   `runtime/glm53_decode.cpp`, `tools/glm53/pack_expert_tails.py`)**: now that
   E28 skips `blk.45` routed FFN during prefill and `Keep()`, `blk.45` experts
   only run at `n = 1` in `DraftMtp` (`glm53_expert_gemv` already supports
   `Q2_K`/`Q3_K`/`Q4_K` tables). `blk.45` streams as store layer 42 whenever
   no older 42-layer `.expert-tails` file restricts the layout (older 42-layer
   tails remain compatible by keeping `blk.45` resident). `pack_expert_tails.py`
   now packs all 43 layers (`blk.3`–`blk.45`, 64.19 GiB) by default (`--no-mtp`
   for 42).

All 5 `glm53flash.*` tests pass. Greedy 128-token output on streamed
`UD-Q3_K_XL` is identical across `E30 MTP == E31 MTP == E31 AR`.

Fitted-cache streamed `UD-Q3_K_XL` (`result/bin/gufo bench -p 2048 -n 128 -d 0
--stream-experts`, 43-layer tails, 2 GiB headroom):

| Mode | Resident | Expert cache (seed time) | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `BENCHMARKS.md` AR | 12.45 GB + 1.13 GB | ~98 GiB | 333.2–350.3 | 14.42 |
| E31 AR | 8.81 GB (`vision=0`) | 102.47 GiB (21.1 s) | **365.4** | **14.90** |
| `BENCHMARKS.md` MTP | 12.45 GB + 1.13 GB | ~98 GiB | 311.0–323.7 | 40.0–45.2 |
| E31 MTP | 9.01 GB (`vision=0`) | 100.93 GiB (20.4 s) | **354.7** | **49.19** |

On the 128-token real-prompt MTP run, fitted-cache route hits rose from 80.4%
to 85.0% in the first 66 tokens (read wait 28.2 → 20.1 ms/tok) and 93.2% to
94.4% in the next 64 tokens (19.1 → 15.7 ms/tok).

## E32 — Expert Store fork optimizations & two-stage piece readiness

Target: reduce streamed expert I/O stalls and admission overhead on `UD-Q3_K_XL`
(`--stream-experts` with 43-layer `.expert-tails`) via private Gufo fork
changes in `src/core/hip/expert_stream/store.{hpp,cpp}` and caller wiring in
`runtime/glm53_decode.{hpp,cpp}`.

Changes:
1. **Direct-to-slot demand reads**: read admitted misses straight into their
   target cache slot when `.expert-tails` is attached, during seeding, or when
   misses exceed `stage_rows`, avoiding 3× D2D staging copies on admission.
2. **Smaller read buffers & wider victim list**: `kReadBytes` `32 MiB → 8 MiB`
   (reclaims 192 MiB for the expert cache, +13–18 cached experts) and `kVictims`
   `32 → 128` with same-class eviction preference in `rebuild_victims`.
3. **Lower host/H2D overhead**: gate `split` H2D upload on `overlap != nullptr`;
   use `hipEventSynchronize` instead of CPU spin-wait when `n_tokens > 16`.
4. **Two-stage piece readiness (`gate+up` before `down`)**:
   `Store::Prepare(..., eager_pieces)` + `Store::WaitDeferred(stream)` splits
   demand/adopted phase tasks so `Prepare` returns as soon as `gate` and `up`
   pieces land, letting the GPU run `gate+up` while NVMe workers finish reading
   `down` in the background. `Decoder::Ffn` and `Decoder::PrepareExperts` pass
   `eager_pieces = 2` and call `WaitDeferred(stream_)` before launching `down`.

Verification:
- `expert_stream_test` and all 5 `glm53flash.*` tests pass; `clang-format`
  clean.
- Greedy 128-token MTP output on fitted-cache streamed `UD-Q3_K_XL` is
  bit-identical to E31.

ABBA `gufo bench` on fitted-cache streamed `UD-Q3_K_XL` (43-layer tails, 2 GiB
headroom, fresh process per arm, `accelerator-performance`):

| Benchmark | E31 Upstream | E32 Fork + Two-Stage | Delta |
| --- | ---: | ---: | ---: |
| MTP `pp2048` (tok/s) | 356.6 (`355.2, 358.0`) | **408.4** (`406.4, 410.5`) | **+14.5%** (+2.4% store, +11.9% two-stage) |
| AR `pp2048` (tok/s) | 370.7 (`370.6, 370.8`) | **413.4** (`419.9, 406.9`) | **+11.5%** |
| MTP `pp8192` (tok/s) | 455.5 (`455.2, 455.8`) | **477.7** (`477.8, 477.7`) | **+4.9%** |
| AR `tg128` (tok/s) | 14.89 (`14.89, 14.89`) | **14.93** (`14.93, 14.93`) | **+0.3%** |
| MTP `tg128` (after `pp2048`) | 47.03 (`47.33, 46.73`) | **47.84** (`48.36, 47.32`) | **+1.7%** |
| MTP `tg64` (after `pp8192`) | 43.09 (`40.52, 45.66`) | 43.66 (`45.11, 42.21`) | inconclusive (noisy) |

On the 128-token real-prompt MTP run, steady-state route hits rose from 94.0%
to 94.6%, reads dropped from 267.5 to 242.5 MiB/tok (-9.3%), and host wait
dropped from 49.39 to 46.52 ms/tok (-2.9 ms/tok).

## E33 — Prefill roofline wins: small-M Q8 tiling, Q8 K=128 WMMA, float4 mHC pre-norm, KDA intra occupancy

Kernel traces (`rocprofv3` with `GLM53_NO_GRAPH=1`) on resident `UD-Q2_K_XL`
(`pp2048` 559 tok/s, AR `tg32` 84% of 241 GB/s hardware ceiling) identified
four concrete prefill bottlenecks and one MTP `Q5_K` VGPR cliff:

1. **Small-M `dense_f16<Q8>` tiling (`kernels/rocm/glm53_dense_f16.hip.cpp`)**:
   - Narrow `Q8_0` projections (`hc_*_fn` `M=24`, `indexer` `M=32..128`,
     `ssm_beta` `M=64`, `ssm_f_a`/`ssm_g_a` `M=128`) launched only 16
     workgroups on 40 CUs at `256×128` tiling (188.1 ms total).
   - Added `dense_f16_small_q8_kernel` (`64×32` tile, 4 waves, 64–128
     workgroups, inactive waves skip weight load/WMMA while participating in
     LDS staging), cutting those 213 calls from 188.1 → 139.6 ms (-48.5 ms).
2. **`Q8_0` `K=128` WMMA with coalesced LDS epilogue (`glm53_dense_f16.hip.cpp`,
   `runtime/glm53_decode.cpp`)**:
   - Added `Q8K128` (`kBlockK=128`, 2 stages) so `ssm_f_b`/`ssm_g_b` (`K=128`)
     run on WMMA instead of scalar `GemmSmallKernel<true>`, with a wave-local
     LDS transpose epilogue over the dead `act` buffer so `M=8192` output
     writes are coalesced.
3. **`HcPreNormHalfKernel` `float4` + skip dead `xn_` (`glm53_ops.hip.cpp`,
   `runtime/glm53_decode.{hpp,cpp}`)**:
   - Vectorized `HcPreNormHalfKernel` loads/stores to `float4`/`uint2` and
     passed `xn = nullptr` in prefill when all downstream attention/dense-FFN
     projections consume `x_half_` via `DenseF16`, cutting `HcPreNormHalf` from
     99.0 → 68.7 ms (-30.3 ms).
   - Reverted a `float4` variant of `HcPostNormKernel` after ABBA showed higher
     VGPR pressure regressed MTP `tg128` (-0.96%) for only -1.7 ms on `pp2048`.
4. **`KdaIntraWmmaKernel` <32 KiB LDS & 8-wave Phase 3 (`glm53_kda_wmma.hip.cpp`)**:
   - Replaced `__shared__ float sG[64][129]` (33 KiB) with `sGref[128]` (512 B)
     reading L1-cached `gk_log2`, dropping LDS from 60.0 → 30.2 KiB (2 WGs/CU),
     and split Phase 3 `Aqk`/`Akk` WMMA across all 8 waves instead of 2,
     cutting `KdaIntraWmmaKernel` from 303.3 → 291.5 ms (-11.8 ms).
5. **Reverted**: half-splitting `Q5_K`/`Q4_K` in `split_gemv_kernel` dropped
   VGPRs from 74 → 62 (below the 64-VGPR cliff) but regressed MTP `tg128` from
   62.75 → 61.50 tok/s (-2.0%) due to doubling the `x` loop passes; reverted.

Verification:
- All 5 `glm53flash.*` unit tests pass; `git clang-format` clean.
- Greedy 64-token MTP output is bit-identical to baseline AR.

ABBA `gufo bench -p 2048 -n 128 -d 0` on resident `UD-Q2_K_XL` (fresh process
per arm, `accelerator-performance`):

| Benchmark | Baseline | E33 | Delta |
| --- | ---: | ---: | ---: |
| AR `pp2048` (tok/s) | 559.19 (`559.52, 558.85`) | **578.83** (`579.64, 578.03`) | **+3.51%** |
| MTP `pp2048` (tok/s) | 559.81 (`560.13, 559.49`) | **577.48** (`577.13, 577.84`) | **+3.16%** |
| AR `tg128` (tok/s) | 19.89 (`19.89, 19.89`) | **20.07** (`20.06, 20.07`) | **+0.90%** |
| MTP `tg128` (tok/s) | 62.75 (`62.76, 62.74`) | 62.35 (`62.36, 62.35`) | -0.63% |

## E34 — 2-query dense causal MLA prefill & exact FP32 tiled router SGEMM

Two more prefill wins from the E33 roofline trace:

1. **2-query-per-WG dense causal MLA prefill (`kernels/rocm/glm53_mla_wmma.{h,hip.cpp}`,
   `runtime/glm53_decode.cpp`, `tests/mla_wmma_test.cpp`)**:
   - Added `MlaAttnWmmaKernel2Q` (1024 threads = 32 waves/WG, sharing `Kn` and
     `Vt` across 2 adjacent causal queries via `__shfl_xor` partner exchange
     and reusing `Kn` as query 1's score-reduction buffer after QK so total LDS
     stays at 57,600 B).
   - Dispatched via `glm53_mla_attn_wmma_causal` when `n_ > kVerifyMax` and
     `(pos_ + n_) / kpool <= top_k / kpool` (all queries attend contiguous
     cells `[0, n_cells[t])`).
   - Matches 1-query `glm53_mla_attn_wmma` to `max_abs = 2.98e-8` (1 ULP) on
     odd `n = 19` including `nv = 0` and tile boundaries.
   - Cut 11-layer MLA prefill on `pp2048` from `221.0 → 184.0 ms` (-37.0 ms,
     -16.7%).
2. **Exact FP32 register-tiled router SGEMM (`kernels/rocm/glm53_ops.hip.cpp`)**:
   - An initial FP16-input/FP32-accum WMMA router (`GemmF32WmmaKernel`) caused
     a greedy token divergence at token 14 by flipping a borderline top-8
     expert selection; rejected.
   - Replaced it with `GemmF32TiledKernel` (exact FP32 `64×64×16` double-buffered
     LDS tile, `4×4` register micro-tile, 256 threads) for `type == 0, n > 16,
     K % 16 == 0`, cutting 42-layer router GEMM on `pp2048` from `88.2 → 68.8 ms`
     (-19.4 ms, -22.0%) with zero FP16 rounding.

Verification:
- All 5 `glm53flash.*` tests pass (including new `causal2q` case);
  `git clang-format` clean.
- Greedy 64-token MTP output is bit-identical to baseline AR.

ABBA `gufo bench -p 2048 -n 128 -d 0` on resident `UD-Q2_K_XL` (fresh process
per arm, `accelerator-performance`):

| Benchmark | E33 | E34 | Delta vs E33 | Cumulative vs pre-E33 |
| --- | ---: | ---: | ---: | ---: |
| AR `pp2048` (tok/s) | 579.00 (`579.62, 578.38`) | **587.94** (`588.04, 587.83`) | **+1.54%** | **+5.14%** |
| MTP `pp2048` (tok/s) | 577.09 (warm arm) | **586.06** (`585.68, 586.44`) | **+1.56%** | **+4.69%** |
| AR `tg128` (tok/s) | 20.04 (`20.02, 20.07`) | **20.06** (`20.07, 20.06`) | +0.09% | **+0.88%** |
| MTP `tg128` (tok/s) | 62.27 (`62.28, 62.26`) | 61.94 (`61.96, 61.93`) | -0.52% | -1.28% |

## E35 — BF16 weight support & session/scratch memory sweep

1. **BF16 dense weight & embedding support (`kernels/rocm/glm53_ops.hip.cpp`,
   `runtime/glm53_decode.cpp`, `runtime/glm53_model.cpp`)**:
   - Added `MatvecBF16BatchKernel<kN>` (`n <= 16`) and `GemmBF16TiledKernel`
     (`n > 16`, exact FP32-accumulated `64×64×16` register-tiled GEMM) for
     GGML `BF16` (type 30) weights, plus `kBF16` row dequantization in
     `Model::Embed`, enabling GLM-5.3-Flash finetune GGUFs (e.g. bartowski's
     Bartowski IQ3_XXS fine-tune) that keep KDA low-rank gates (`ssm_beta`,
     `ssm_f_a/b`, `ssm_g_a/b`) in BF16.
2. **FP16-only MLA KV cache for `n_head == 64` (`runtime/glm53_decode.{hpp,cpp}`,
   `kernels/rocm/glm53_ops.hip.cpp`, `continuation_adapter.cpp`, `runner.cpp`)**:
   - Dropped the duplicate FP32 `mla_cache_` allocation when `n_head == 64`
     (WMMA/causal/split-K attention only reads `mla_cache_f16_`), bumped
     `kMlaRows`/`kMtpMlaRows` prompt-cache `layout_version` to 2 with FP16 row
     bytes, skipped `glm53_to_half` in `FinishRestore`, and updated
     `CheckpointBytes` in `runner.cpp`.
   - Saves **768 MiB** at 32K context, **3.0 GiB** at 128K, and **6.0 GiB** at
     256K in session VRAM, and halves MLA KV rows in the prompt cache.
3. **FFN scratch arena aliasing & exact FP16 buffer sizing
   (`runtime/glm53_decode.cpp`)**:
   - Aliased FFN `gate`, `up`, `act`, and `y` (`~640 MiB` at `S=2048`) into the
     existing KDA/MLA scratch arena, and sized `x_half` and `mid_half` in
     `uint16_t` elements instead of `float` (`-80 MiB`).

Verification:
- All 5 `glm53flash.*` unit tests pass; `git clang-format` clean.
- Greedy 64-token MTP output on resident `UD-Q2_K_XL` is bit-identical to
  baseline AR.
- Measured session + scratch + prompt-cache delta on resident `UD-Q2_K_XL`
  (MTP, 32K ctx): **-1,361 MiB (-1.33 GiB)** freed at 32K context (up to
  **~6.7 GiB** at 256K context).

## E36 — FP16 indexer key/gate caches & KDA/MLA/FFN scratch aliasing

1. **FP16 indexer key & gate caches (`kernels/rocm/glm53_ops.{h,hip.cpp}`,
   `runtime/glm53_decode.{hpp,cpp}`, `continuation_adapter.cpp`, `runner.cpp`)**:
   - Converted `idx_keys_` and `idx_gates_` from FP32 to FP16 (`uint16_t*`),
     normalizing into `ik_` and converting via `glm53_to_half` on write, and
     unpacking to FP32 inside `KpoolPoolKernel` and `MlaCacheWritePosKernel` so
     the softmax pooling math stays exact FP32.
   - Updated `kIdxKeys`, `kIdxGates`, `kMtpIdxKeys`, `kMtpIdxGates` prompt-cache
     streams to `layout_version = 2` with FP16 row bytes and updated
     `CheckpointBytes` in `runner.cpp`.
   - Saves **192 MiB** at 32K context, **768 MiB** at 128K, and **1.5 GiB** at
     256K in session VRAM (and halves indexer row bytes in the prompt cache).
2. **Intra-arena KDA, MLA, and FFN scratch aliasing (`runtime/glm53_decode.cpp`)**:
   - Aliased non-overlapping buffers within the shared prefill scratch arena:
     - KDA: `g = q`, `o = k`, `gated = v` (dead after `conv_qkv`, `-192 MiB`).
     - MLA: `qa = lat`, `vout = qabs` (`qa` dead before `lat` write, `qabs` dead
       before `vout` write, `-256 MiB`).
     - FFN: `act = gate` (`SwigluKernel` is elementwise in-place, `-128 MiB`).
   - Shrinks the shared prefill arena from `~850 MiB` to `~640 MiB` (`-210 MiB`
     at `S = 2048`).

Verification:
- All 5 `glm53flash.*` unit tests pass; `git clang-format` clean.
- Greedy 64-token MTP output on resident `UD-Q2_K_XL` is bit-identical to
  baseline AR.
- Greedy 32-token MTP output on a 4,310-token prompt (exercising sparse indexer
  prefill and decode past 2,048 tokens) is bit-identical to E35 FP32.
- Measured session + scratch delta on resident `UD-Q2_K_XL` (MTP, 32K ctx):
  **-363 MiB** vs E35 (**-1,724 MiB / -1.68 GiB** combined E35 + E36 at 32K
  context; up to **~8.2 GiB** at 256K context).

## E37 — Bartowski IQ3_XXS fine-tune support (BF16 grouped, IQ3_S, Q4_0, mixed gate/up)

Enabled full AR and MTP serving for GLM-5.3-Flash finetune GGUFs with mixed
quant layouts (verified on `Bartowski IQ3_XXS`, 129.3 GiB):

1. **BF16 grouped matvec & GEMM (`kernels/rocm/glm53_ops.{h,hip.cpp}`,
   `runtime/glm53_decode.cpp`)**:
   - Generalized `MatvecBF16BatchKernel<kN>` and `GemmBF16TiledKernel` across
     `groups` (`glm53_matvec_grouped_bf16`) and routed `kTypeBF16` in
     `Decoder::Grouped` for BF16 `attn_k_b` / `attn_v_b` MLA projections.
2. **Native `IQ3_S` (`type 21`) & `Q4_0` (`type 2`) expert kernels
   (`kernels/rocm/glm53_expert_gemv.hip.cpp`,
   `kernels/rocm/glm53_routed_f16.{h,hip.cpp}`, `kernels/rocm/mmq/glm53_mmq.hip.cpp`,
   `extension.cmake`, `tests/expert_gemv_test.cpp`, `tests/mmvq_typed_test.cpp`)**:
   - Added `Format<21>` (`IQ3_S`, 110 B/block, `iq3s_grid[512]`) to both
     `glm53_gemv_experts` and `glm53_routed_f16`, and `Format<2>` (`Q4_0`,
     144 B per 256-element tile) to `glm53_gemv_experts` for streamed MTP
     `blk.45` routed experts.
   - Instantiated `Q4_0` and `IQ3_S` in `gufo_glm53flash_mmq`.
   - Verified `IQ3_S` in `glm53flash.expert_gemv` and `glm53flash.mmvq_typed`
     against CPU `DequantizeIQ3_S` (`routed f16 pair` `1.24e-3`, `single`
     `3.48e-4`).
3. **Mixed gate/up expert quant types (`runtime/glm53_decode.cpp`)**:
   - Added unfused gate + up + `glm53_swiglu` paths in both `RoutedF16` and
     `ExpertGemv` when `ffn_gate_exps.type != ffn_up_exps.type` (e.g.
     `IQ3_XXS` gate + `IQ4_XS` up in `blk.3..10`), keeping `combine_w =
     weights_`.

Verification (`Bartowski IQ3_XXS`, `--stream-experts` + 59.93 GiB
`.expert-tails`, 32K ctx, `accelerator-performance`):
- All 5 `glm53flash.*` unit tests pass; `git clang-format` clean.
- 64-token greedy MTP output is bit-identical to AR.
- Expert cache caches ~10,660–10,812 experts (~103.5–104.8 GiB, ~87% hit rate)
  in ~21 s; `gufo bench -p 2048 -n 128 -d 0`:
  - AR: `pp2048` **439.1 tok/s**, `tg128` **13.85 tok/s**
  - MTP: `pp2048` **416.8 tok/s**, `tg128` **41.74 tok/s** (3.01× over AR)

## E38 — Wave32 BF16 decode, BF16 WMMA prefill, & narrow-M F32 `hc_*_fn` GEMM

Targeted the three largest bottlenecks from a `rocprofv3` kernel trace of
`Bartowski IQ3_XXS` (`--stream-experts`):

1. **Wave32 BF16 matvec (`kernels/rocm/glm53_ops.hip.cpp`)**:
   - Added `MatvecBF16WaveKernel<kN>` (1 wave32 per row, 8 rows per 256-thread
     WG, vectorized `uint4` BF16 loads, warp-shuffle reduction with zero LDS or
     barriers), dispatched when `M * groups > 128 || K < 1024` (covering
     `attn_k_b`, `attn_v_b`, `ssm_f_b`, `ssm_g_b`, `indexer.attn_q_b`,
     `attn_kv_a_mqa`; small-M wide-K layers keep 256 threads/row).
   - Previously `MatvecBF16BatchKernel` took `256.5 ms` (`15.5%`) of `tg64` MTP.
2. **BF16 WMMA prefill (`kernels/rocm/glm53_dense_f16.hip.cpp`,
   `runtime/glm53_decode.cpp`)**:
   - Added `BF16` (`type 30`, `kBlockK = 128`, 16-byte aligned `uint4` loads)
     to `glm53_dense_f16` and `DenseF16`, moving 214 prefill calls (`attn_k_b`,
     `attn_v_b`, `attn_kv_a_mqa`, `ssm_f_a/b`, `ssm_g_a/b`, `indexer.attn_k/q_b`;
     previously `468.2 ms` on scalar `GemmBF16TiledKernel`) onto RDNA 3.5 WMMA
     and enabling `HcPreNormHalfKernel` dead-`xn_` skipping on all 34 KDA layers.
3. **Narrow-M exact FP32 GEMM + FP16 `flat_half` (`kernels/rocm/glm53_ops.{h,hip.cpp}`,
   `runtime/glm53_decode.cpp`)**:
   - Added `GemmF32NarrowKernel<kXHalf>` (`32×32×16` double-buffered LDS tile,
     64 threads/WG, exact FP32 weights/accum) for `M <= 32, K % 16 == 0`
     (`hc_attn_fn`, `hc_ffn_fn`, `indexer.proj`) and enabled `HcFnAcceptsHalf`
     so `HcPostNormKernel<true>` writes FP16 `flat_half` for F32 `hc_*_fn`.

Verification:
- All 5 `glm53flash.*` unit tests pass; `git clang-format` clean.
- 64-token greedy MTP output on `Bartowski IQ3_XXS` is
  bit-identical to E38 AR.

ABBA `gufo bench -p 2048 -n 128 -d 0` on `Bartowski IQ3_XXS`
(`--stream-experts` + `.expert-tails`, 32K ctx, fresh process per arm,
`accelerator-performance`):

| Benchmark | E37 | E38 | Delta |
| --- | ---: | ---: | ---: |
| MTP `tg128` (tok/s) | 41.92 (`42.35, 41.49`) | **48.02** (`47.73, 48.30`) | **+14.54%** |
| MTP `pp2048` (tok/s) | 422.30 (`430.52, 414.08`) | **458.07** (`459.49, 456.65`) | **+8.47%** |
| AR `tg128` (tok/s) | 13.80 (`13.77, 13.83`) | **14.75** (`14.73, 14.77`) | **+6.88%** |
| AR `pp2048` (tok/s) | 435.22 (`431.66, 438.78`) | **470.82** (`467.63, 474.00`) | **+8.18%** |

## E39 — Sampled MTP drafts (p/q), penalty-aware drafts, draft width from measured costs

Served mixed corpus of BACKLOG.md (nine cases, 256 tokens, greedy and
`temperature 1.0`, `min_p 0.05`, seed 1234), streamed
`Bartowski IQ3_XXS` with tails, a fresh server per arm,
aggregate tok/s.

**Sampled drafts with p/q acceptance** (backlog item 1,
`runtime/glm53_mtp_sampling.hpp`, after Gufo's Qwen3.8 Flash-Next
`mtp_sampling.hpp`). A sampled request draws each MTP draft from q, the
request's sampling transform (penalties, temperature, top-k/p, min-p) of the
MTP head's 64 largest logits, with an independent proposal stream seeded
from the request RNG. Verification accepts with `u * q(d) < p(d)` and on
rejection draws from `max(p - q, 0)`; p is the full-row distribution AR
draws from. Emitted tokens keep p's distribution, but a seed no longer
reproduces AR's sampled reply, only the same configuration's
(`tests/mtp_sampling_test.cpp`: emitted-token total variation against p
0.001-0.011 over 200K draws, four sampler configurations, three draft
distributions, 8 and 64 candidates). Draws stay on the host: the verify loop
spends ~0.7 ms a row there against ~15 ms a row of GPU pass (below), so moving
them to the device (item 9) is worth little here and is not done.
`GLM53_SAMPLED_DRAFTS=0` restores argmax drafts.

ABCCBA, 2 drafts, `GLM53_DRAFT_MIN_P` 0.7 rule (A argmax, B p/q):

| Arm | Greedy | Sampled |
| --- | ---: | ---: |
| A argmax | 21.56, 21.59 | 20.40, 20.36 |
| B p/q | 21.58, 21.60 | 21.52, 21.53 |

Sampled +5.6% (story 15.8 -> 17.5, explain 20.3 -> 23.8 tok/s); greedy
replies identical to AR in every arm, B's sampled replies identical between
its runs. Kept as the default.

**Penalty-aware deterministic drafts** (item 5). Greedy requests whose choice
is not the raw argmax (repetition/frequency/presence penalties, grammar,
reasoning budget, `top_k 1`) draft the request's own choice among the 64
candidates, grammar included, instead of `glm53_draft_argmax`. Sampled
requests get penalties through q. Replies unchanged by construction; the
corpus has no penalized case, so no timing.

**Draft width from measured costs** (item 2,
`runtime/glm53_draft_policy.hpp`). Per session, acceptance is calibrated by
draft confidence (argmax: the head's top probability; sampled: q of the
draw), and after each draft step the policy drafts another only while that
raises the cycle's expected tokens per millisecond, then verifies the best
prefix. Costs measured with `GLM53_POLICY_TRACE=1` (median ms, cap 6):

| Verify rows | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| GPU pass | | 86.3 | 101.2 | 115.3 | 130.8 | 146.4 | 160.5 | 185.5 |
| Pass + host verify + keep | 69.2 | 87.6 | 103.3 | 117.9 | 134.2 | 149.6 | 165.0 | 187.4 |

A draft step costs 5.4 ms. Each verify row routes to its own experts, so width
costs ~15 ms a row (+27% for the first draft); one draft pays only above ~35%
acceptance. A first version learned the costs online; its widths then
depended on timing and seeded sampled replies no longer replayed, so the
table is fixed (`GLM53_POLICY_COSTS` overrides, `GLM53_POLICY_ONLINE=1`
learns). With a zero-draft gate (skip drafting while the recent first-draft
acceptance is below break-even, probing every fourth step) BDDB gave greedy
21.53/21.59 (B) vs 21.52/21.51, sampled 21.60/21.47 vs 19.09/19.10: the gate
drafted 48 times in story's 256 tokens and cut story and explain by a
quarter, while math (+12%), summarize (+9%) and code (+4%) gained from the
width choice. The gate is off by default (`GLM53_POLICY_SKIP=1`).

Without the gate, policy with cap 4 (E) against B (2 drafts, `min_p` 0.7),
BEEB: greedy 21.54/21.62 vs 22.35/22.32 (+3.6%), sampled 21.59/21.39 vs
21.55/21.51 (unchanged). Greedy replies identical to AR, E's sampled replies
identical between runs. Kept: the policy is the default and `--mtp-drafts`
now defaults to 4 (the cap).

## E40 — Expert-store read concurrency and staged reads with tails

Backlog items 3 and 4, on E39's default (policy, cap 4), same corpus and
host. Two knobs in the Gufo fork's store (`f6d18a1`):
`GUFO_EXPERT_READ_WORKERS` (readers, 1-8, default 8) and
`GUFO_EXPERT_STAGE_TAILS=1` (stage the first demand rows with tails attached
instead of reading them straight into their cache slots; ds41 E120 found
staging faster). Order W8 W4 S S W4 W8; replies identical in every arm.

| Arm | Greedy | Sampled | Read wait (ms/token) | Seed |
| --- | ---: | ---: | ---: | ---: |
| 8 readers | 22.34, 22.38 | 21.54, 21.57 | 4.89 | 26.6, 22.9 s |
| 4 readers | 22.39, 22.51 | 21.63, 21.66 | 5.47 | 22.7, 20.8 s |
| staged, 8 readers | 22.06, 22.06 | 21.32, 21.34 | 4.88 | |

Four readers (about two in flight on the 990 PRO, where `fio` showed random
reads capped at 4.91 GB/s from depth 4) read 9% fewer bytes a token (fewer
speculative prefetch reads finish) and decode +0.4%, inside the noise; the
seed is ~12% faster, also noisy (the 8-reader seeds differ by 4 s). Warm
decode waits ~5 ms a token on reads, so concurrency cannot move it much.
Kept as an environment setting for this host's drives, not a default: the
best count is the drive's, not the model's. Staging with tails is 1.4%
slower: direct-to-slot reads stay.

## E41 — MTP acceptance on base GLM-5.3 Flash and on Bartowski IQ3_XXS

Backlog item "Base vs Bartowski IQ3_XXS MTP acceptance": E39's defaults, same
corpus, base `UD-Q3_K_XL` (tails) against Bartowski `IQ3_XXS`. Accepted drafts
over drafts verified:

| Model | Greedy, all | Greedy, story + roleplay | Sampled, all | Sampled, story + roleplay |
| --- | ---: | ---: | ---: | ---: |
| Bartowski IQ3_XXS | 74.1% | 56.5% | 74.5% | 55.6% |
| Base | 73.3% | 54.2% | 74.0% | 52.3% |

Bartowski IQ3_XXS's `blk.45` predicts Bartowski IQ3_XXS as well as base's
predicts base; prose drafts poorly on both. The head is not mismatched to the
finetune, so refitting it to Bartowski IQ3_XXS's hidden states has no gap to
close; only training it on more prose could raise prose acceptance. The
Bartowski IQ3_XXS default run reproduced E39's replies (22.28 greedy, 21.72
sampled tok/s).

## E42 — Seed ranking from routing traces

Backlog item "Seed ranking from routing traces". A
`GLM53_EXPERT_HISTOGRAM_V1` from a `GLM53_EXPERT_TRACE` run of an 18-case
corpus disjoint from the evaluation one (decode and verify routes weighted 16,
prompt routes 1; 12,094 of 12,096 experts routed), installed as
`MODEL.gguf.expert-histogram`. URRU on the evaluation corpus, E39 defaults:

| Arm | Greedy | Sampled | Seed | Route hits (end) |
| --- | ---: | ---: | ---: | ---: |
| Unranked | 22.34, 22.32 | 21.59, 21.52 | 10,666 experts, 25 s | 98.7% |
| Ranked | 19.38, 19.38 | 18.93, 18.92 | 10,744 experts, 39 s | 98.5% |

Replies identical. The ranked seed is 13-15% slower on every case, greedy
and sampled alike, while the hit rate ends within 0.2 points; a uniform loss
of that size does not look like misses.
Unverified suspicion: slot placement (the ranked seed spreads each layer's
experts over the cache's chunks, the unranked one interleaves them). Not
kept; no histogram is shipped or installed. Worth explaining before any
other change of cache order or placement.

## E43 — Draft screening head (2-bit head copy, exact top-128 rerank)

Backlog item "Cheaper draft head", after ds41 E139. At scratch creation the
Q8_0 output head (154,880 x 4,096, ~674 MB) is quantized on the GPU into a
draft-only copy: per 64 weights an FP16 scale `max|w| / 3` and 2-bit codes
for `(2c - 3) * s` (~178 MB, taken from the expert cache budget). An MTP
draft step scores every row with it (`ScreenGemvKernel`, one wave32 a row),
radix-selects the 128 largest scores in one block (`ScreenTopKernel`) and
re-scores those rows exactly with the Q8_0 head (`ScreenRerankQ8Kernel`);
128 (id, logit) pairs reach the host instead of the 620 KB row, and argmax,
sampled and penalty-aware drafts all draw from them (the sampled drafts' q
uses their 64 largest). `tests/screen_head_test.cpp` checks the screen
scores against a host decode (4.8e-6 relative), the selection against the
host top-128 and the re-scores against exact Q8_0 dots.
`GLM53_DRAFT_SCREEN=0` drafts from the full head.

FSSF (F full head, S screen), E39 defaults: greedy 22.22/22.36 vs
23.17/23.24 (+4.2%), sampled 21.70/21.47 vs 22.30/22.36 (+3.6%); acceptance
74.3% vs 74.1% over ~3,240 drafts; greedy replies identical, each
configuration's sampled replies identical between its runs. A draft step
falls from 5.4 to 3.55 ms (`GLM53_POLICY_TRACE`). Kept as the default.

## E44 — Eviction rules on a served routing trace

Backlog item "Eviction policy". `tools/expert_stream/evict_sim.py` on the
evaluation corpus's `GLM53_EXPERT_TRACE` (E39 defaults, 103.5 GiB cache):

| Rule | Decode misses | Simulated decode stall |
| --- | ---: | ---: |
| Old decayed score | 2.45% | 48.6 s |
| LRU | 2.24% | 44.6 s |
| Store's `classlru` (half-life 2048, prefill uses, clock 16, cap 256, recent 16) | 2.17% | 43.2 s |
| half-life 512 / 8192 | 2.16% / 2.20% | 42.8 / 43.6 s |
| no recent-rows bonus | 2.27% | 45.4 s |
| use cap 4 | 2.16% | 42.9 s |
| prefill routes not counted | 2.47% | 47.8 s |
| Belady (offline optimum) | 0.75% | 15.3 s |

The store's rule is within 0.6% of every online variant tried; the gap to
Belady (as in ds41 E92) needs foresight no rule here has. No change.

E43 addendum: with the screen a draft step costs 3.55 ms; giving the width
policy that cost (`GLM53_POLICY_COSTS`, verify costs unchanged) kept greedy
(23.24/23.24 vs 23.25/23.26) and lost sampled (22.71/22.36 vs 22.07/22.03,
-1.7%), so the table keeps 5.4 ms, which drafts less deeply.

## E45 — Where a verify row's cost goes

Backlog item "Verify-width GEMVs". Served, a verify pass costs ~16-18 ms more
per row (E39). From the evaluation trace, rows of one pass share experts:
8.0 distinct routed experts per layer at 1 row, 13.5 at 2, 18.2 at 3, 23.8
at 4, 44.6 at 8; at 12.1 MB an expert and 241 GB/s that is ~9.7 ms of expert
bytes per extra row. `rocprofv3` kernel traces of `gufo bench` tg64 (AR,
and MTP with 3 fixed drafts; prompt-lookup copies also make 8-row passes)
put the rest outside the large kernels:

| Kernel | 1 row | 4 rows | 8 rows |
| --- | ---: | ---: | ---: |
| Q8_0 dense GEMV (`gemv`/`split_gemv` 8,8) | 200.6 us | 210.5 us | 251.3 us |
| IQ3_XXS gate/up experts | 305.5 us | 643.9 us | 895.8 us |

Dense Q8_0 costs 1.05x at 4 rows and 1.25x at 8 (ds41 E133: 1.07x, 1.10x);
the grouped expert GEMV grows slower than its distinct experts (2.1x the time
for 3x the experts at 4 rows, 2.9x for 5.6x at 8). Small compute-bound
kernels grow nearly linearly: per pass, BF16 wave matvecs 2.8 -> 6.4 ms, KDA
decode 1.4 -> 3.2 ms, F32 wide matvecs 2.1 -> 3.8 ms. The served excess over
expert bytes is therefore mostly the store's reads for the extra rows' experts
that miss, not GEMV width. No kernel change; the small kernels join the
backlog's BF16 item.

## E46 — Longer streamed prompt passes; wider copy verification not done

Backlog item "Larger prompt passes when streamed" (ds41 E134 moved to
4,096-row passes): streamed passes here are already 8,192 tokens in 2,048-row
slices (E17). `GLM53_STREAMED_PASS=16384` against the default, `gufo bench -p
16384 -n 16`, ABBA: prefill 502.3/503.5 vs 511.1/509.7 tok/s (+1.5%), the
decode after it 13.51/13.56 vs 13.41/13.38 tok/s (-1.0%, the longer pass's
scratch comes out of the expert cache). Not changed; the variable stays for
experiments.

Backlog item "Wider verification for prompt-lookup copies" (ds41 E15, 16
rows): not done. Thirty kernel choices in the decoder key on `n <= kVerifyMax`
so that verify rows run decode's arithmetic (E12); rows 9-16 would take the
prompt kernels and greedy replies could change, unless every decode GEMV
gains 16-column variants. KDA rollback would also need eight more state
snapshots per layer (34 x 8 x 4 MiB, ~1.06 GiB of expert cache). The gain is
limited to verbatim copies longer than seven tokens: at ~15 ms a verify row
(E39), a fully accepted 16-row copy gives ~53 tok/s against ~43 for two 8-row
passes.

## E47 — BF16 wave matvec: already at bandwidth

Backlog item "`attn_v_b` BF16 matvec". Its 95 us (~177 GB/s) predates E38's
wave32 BF16 kernel: in an AR kernel trace (`gufo bench` tg64) the two
64-group projections now take 71-74 us a call, ~236 GB/s for 16.8 MB. A
variant that staged each block's shared x in LDS (keeping every bit, checked
by the new `tests/bf16_wave_test.cpp` host emulation of the kernel's fmaf
order and shuffle reduction) moved the per-pass BF16 total 2,819 -> 2,875 us:
reverted, the test kept. The multi-row growth of the small kernels (E45)
stays as measured.

## E48 — mHC coefficients fused into the pre-norm launch

Backlog item "Fewer launches". `HcPreNormHalfKernel` now computes its token's
mHC coefficients (`pre`, `post`, `comb`, through the same device function as
`HcCoeffsKernel`) in thread 0 and shares `pre` through LDS: one launch less
per mHC step, ~92 a token. `tests/hc_fused_test.cpp`: pre, post, comb, xn and
the FP16 copy bit-identical to the two launches for 1, 3, 8 and 37 tokens.
AR `gufo bench -p 512 -n 128`, ABBA: 14.905/14.913 vs 14.934/14.954 tok/s
(+0.24%). Kept. The other ~1,170 launches a token run between the expert
store's per-layer host syncs, where no HIP graph is captured; capturing the
segments between syncs is the remaining lever (backlog).

## E49 — Learned acceptance model for the draft width policy

Backlog item "Learned acceptance head" (ds41 E11). GLM's MTP head ships no
acceptance head, so the model is fitted here. `GLM53_ACCEPT_TRACE=1` logs, for
each verified draft, its confidence (E39's policy feature), the head's top two
probabilities and entropy over its candidates, its depth in the cycle, the
target's top probability and entropy at the anchor, and whether it was accepted.
Served Bartowski IQ3_XXS traces, E39 defaults: the 18-case corpus of E42 (6,963
drafts) to fit, the 9-case evaluation corpus (3,021) to test. Logistic
regression (`DraftPolicy::LearnedAcceptance`) on confidence, top two
probabilities, entropy and depth; the anchor's features and a running acceptance
average added nothing on the test set and are not used.

| Test set | AUC, confidence | AUC, E39 bins | AUC, model | Log loss, bins | Log loss, model |
| --- | ---: | ---: | ---: | ---: | ---: |
| Greedy (1,473 drafts) | 0.882 | 0.833 | 0.889 | 0.359 | 0.319 |
| Sampled (1,548 drafts) | 0.817 | 0.779 | 0.874 | 0.393 | 0.333 |

Depth is what the bins miss: greedy drafts of confidence 0.6-0.8 are
accepted 62% at depth 0, 52% at 1, 49% at 2 and 36% beyond; sampled drafts
of q 0.2-0.4 48%, 33%, 10%. For sampled drafts the head's own top
probability predicts better than q of the draw.

Served, E43 defaults against the model for both modes (`GLM53_ACCEPT_MODEL`),
ABBA:

| Arm | Greedy | Sampled |
| --- | ---: | ---: |
| A bins | 23.11, 23.30 | 22.53, 22.30 |
| B model | 23.50, 23.46 | 22.19, 22.19 |

Greedy +1.2% (both B runs above both A runs; replies identical to AR,
1,463 drafts verified against 1,572 for 1,146 vs 1,160 accepted: fewer
wasted rows). Sampled -1.0%, the same as ds41 E11; its replies change with
the widths, and on the one case whose reply is the same in both (JSON) B
is slower (26.46/26.94 vs 27.33/27.34). The model is the default for
deterministic requests (greedy requests now draft through the candidate
picker, which yields the argmax), sampled requests keep the bins;
`GLM53_ACCEPT_MODEL=0` turns it off, `=all` applies it to sampled
requests too. `tests/mtp_sampling_test.cpp` checks the model's direction.

## E50 — Read path: per-drive measurement, tails share 0.566

Backlog item "Read path". The fork's store (`0a1b6e8`) now logs per drive,
each interval, the read rate while busy, the busy share of wall time, the
reads in flight while busy and the read size, and the prefetched bytes no
prepare used. Served mixed corpus, E49 defaults, decode intervals:

| Drive | GB/s while busy | Busy | In flight | Read | MiB/token |
| --- | ---: | ---: | ---: | ---: | ---: |
| 990 PRO (GGUF heads) | 6.04 | 24.4% | 2.49 | 1.74 MiB | 42.4 |
| KIOXIA (tails) | 4.63 | 31.4% | 3.15 | 1.74 MiB | 42.4 |

Demand reads wait 7.1 ms a token (of ~43), the store's route wait is
21 ms (the host waiting on the GPU, not idle). Three findings against the
earlier picture: the model drive is not at E40's 4.91 GB/s cliff (2.5 reads
in flight); the tails drive is the slower one and bounds each miss; dropped
prefetch is 0.01 MiB a token, so prefetch wastes nothing. Both drives idle
~70% of the time: the wait is misses on the critical path, not bandwidth.

Tried and not kept:
- **Predict every layer** (`GLM53_PREDICT_ALWAYS=1`; decode predicts the
  next layer only after a layer that missed, E14/E16). Prefetched share 45%
  -> 66%, read wait 7.05 -> 5.75 ms, but 18% more bytes and 1.1 ms more
  route wait for the extra router passes: greedy 23.41 -> 23.04, sampled
  22.63 -> 21.96 (one pair, stopped). The knob stays.
- **One read for an expert's adjacent gate and up tails** (store change,
  reverted): tails reads 1.74 -> 2.64 MiB, the KIOXIA's rate unchanged
  (4.55 vs 4.63 GB/s), read wait unchanged, greedy 23.41 -> 23.11 (one
  pair, stopped; replies identical).

Kept: **tails repacked at head share 0.566** (`pack_expert_tails.py --head
0.566`, 52.0 GiB, from 0.5), which balances the two drives' rates. ABBA,
fresh server per arm, swapping the tails link:

| Arm | Greedy | Sampled | Read wait (ms/token) |
| --- | ---: | ---: | ---: |
| A head 0.5 | 23.42, 23.48 | 22.78, 22.24 | 7.06, 7.10 |
| B head 0.566 | 24.05, 24.03 | 22.68, 22.63 | 6.45, 6.44 |

Greedy +2.5%, sampled +0.6% (A's runs differ by 2.4%, B lies between
them); drives busy 27.1% and 25.2%; replies identical in all four arms,
greedy and sampled. The corpus runs its sampled pass after the greedy one on
the same prompts, so sampled finds their experts cached: it reads 54 MiB a
token against 85 and waits 4.6 ms against 7.0, and the split saves it
0.33 ms a token against 0.45 for greedy (under 1% expected). Read-path
experiments should run the sampled pass cold. The
share is this host's (drive rates), not the model's; the packer's default
stays 0.5.

## E51 — E42 explained: blk.45 experts resident, ranked seeds

Backlog item "Explain E42's ranked-seed slowdown". The fork's store
(`5e72071`) now logs each interval at layer 0 (the last layer's deferred
prepares had skipped it, which is why E42's ranked runs logged nothing) and
the layers with the most missed routes a token. Served mixed corpus, E50
defaults (blk.45 streamed as store layer 42):

| Seed | blk.45 misses a token | Read wait | MiB read a token | Greedy | Sampled |
| --- | ---: | ---: | ---: | ---: | ---: |
| Unranked | 0.5-0.9 | 6.6 ms | 85 | 23.81 | 22.83 |
| E42 histogram | 5-7 | 10.1 ms | 112 | 20.61 | 19.85 |

E42's histogram covered only blk.3-44: the converter dropped store layer 42.
A ranked seed gives each ranked expert protected uses, so blk.45's experts,
unranked, were the cheapest victims: each draft step re-read 5-7 of them,
serially, on the critical path, in every case alike. Even unranked, blk.45
was the layer that missed most: drafting runs it at every step, and E31 had
streamed it for 3.4 GiB of cache on a `gufo bench` result.

**blk.45 experts resident.** A 42-layer tails file (head share 0.566)
keeps them resident; the cache shrinks from 103.3 to 99.8 GiB. ABBA,
unranked:

| Arm | Greedy | Sampled | Read wait |
| --- | ---: | ---: | ---: |
| A streamed | 23.92, 23.95 | 23.04, 22.59 | 6.56, 6.59 ms |
| B resident | 24.38, 24.38 | 22.99, 22.93 | 6.01, 6.02 ms |

Greedy +1.9%, sampled +0.3% (its pass runs on a warm cache, E50); replies
identical. Now the default: blk.45 streams only with a 43-layer tails file,
and `pack_expert_tails.py` packs 42 layers unless `--mtp`.

**Ranked seeds with blk.45 resident.** One arm each against B (two ranked
runs of our histogram), replies identical:

| Seed | Greedy | Sampled | Read wait | MiB a token |
| --- | ---: | ---: | ---: | ---: |
| Unranked (B) | 24.38, 24.38 | 22.99, 22.93 | 6.0 ms | 82 |
| Our routing histogram (E42's) | 25.10, 25.01 | 23.58, 23.82 | 4.5 ms | 61 |
| Public base imatrices (E11's merged) | 24.91 | 23.74 | 4.8 ms | 64 |
| Bartowski imatrix | 24.99 | 23.87 | 4.6 ms | 62 |

Every ranking gains ~2.5-3.5% over none. Offline, seeding 86% of the trunk
experts covers 94.8% of the evaluation corpus's decode routes by our histogram,
92.0% by the base imatrices, 90.4% by the Bartowski IQ3_XXS imatrix (97.4% by
the corpus's own); the Bartowski IQ3_XXS imatrix agrees more with the base one
(median per-layer Spearman 0.62) than with Bartowski IQ3_XXS's decode routing
(0.34), as an imatrix counts prompt routes of calibration text. Served, eviction
evens the rankings out; what they share is a seed with protected uses. Our
histogram is installed on this host (decode routes weigh 16, from the 18-case
corpus of E42); `tools/glm53/trace_histogram.py` builds one from
`GLM53_EXPERT_TRACE` files and keeps every streamed layer, and the loader now
skips histogram lines of blocks the store does not stream instead of rejecting
the file. Against E50's default (blk.45 streamed, unranked): greedy +4.8%,
sampled +2.7%.

## E52 — Graph capture between store syncs: nothing to capture

Backlog item "Graph-captured segments between store syncs". `rocprofv3
--kernel-trace --hip-runtime-trace` of streamed AR `gufo bench -p 512 -n 64`
(E51 defaults): each gap before a kernel is host-bound when the kernel's
launch call returned after the previous kernel ended, otherwise the GPU had
the work queued. Last 32 tokens:

| Gap | Host-bound | GPU-side |
| --- | ---: | ---: |
| < 3 us | 0 | 1.55 ms a token (801) |
| 3-20 us | 0.003 ms | 1.96 ms (279) |
| 20-200 us | 0.22 ms | 0.01 ms |
| > 200 us | 2.53 ms (store waits) | |

A graph only removes host submission, ~0.2 ms a token outside the store's
waits (0.3%): not done. The 3-20 us gaps are on one stream (not side-stream
event waits) and ~1 ms a token of them is a 6.7 us pause after each
`gemv_kernel<8,8>` (Q8_0 dense GEMV, ~150 a token), against ~2 us after
other kernels. By duration: kernels of 60 us or more are followed by
6.6-8.1 us, shorter ones by ~2 us, whatever their grid: a lead for the
kernels, in the backlog.

## E53 — Cache-sized chunks for GLM's dense prefill shapes: no change

Backlog item "Last-level-cache chunking". `dense_f16_kernel` already orders
its workgroups by ds41 E108's rule (`dense_chunks`, ported with the kernel
in E2): weights over 32 MiB run in 5 MiB row chunks when the batch's
activations stay under 8 MiB, or over 12 MiB of token tiles when the
weights reach 64 MiB. At GLM's 2,048-row streamed slices the FP16
activations are 16 MiB, so the 34 MiB KDA projections keep one sweep per
tile. `GLM53_DENSE_ORDER="R,T"` (new, experiments) forces R MiB row chunks
over T MiB of tiles for every weight over 32 MiB. `rocprofv3` kernel traces
of streamed `gufo bench -p 4096 -n 1`, dense kernels summed, in run order:

| Run | Dense total | Q8_0, grid 1,024 | Q6_K, grid 256 | pp4096 |
| --- | ---: | ---: | ---: | ---: |
| default | 2,889 ms | 757 | 171 | 482.9 tok/s |
| 5 MiB x all tiles | 2,949 ms | 681 | 279 | 486.4 |
| 5 MiB x 12 MiB | 2,734 ms | 646 | 192 | 496.1 |
| 10 MiB x all tiles | 2,976 ms | 724 | 232 | 487.3 |
| 5 MiB x 12 MiB | 2,741 ms | 644 | 195 | 496.7 |
| default | 2,685 ms | 645 | 172 | 493.2 |

The first default run was slow (its large Q8_0 shape 757 against 645 ms
later); repeated, the default matches forced chunking on Q8_0 and is faster
on Q6_K. No change.

## E54 — Prefill and decode traces after E53

Served streamed Bartowski `IQ3_XXS` (MTP on, seeded cache, fresh server), one
9,985-token real-text prompt and one generated token: 426.7 tok/s clean,
423.4 under `rocprofv3 --kernel-trace`. Prompt-pass window, 23.7 s:

| Part | Time | Share |
| --- | ---: | ---: |
| GPU idle, expert reads (drives busy ~30% of wall, 2-10 MiB read a token) | 3.1 s | 13% |
| Routed experts: IQ3_XXS gate/up pair ~26 TFLOPS, IQ3_XXS down ~25, IQ4_XS down ~16 | 7.3 s | 31% |
| Dense FP16 (Q8_0, BF16, Q6_K weights) | 6.3 s | 27% |
| MLA attention and k-pool scores | 2.1 s | 9% |
| KDA (intra, fused h, prep, conv, out) | 2.4 s | 10% |
| FP32 GEMMs (router, indexer, `hc_*_fn`; E34 keeps them FP32) | 1.5 s | 6% |
| mHC norms, MoE combine, SwiGLU, copies | 1.5 s | 6% |

(Kernel times overlap on the side stream, so the rows sum past the window.)
`gufo bench -p 4096` is not representative of real prompts: its synthetic
prompt routes each layer to 169 distinct experts (633 64-slot tiles per
4,096 tokens) against ~282 for real text, so its routed kernels run at ~12
TFLOPS and the profile shifts toward them.

Decode (E52's AR trace, same defaults): the Q8_0 and BF16 GEMVs read
220-236 GB/s against the 241 GB/s ceiling; what remains is the expert read
wait (~4.5 ms a token with MTP, backlog item 1) and the pause after long
kernels (~1 ms a token, item 2).

Ceilings, measured with a standalone microbenchmark (`hipcc`, the
extension's dense and routed kernel sources, random weights): a WMMA-only
FP16 loop sustains 53.5 TFLOPS at 8-16 waves per CU (41.4 at 4); reads
reach 240 GB/s; hipBLAS `GemmEx` FP16 runs 5.1 TFLOPS at 4096^3 and 8192^3
(no tuned gfx1151 solution in this build), so it is no reference. Dense
kernel at 2,048 tokens, FP16 x:

| Shape | Type | m x k | TFLOPS |
| --- | --- | --- | ---: |
| KDA q/k/v | Q8_0 | 8,192 x 4,096 | 35.7 |
| KDA out | Q8_0 | 4,096 x 8,192 | 34.4 |
| MLA q_b | Q8_0 | 16,384 x 1,536 | 35.0 |
| MLA out | Q6_K | 4,096 x 16,384 | 30.0 |
| MLA q_a | Q8_0 | 1,536 x 4,096 | 28.4 |
| Shared gate/up | Q8_0 | 2,048 x 4,096 | 27.4 |
| Shared down | Q8_0 | 4,096 x 2,048 | 30.4 |
| Dense FFN gate / up / down | Q6_K / Q8_0 | 12,288 x 4,096 | 32.2 / 34.4 / 34.5 |
| KDA f_b / g_b | BF16 | 8,192 x 128 | 11.8 |

Routed kernel, 2,048 tokens, 288 experts, uniform routes against the 42
layers' routes of a real slice (339 against 420 tiles on average):

| Projection | Uniform | Real |
| --- | ---: | ---: |
| IQ3_XXS gate/up pair | 33.1 | 30.5 |
| IQ3_XXS down | 31.6 | 28.7 |
| IQ3_S down | 28.3 | 25.6 |
| IQ4_XS down, or up alone | 19.3 | 16.6 |

So the dense and IQ3 routed kernels run at 55-67% of the WMMA peak, level
with ds41's (PREFILL.md: routed 20-24, dense 28-36 TFLOPS served, "~35
routed / ~40 dense" as its realistic targets). IQ4_XS (13 down and 8 up
projections) is the outlier at 1.8x IQ3_XXS's time: ~0.15 s a 2,048-token
slice, ~0.7 s (3%) of the 10K-token prompt. In the served trace the IQ3_XXS
pair took 20.9 ms against 18.0 here.

## E55 — IQ4_XS routed kernel out of scratch memory

E54's IQ4_XS outlier: the routed kernel's IQ4_XS instantiations used 48
bytes a lane of scratch (no spills). `Format<23>::decode` picked its words
with `(l & 1) ? s.q[2] : s.q[0]`, `l & 1` being the lane's half-wave, and
the compiler turned the choice into a dynamically indexed load of the
sub-block from scratch, inside the K loop. A bitwise select (`odd` mask)
keeps it in registers: scratch 0, same words, same arithmetic.
Microbenchmark (E54), real routes: IQ4_XS down 16.6 -> 27.9 TFLOPS, up
alone 16.6 -> 29.9, level with IQ3_XXS. Served, 9,985-token real prompt,
fresh server per arm, ABBA: prefill 421.5 / 425.8 -> 439.5 / 441.7 tok/s
(+4.0%), the 32 greedy tokens after it identical.

A scan of every kernel's resource usage (`-Rpass-analysis=
kernel-resource-usage`) finds scratch in two more places: the Q3_K expert GEMVs
(160-240 bytes a lane; `blk.45` of `UD-Q3_K_XL` and `UD-Q2_K_XL`, not Bartowski
IQ3_XXS) and the MLA prefill attention kernels (`MlaAttnWmmaKernel` 16 and
`MlaAttnWmmaKernel2Q` 55 spilled VGPRs).

## E56 — Prompt-pass prefetch staged in host memory

E54's 13% of GPU idle in a prompt pass. Gufo fork `c2bf0bd9d`. A sliced
pass predicts each streamed block's reads from its first slice's routes
(E20), and the store adopts that prefetch job at the block's Prepare. With
`GUFO_EXPERT_PREPARE_LOG=1` (new: one line per prompt-scale prepare and
prediction) the 9,985-token prompt showed every job adopted but only 8-11 of
its 150-290 read tasks done after the ~150 ms between prediction and
Prepare, the rest read on demand while the GPU waited (2.33 s of eager read
wait in the pass). Stack samples put all eight readers in
`hipEventSynchronize` after their upload's `hipMemcpyAsync`: the upload of
each read waits behind the prompt pass's long kernels, so every reader
completes about one task per window. `HSA_ENABLE_SDMA=1` and high-priority
upload streams changed nothing.

Prompt-scale (wide) jobs now stage into pinned, coherent host memory
(`hipHostMalloc`, same layout as the device prefetch stage) that the reader
fills with a CPU `memcpy`, and the expert kernels read those rows in place;
decode-scale jobs keep the device stage. The host stage (~1 GB) comes out of
the cache's grant. `GUFO_EXPERT_HOST_STAGE=0` turns it off. Jobs now finish
before their Prepare (e.g. 252/252 tasks), eager read wait 2.33 -> 0.50 s.

| 9,985-token prompt then 256 tokens, fresh server per arm, ABBA | Device stage | Host stage |
| --- | ---: | ---: |
| Prefill | 436.0 / 434.9 tok/s | 476.2 / 476.7 tok/s (+9.4%) |
| Decode after it | 25.14 / 25.01 tok/s | 24.88 / 24.96 tok/s (-0.6%) |
| Experts cached at start | 10,196 | 10,109 |

Replies identical in all four arms. The decode difference is within noise
and matches the ~0.9% smaller cache; with decode jobs also in host memory
(first try, no grant accounting) decode was 25.01 -> 24.79 (-0.9%), so
decode jobs stay on the device. Kept. Release build: 473.5 tok/s, same
reply.

Still open in prompt passes: the misses the first slice does not predict
(demand reads, the remaining 0.50 s), and the 1,791-token second pass
re-reading what the first evicted.

## E57 — Q3_K expert GEMV without scratch: no measurable change

E55's scan: the Q3_K expert GEMVs (`blk.45` of `UD-Q3_K_XL` and
`UD-Q2_K_XL`) used 160-240 bytes a lane of scratch, from `get_sc` indexing
the scale bytes by the lane's task. Shifts of the packed scale words give the
same integers: scratch 0 in all 24 instantiations. `UD-Q3_K_XL` streamed,
696-token prompt then 256 tokens, MTP, fresh server per arm, ABBA: decode
22.86 / 23.19 -> 22.75 / 23.43 tok/s, replies and draft acceptance (179 of
213) identical. Kept: same results, no scratch; the kernel is a small share
of a token.

## E58 — DFly2-B6 block drafter against MTP: 5% slower on base and Bartowski IQ3_XXS

`--dfly-model` drafts with AngelSlim's GLM-5.3-Flash-DFly2-B6 (`jucee`'s
Q4_K GGUF, architecture `dfly2`, 5.47 GiB) instead of `blk.45`, after
Jucee ds4's `glm_dfly_*` (Metal) and the Hy4 extension's port: three mHC
MLA/MoE layers (128 experts, top 3) over the anchor and five mask slots,
keys from the trunk's indexer selection at layers 35, 39 and 43 plus the
block, slot-0 fusion with the trunk's hidden state, the SwiGLU and attentive
hidden corrections, the trunk's output head per slot, stop below cumulative
probability 0.55 (`GLM53_DFLY_MIN_P`). `blk.45` is not loaded. Drafts are
argmax; sampled requests verify by an exact draw. New code:
`runtime/glm53_dfly.cpp`, `glm53_dfly_cells`, `glm53_dfly_block_attn`.

Served mixed corpus (nine cases, 256 tokens), streamed with tails, a fresh
server per arm, ABBA, same build, E39 policy defaults for both arms:

| | DFly2 | MTP |
| --- | ---: | ---: |
| Base `UD-Q3_K_XL`, greedy | 20.19 / 20.14 tok/s | 21.35 / 21.31 tok/s |
| Base accepted | 1,227 / 1,672 (73.4%) | 1,210 / 1,589 (76.1%) |
| Base read/token, route hits | 152 MiB, 96.2% | 129 MiB, 96.9% |
| Bartowski IQ3_XXS, greedy | 23.28 / 23.31 tok/s | 24.65 / 24.71 tok/s |
| Bartowski IQ3_XXS, sampled | 22.01 / 21.99 tok/s | 23.19 / 23.17 tok/s |
| Bartowski IQ3_XXS accepted, greedy / sampled | 75.4% / 71.9% | 78.3% / 74.5% |
| Bartowski IQ3_XXS story+roleplay accepted, greedy | 166 / 296 (56.1%) | 167 / 288 (58.0%) |
| Bartowski IQ3_XXS read/token, route hits | 74 MiB, 97.9% | 42 MiB, 98.9% |

Greedy replies identical in every arm on both models; DFly2's sampled replies
identical to AR's (Bartowski IQ3_XXS, nine of nine, AR 14.79 tok/s). Base -5.4%
greedy; Bartowski IQ3_XXS -5.6% greedy, -5.1% sampled. DFly2 wins only JSON on
Bartowski IQ3_XXS (31.4 vs 29.5 greedy, 32.3 vs 28.5 sampled).

Drafting is cheap (base, `GLM53_POLICY_TRACE`: 7.3 ms for one slot, +3.1 ms a
slot, against 92-183 ms verify passes). The loss is the resident drafter: 5.9 GB
out of the expert cache more than the absent `blk.45` gives back, which raises
the trunk's reads per token (+18% base, +76% Bartowski IQ3_XXS) and does not buy
prose acceptance: DFly2 accepts no more than the built-in head on either model.
Opt-in, default unchanged.

## E59 — DFlash2 block drafter: +7.4% greedy, +5.1% sampled on Bartowski IQ3_XXS

Gufo's `--dflash-model` (backend `dflash2`) drafts with incoai's
GLM-5.3-Flash-DFlash2 (Anbeeld's GGUFs, architecture `dflash`: Q8_0 1.24 GB,
Q4_K_M 0.69 GB resident) instead of `blk.45`. Five Qwen3-shaped layers over
`[anchor, mask x 7]`, non-causal attention over a 2048-position context and
the block, each sublayer wrapped in a two-tap grouped dynamic convolution; the
target's head gives rows 1..7 their top 16 and the candidate selector walks
one path through them. Context rows are `rms_norm(fc . f)` of the features
`f`: the stream mean after trunk blocks 5, 14, 24, 33 and 42 (SGLang's
GLM-5.3 DFlash capture, `hc_contract`). Taps run in both trunk loops; prefill
and decode rows enter the context after the pass, verify rows after `Keep`
(only the kept ones: a rejected row's ring slot still holds a position in the
window). Port of Gufo's Inkling 2 Mini DFlash2 drafter: its attention, top-k
and selector kernels unchanged (same attention shape), the GEMVs the
Decoder's own (`runtime/glm53_dflash.cpp`, `kernels/rocm/glm53_dflash.*`).
Greedy selector paths only; sampled requests verify them by an exact draw.
After a restore the context starts at the restored position.

Served mixed corpus (nine cases, 256 tokens), streamed Bartowski IQ3_XXS with
tails, a fresh server per arm, same build. Two ABBA runs, DFlash2 Q8_0
against MTP (E39 defaults), then Q4_K_M against Q8_0:

| | DFlash2 Q4_K_M | DFlash2 Q8_0 | MTP |
| --- | ---: | ---: | ---: |
| Greedy | 26.52 / 26.53 tok/s | 25.81 / 25.89, 25.92 / 25.83 | 24.68 / 24.74 |
| Sampled | 24.32 / 24.26 tok/s | 23.76 / 23.63, 23.61 / 23.63 | 23.14 / 23.09 |
| Accepted, greedy | 1,237 / 1,708 | 1,236 / 1,708 | 1,146 / 1,463 |
| Read/token, route hits | 48.6 MiB, 98.6% | 50.7 MiB, 98.5% | 42.4 MiB, 98.9% |

Greedy replies identical in every arm; DFlash2's sampled replies identical to
AR's (E58's AR arm, nine of nine). Against MTP, Q8_0: greedy +4.6%, sampled
+2.5%; Q4_K_M: +7.4%, +5.1% (Q4_K_M against Q8_0 +2.5% and +2.8% in its own
ABBA, acceptance unchanged). Per case (Q8_0 against MTP, greedy): JSON 40.2 vs
29.1, code edit 33.2 vs 28.3, code write 28.5 vs 25.5, math 31.9 vs 29.4,
explain 26.2 vs 24.5; slower on roleplay 18.7 vs 20.4, translate 21.4 vs
23.4, story 18.3 vs 18.7, summarize 26.2 vs 26.8: prose acceptance is MTP's
(story and roleplay greedy 175 / 323 against 167 / 288), and its wider
verify passes cost more. Base `UD-Q3_K_XL`, greedy, Q8_0, one run: 22.66
tok/s against E58's 21.33 for MTP, replies identical.

Unlike DFly2 (E58), the drafter is small: 0.69-1.24 GB out of the expert
cache instead of 5.9 GB. Opt-in, default unchanged; the GGUF is CC BY-NC-ND
4.0 (research and evaluation).

## E60 — DFlash2 block pricing and sampled proposals: no gain

Two changes to E59's DFlash2 drafting, both opt-in after this:

- `GLM53_DFLASH_BLOCK_POLICY=1`: the draft policy charges a block pass once per
  cycle and its drafts nothing, so width is priced by the verify pass alone. A
  trace on Bartowski IQ3_XXS with the Q4_K_M drafter put the pass at 7.0 ms
  (median) for any number of drafts, against 69-187 ms for a 1-8 row verify.
- `GLM53_DFLASH_SAMPLED=1`: sampled requests draw each draft with their own
  sampler from the selector's 16 candidate scores after the previous choice,
  verified by p/q acceptance as MTP's sampled drafts (E39). The selector's
  walk moved from the GPU to the host for this: a lattice kernel writes the
  16 x 16 scores of each position, the host walks them. Greedy drafts are the
  walk's first largest score, as before.

Bartowski IQ3_XXS, Q4_K_M drafter, served mixed corpus, one build, ABBA (both
changes on against both off, which is E59):

| | Both on | Both off (E59) |
| --- | ---: | ---: |
| Greedy | 26.51 / 26.57 tok/s | 26.49 / 26.52 |
| Sampled | 24.58 / 23.85 tok/s | 24.29 / 24.27 |
| Accepted, greedy | 1,248 / 1,773 | 1,237 / 1,708 |
| Accepted, sampled | 1,179 / 1,723 | 1,224 / 1,727 |

Greedy replies identical in every arm. Greedy +0.2%, noise: the block
pricing verifies more drafts (1,773 against 1,708) for 11 more accepted;
per case it gains on code and explain and loses on JSON and math. Sampled
inconclusive: means 24.22 against 24.28, and the two "on" arms differ by 3% on
every case with identical replies and acceptance (the "off" arms by 0.02
tok/s), unexplained; replies differ from E59's, so the aggregates are over
different texts. Sampled proposals accept less (68.4% against 70.9%):
presumably the selector's scores are not calibrated probabilities, and a draw
from them proposes worse than its first choice verified by an exact draw.
Next for both: acceptance against score per draft depth, which would
calibrate the scores and fit DFlash2 an acceptance model (E49's was fitted
on MTP drafts, so it is off for DFlash2).

## E61 — DFlash2 WMMA 2-bit screening head, fused KV and learned acceptance model: +2.9% greedy, +3.9% sampled over E59 (+7.1% / +7.9% over MTP)

Two orthogonal improvements to E59's DFlash2 drafter, both on by default:

- **Kernel pass (6.97 -> 5.63 ms on Bartowski IQ3_XXS Q4_K_M, `rocprofv3`):**
  the shared Q8_0 output head (`154,880 x 4,096`, 7 rows) took 3.15 ms (45% of
  `DraftDflash`). E43's 178 MB 2-bit draft screening head is now allocated for
  DFlash2 too (`GLM53_DRAFT_SCREEN=0` disables it) and scored across all 7 rows
  in one pass via an LDS-staged FP16 WMMA kernel (`ScreenGemvWmmaKernel`, packed
  `__half2` decode, 1.63 ms), followed by top-128 selection, exact Q8_0 rerank
  and top-16 sort (`glm53_screen_head_topk`, tested in
  `tests/screen_head_test.cpp`). `wk` + `wv` pair fusion via `glm53_gemv_pair`
  (40.0 -> 28.9 us/layer) and pre-filled GPU mask rows trim the rest; fusing
  `wg` + `wu` + SwiGLU at `kCols=8` was slightly slower (289 vs 283 us/layer)
  due to register pressure and was not kept.
- **DFlash2 learned acceptance model and full-block width policy:** an
  7-draft trace on a disjoint 9-case training corpus (3,192
  drafts) showed DFlash2's selector confidence is strongly overconfident
  below 0.99 (raw LogLoss 0.533 greedy / 0.479 sampled) and that depth 0 is
  accepted 15-25% more often than deeper positions at equal confidence.
  `DraftPolicy::LearnedDflashAcceptance` fits a 6-feature logistic model on
  `(logit(p1), logit(p2), entropy, depth/6, depth==0)` separately for
  deterministic and sampled targets (LOOCV LogLoss 0.401 / 0.357, AUC
  0.866 / 0.900). Because all 7 lattice rows are already on host, DFlash2
  now walks all 7 positions instead of stopping early via `Continue()`,
  prices the pass as a fixed block cost (`5.6 ms`) and picks the optimal
  prefix in `0..7` (`allow_zero=true`, skipping hopeless verify rows on
  prose). `GLM53_DFLASH_MODEL=0` restores E59's policy. An optional
  `GLM53_DFLASH_TEMP` scales selector scores when `GLM53_DFLASH_SAMPLED=1`
  is set (at `T=1.6`, sampled story gained +7.9% and code write +12.3% on
  the dev build, tied overall at 23.38 vs 23.35 tok/s; kept opt-in so
  default sampled replies stay identical to AR).

Streamed Bartowski IQ3_XXS with tails, release `result/bin/gufo`, 9-case served
mixed corpus (256 tokens each, greedy and `temperature 1.0`, `min_p 0.05`,
seeded), fresh server per arm, ABBA (A = E59 DFlash2 Q4_K_M, B = E61
DFlash2 Q4_K_M), plus MTP on the same build and corpus:

| | E61 DFlash2 Q4_K_M (B) | E59 DFlash2 Q4_K_M (A) | MTP |
| --- | ---: | ---: | ---: |
| Greedy | 24.88 / 24.86 tok/s | 24.15 / 24.21 tok/s | 23.22 tok/s |
| Sampled | 23.60 / 23.61 tok/s | 22.77 / 22.65 tok/s | 21.87 tok/s |
| Accepted, greedy | 1,441 / 2,015 (71.5%) | 1,429 / 2,027 (70.5%) | 1,347 / 1,805 (74.6%) |
| Accepted, sampled | 1,394 / 1,944 (71.7%) | 1,387 / 2,080 (66.7%) | 1,332 / 1,908 (69.8%) |

Greedy replies are identical in all five arms (9/9); sampled replies are
identical across all four DFlash2 arms (9/9). Against E59: greedy +2.9%,
sampled +3.9% (136 fewer wasted verify rows for 7 more accepted tokens, and
zero acceptance loss from the 2-bit WMMA screening head). Against MTP:
greedy +7.1%, sampled +7.9% (faster than MTP on 8/9 sampled cases,
including story 19.5 vs 19.4 and roleplay 19.0 vs 18.3). Kept as default
for DFlash2.

## E62 — Wider host prefetch stage (256 rows) and multi-slice incremental prefill prefetch: +1.46% prefill

E56's host-staged wide prefetch still hit two prefill cliffs in a `rocprofv3`
trace of a 13,958-token real-text prompt on streamed Bartowski `IQ3_XXS`
(DFlash2 Q4_K_M, `GUFO_EXPERT_PREPARE_LOG=1`, two passes of 8,192 + 5,763
tokens):

- `host_stage` shared `prefetch_stage_rows = 96` (48 experts per parity half),
  so layers with >48 misses (`L8` 145, `L30` 81, `L33` 79, `L38` 66, `L40` 59)
  finished all 288 prefetch tasks early and stalled on demand reads for the
  remainder (up to 74.3 ms eager wait on `L8`).
- `RunTrunkSliced` called `PredictRoutes` only on `off == 0`, leaving experts
  first routed in slices 1..2 as unpredicted demand reads at `PrepareExperts`.

Gufo fork `04b92d0af`: when host staging is enabled (`prefetch_stage_rows >=
64`), `host_stage` now allocates up to 256 rows (128/half) while `stage[1]`
(decode-only device prefetch) shrinks to 32 rows (16/half, limiting net cache
grant delta to ~1 GB), and `SubmitPrefetch` merges same-window wide
predictions into the active/pending `PrefetchJob` instead of orphaning it
(copying `ReadTask` by value in `Work()` so `tasks` can grow safely).
`Decoder::RunTrunkSliced` calls `PredictRoutes(li, off)` on every slice before
the last (`off + slice_ < n`), using a 4-event ring (`pred_slice_events_`)
into per-slice offsets of `pred_pinned_`.

Streamed Bartowski `IQ3_XXS` with tails + DFlash2 Q4_K_M, release
`result/bin/gufo`, 13,958-token real-text prompt then 128 greedy tokens
(`--think off`), fresh process per arm, ABBA:

| | Baseline (E61, `6c936f1`) | E62 (`04b92d0`) | Delta |
| --- | ---: | ---: | ---: |
| Prefill (13,958 tok) | 490.22 / 486.15 (488.18 tok/s) | 496.08 / 494.55 (495.31 tok/s) | **+1.46%** |
| Decode (128 tok, DFlash2) | 21.99 / 22.32 (22.15 tok/s) | 21.88 / 22.22 (22.05 tok/s) | -0.46% (noise) |

Greedy replies and speculation (`74/99`, 53 cycles) identical across all 4 arms;
9/9 `glm53flash.*` tests green. Kept.

## E63 — Coherent routes/tables/split and async admission copies on APU: +1.03% decode

A `rocprofv3` trace of 128-token DFlash2 decode on streamed Bartowski `IQ3_XXS`
showed 7,358 `__amd_rocclr_copyBuffer` launches inside the decode window
(48.6 ms compute + ~31 ms inter-kernel gaps, ~1.2% of decode wall): 6,217 tiny
copies (`routes` D2H, 3× per-piece weight table H2D, `split` H2D) and 927 D2D
admission copies of prefetched experts running on the compute stream.

Gufo fork `468f49398` + `DecoderScratch::Create`:

- On APUs (`DevicePagesUseHostMemory()`, disabled via
  `GUFO_EXPERT_COHERENT_TABLES=0`), `table_host` and `split_host` are
  allocated with `hipHostMallocCoherent` and passed directly to expert kernels
  (with a release fence) instead of launching per-piece `hipMemcpyAsync` H2D
  uploads.
- `DecoderScratch` allocates `ids` with `hipHostMallocCoherent` when an expert
  store is attached; `Store::Prepare` detects host-accessible `routes` via
  `hipPointerGetAttributes` and waits on `routes_done` without launching a D2H
  `hipMemcpyAsync`.
- D2D admission copies run on a dedicated non-blocking `admit_stream`,
  overlapping with the layer's down projection and the next layer's attention;
  the next `Prepare` synchronizes `admit_done` after its routes wait.

Streamed Bartowski `IQ3_XXS` with tails + DFlash2 Q4_K_M, release
`result/bin/gufo`, 384 greedy story tokens (`--think off`), fresh process per
arm, ABBA:

| | Baseline (E62, `04b92d0`) | E63 (`468f493`) | Delta |
| --- | ---: | ---: | ---: |
| Decode (384 tok, DFlash2) | 19.56 / 19.76 (19.66 tok/s) | 19.87 / 19.85 (19.86 tok/s) | **+1.03%** |

Greedy replies and speculation (`186/319`, 191 cycles) identical across all 4
arms; `expert_stream_test` and 9/9 `glm53flash.*` tests green. Kept.

## E64 — MLA prefill/decode zero-spill register scheduling and `true16`: +1.61% prefill

E55's scan and the `rocprofv3` trace showed `MlaAttnWmmaKernel<false>` (8.3% of
prefill) spilling 80 bytes/lane (16 VGPRs), `MlaAttnWmmaKernel<true>` (decode)
spilling 48 bytes/lane, and `MlaAttnWmmaKernel2Q` spilling 128 bytes/lane (55
VGPRs). Both kernels also forced `target("no-real-true16")`.

Changes in `kernels/rocm/glm53_mla_wmma.hip.cpp`:

- Removed `target("no-real-true16")`.
- Replaced the 8× 64-bit `vpb[8]` pointer array and triple-buffered `fv[3][2]`
  in PV with inline LDS offset computation and single-buffered loads.
- Added `__builtin_amdgcn_sched_barrier(0)` inside the unrolled 8-step QK loop
  to stop the scheduler hoisting all 8 `af` loads simultaneously, while keeping
  the exact `s0 + s1` reduction order bit-identical (dropping `s1` changed one
  near-tied token at 14K context).

`-Rpass-analysis=kernel-resource-usage`: `MlaAttnWmmaKernel<false/true>` drop
from 256 VGPRs / 80–48 B scratch to **210 / 209 VGPRs and 0 B scratch**;
`MlaAttnWmmaKernel2Q` drops from 128 B (55 VGPR spills) to 100 B (40 spills).

Streamed Bartowski `IQ3_XXS` with tails + DFlash2 Q4_K_M, release
`result/bin/gufo`, 13,958-token real-text prompt then 128 greedy tokens
(`--think off`), fresh process per arm, ABBA:

| | Baseline (E63) | E64 | Delta |
| --- | ---: | ---: | ---: |
| Prefill (13,958 tok) | 491.67 / 486.21 (488.94 tok/s) | 503.00 / 490.62 (496.81 tok/s) | **+1.61%** |
| Decode (128 tok, DFlash2) | 22.23 / 22.08 (22.15 tok/s) | 22.24 / 22.08 (22.16 tok/s) | +0.02% |

Greedy replies and speculation (`74/99`, 53 cycles) identical across all 4 arms;
`glm53flash_mla_wmma_test` green (`max_abs=2.98e-08` on `causal2q`). Kept.

## E65 — Split-precision FP16/BF16 WMMA for FP32 prefill GEMMs: +3.47% prefill

In the `rocprofv3` 13,958-token Bartowski IQ3_XXS prefill trace, scalar VALU
FP32 GEMMs took 1,989 ms (7.0% of prefill): `GemmF32NarrowKernel<true>`
(`hc_attn_fn` / `hc_ffn_fn`, `M=24, K=16384`, FP16 activations) 1,433 ms (5.0%)
and `GemmF32TiledKernel` (router `ffn_gate_inp` and indexer, F32 activations)
557 ms (1.9%).

Added two split-precision WMMA kernels in `kernels/rocm/glm53_ops.hip.cpp`
(after `ds41`'s 3-part BF16 split WMMA):

- `GemmF32NarrowHalfWmmaKernel` (`x_half=1, n>=32, K%32==0`): splits F32 `W`
  into `(hi, lo)` FP16 (22-bit mantissa) in LDS and runs 2 FP16 WMMAs per K=16
  step against the exact FP16 activations. Verified against CPU FP64 on
  `M=24, K=1024, N=130`: `max_err=6.59e-7, rel=2.34e-7`.
- `GemmF32TiledBf16WmmaKernel` (`type=0, n>=32, K%32==0`): splits both F32 `W`
  and `X` into 3 BF16 parts `(hi, mid, lo)` (full 24-bit FP32 mantissa) and
  runs 6 BF16 WMMAs per K=16 step. Verified against CPU FP64 on
  `M=288, K=1024, N=130`: `max_err=1.20e-6, rel=4.05e-7`.

Streamed Bartowski `IQ3_XXS` with tails + DFlash2 Q4_K_M, release
`result/bin/gufo`, 13,958-token real-text prompt then 128 greedy tokens
(`--think off`), fresh process per arm, ABBA:

| | Baseline (E64) | E65 | Delta |
| --- | ---: | ---: | ---: |
| Prefill (13,958 tok) | 500.67 / 495.86 (498.27 tok/s) | 514.33 / 516.76 (515.55 tok/s) | **+3.47%** |

The two E65 arms produce identical replies (`spec=73/102`, 54 cycles); against
E64, the 1-ULP tree-vs-sequential FP32 reduction order flips one near-tied
token at position 35 after 13,958 prompt tokens (both coherent, well within
FP32 precision). All 9 `glm53flash.*` tests green. Kept.

## E66 — RDNA 3.5 DPP `XorLane` reductions and non-temporal KDA state stores: +0.70% decode

Replaced `__shfl_xor` (`ds_bpermute` LDS crossbar round-trips) with RDNA 3.5
register-only DPP `row_xmask` (`__builtin_amdgcn_update_dpp`) and
`__builtin_amdgcn_permlanex16` in `glm53_gemv.hip.cpp`,
`glm53_expert_gemv.hip.cpp`, and `glm53_ops.hip.cpp` (`ReadKdaStateCoalesced`,
`WriteKdaStateCoalesced`, `KdaFusedDecodeKernel`), and switched KDA state and
rollback snapshot writes in `WriteKdaStateCoalesced` to
`__builtin_nontemporal_store`.

A first trial that also added `__builtin_nontemporal_load` to Q8_0
(`Format<8>::LoadSplit`) and IQ4_XS (`Format<23>::Load`) weight loads regressed
decode by **-4.23%** (`18.64 / 18.71` -> `17.86 / 17.91 tok/s`, identical
replies) because bypassing L1/L2 destroys cache-line coalescing across adjacent
tasks of strided weight blocks; those NT loads were reverted.

Streamed Bartowski `IQ3_XXS` with tails + DFlash2 Q4_K_M, release
`result/bin/gufo`, 384 greedy story tokens (`--think off`), fresh process per
arm, ABBA:

| | Baseline (E65) | E66 (DPP + KDA NT stores) | Delta |
| --- | ---: | ---: | ---: |
| Decode (384 tok, DFlash2) | 18.62 / 18.73 (18.68 tok/s) | 18.80 / 18.82 (18.81 tok/s) | **+0.70%** |

Greedy replies and speculation (`170/323`, 200 cycles) bit-identical across all
4 arms; 9/9 `glm53flash.*` tests green. Kept.

## E67 — Wave64 128×128 INT8 WMMA for Q8_0 dense prefill: 0.82–1.02× of `dense_f16` (not kept)

Ported upstream Gufo's `WKQuantA8BlockedWmmaGEMMKernel<128,128,2,4,1,Q8_0,64>`
(`wmma_i32_16x16x16_iu8_w64`, 107 TOPS ceiling, compiled with
`-mwavefrontsize64 -fno-slp-vectorize`, 184 VGPRs and 0 B scratch) paired with
a tiled Q8_1 activation quantizer (`QuantizeHalfToTiledQ8Kernel`), targeting
the 5.65 s (19.8%) of Q8_0 dense prefill in `dense_f16_kernel`.

Standalone microbenchmark at `N=2048` on GLM-5.3's four Q8_0 shapes (10-run
averages, `hipEventElapsedTime`, accuracy `rel_l2=3.78e-3` against `dense_f16`):

| Shape | `dense_f16` (FP16 WMMA) | `w8a8_wave64` (INT8 WMMA + quant) | Speedup |
| --- | ---: | ---: | ---: |
| KDA q/k/v (`8192×4096`) | 3.88 ms (35.4 TF) | 3.96 ms (34.7 TF) | 0.98× |
| KDA out (`4096×8192`) | 4.01 ms (34.2 TF) | 4.19 ms (32.8 TF) | 0.96× |
| MLA q_b (`16384×1536`) | 2.96 ms (34.9 TF) | 3.61 ms (28.5 TF) | 0.82× |
| Dense FFN (`12288×4096`) | 6.02 ms (34.3 TF) | 5.91 ms (34.9 TF) | 1.02× |

Per-32-element FP32 rescaling (`itof + fmul + fmaf` every 2 INT8 WMMAs),
34-byte unaligned Q8_0 LDS staging, and the activation quant pass erase the 2×
raw INT8 WMMA throughput advantage over `dense_f16`'s 256×128 FP16 kernel,
while dropping activations from 11-bit FP16 to 8-bit Q8_1. Not kept.

## E68 — Unpacked, ungrouped Split-FP16 `WmmaGemv` for decode/verify: -2.2% prose, -5.0% code (not kept)

Ported `gemma4-gufo-extension`'s width-invariant Split-FP16 `WmmaGemv`
(`PackKernel` + `LaunchWmmaGemv`, `grouped=false`, `packed=false`) into
`glm53_gemv` and `glm53_gemv_pair` for Q8_0 (`n=1..16`), Q6_K (`n=1..16`), and
Q4_K (`n>=6`). In a hot-LLC microbenchmark on `8192×4096` and `4096×8192` Q8_0,
it outperformed `glm53_gemv`'s `split_gemv_kernel` by 2–3× at `n=4..8`.

However, on cold-DRAM streamed Bartowski `IQ3_XXS` + DFlash2 Q4_K_M
(`result/bin/gufo`, 384 greedy tokens, ABBA):

| Workload | Baseline (E66) | E68 (`WmmaGemv`) | Delta |
| --- | ---: | ---: | ---: |
| Story prose (384 tok, mean width 2.6) | 18.71 / 18.79 (18.75 tok/s) | 18.29 / 18.37 (18.33 tok/s) | -2.24% |
| C++20 code (384 tok, mean width 3.7) | 26.79 / 26.85 (26.82 tok/s) | 25.42 / 25.54 (25.48 tok/s) | -5.01% |

Without `gemma4`'s `GroupWeights` 128-row layout reordering (which would
conflict with `dense_f16` prefill) and without fusing `PackStaged` into every
norm/conv producer, the ~150 extra `PackKernel` launches and strided Q8_0 reads
lose to `glm53_gemv`. Not kept; however, the microbenchmark exposed a sharp
bandwidth cliff in `glm53_gemv.hip.cpp`'s own `split_gemv_kernel` for Q8_0 at
`n >= 4` (213–222 GB/s at `n=3` dropping to 104–124 GB/s at `n=4..8`),
tested next in E69.

## E69 — Fused KDA low-rank BF16 gate projections (`triple` + `dual`): +1.09% decode

First confirmed that `glm53_gemv.hip.cpp`'s `split_gemv_kernel` has no cliff
once E66's reverted non-temporal weight loads are cleared (`220–230 GB/s` on
`8192×4096` Q8_0 at `n=4..8`, outperforming `gemv_kernel`).

In `Decoder::Kda` during decode/verify (`n <= kVerifyMax`), the five BF16
low-rank gate projections (`ssm_f_a`, `ssm_f_b`, `ssm_beta`, `ssm_g_a`,
`ssm_g_b`) ran as 5 separate serial launches per layer × 34 KDA layers (170
launches/step, under-utilizing 40 CUs on `M=64..128` matrices and paying
inter-kernel gaps). Added two bit-identical fused BF16 matvec kernels in
`kernels/rocm/glm53_ops.{h,hip.cpp}` and wired them into `Decoder::Kda`:

- `glm53_matvec_bf16_triple` (`MatvecBF16TripleBatchKernel`): fuses `ssm_f_a`
  (128), `ssm_g_a` (128), and `ssm_beta` (64) sharing `xn_` into one 320-block
  launch.
- `glm53_matvec_bf16_dual` (`MatvecBF16DualWaveKernel`): fuses `ssm_f_b` and
  `ssm_g_b` (`8192×128`) into one 2D-grid launch, using `XorLaneOps` DPP
  reductions (also applied to `MatvecBF16WaveKernel`).

Cuts 102 kernel launches/step (170 -> 68). Streamed Bartowski `IQ3_XXS` with
tails + DFlash2 Q4_K_M, release `result/bin/gufo`, 384 greedy story tokens
(`--think off`), fresh process per arm, ABBA:

| | Baseline (E66) | E69 (fused KDA BF16 gates) | Delta |
| --- | ---: | ---: | ---: |
| Decode (384 tok, DFlash2) | 18.65 / 18.80 (18.73 tok/s) | 18.92 / 18.94 (18.93 tok/s) | **+1.09%** |

Greedy replies and speculation (`170/323`, 200 cycles) bit-identical across all
4 arms; 9/9 `glm53flash.*` tests green. Kept.

## E70 — Cached experts' FFN during single-pass prompt reads: -3.5% short-prompt prefill

The streamed store calls `Decoder::Ffn`'s overlap callback once per `Prepare`,
while its readers fetch the batch's missing experts, with hit-only tables and
the batch's hit and miss rows. Decode and verify GEMV batches already computed
the cached experts' rows there; FP16 prompt batches only predicted the next
block, so the GPU idled until every read finished. ds41's decoder runs the
cached experts' gate/up and down in that window. Ported: in a prompt batch
that both hits and misses, the callback runs `RoutedF16` on the hit rows
through the hit-only tables, and after `Prepare` the same kernels run on the
miss rows only (`RoutedF16`'s new `plan_ids`; the routed plan skips `-1` rows
and the kernels write planned slots only). Every row is computed once by the
same kernels, so results are unchanged. The deferred-down wait stays out of
the cached experts' pass, which runs inside `Prepare`.

It applies to single passes (up to the 2,048-row slice). Sliced passes prepare
the whole 8,192-token pass in `PrepareExperts`, which has no callback; the
18,038-token prompt below runs two sliced passes and a single 1,654-token one.

Served streamed `UD-Q3_K_XL` with tails (fitted cache), `--speculative off`,
real text, 32 greedy tokens per prompt, fresh server per arm after a page-cache
drop, order A B B A, release `nix build` on the pinned Gufo:

| Prefill | Before | E70 | Delta |
| --- | ---: | ---: | ---: |
| 1,686 tokens (single pass) | 4.60 / 4.61 s | 4.47 / 4.41 s | **-3.5%** |
| 18,038 tokens (sliced) | 35.58 / 35.56 s | 35.22 / 35.59 s | -0.5% (noise) |
| Decode, 32 tokens | 2.68 / 2.66 s | 2.66 / 2.67 s | unchanged |

On upstream Gufo (none of the fork's store changes) the same port gains far
more, as the store leaves more reads on the critical path there. Same prompts
and order, two runs per arm:

| Prefill | Upstream | + E70 | + two-stage | + both |
| --- | ---: | ---: | ---: | ---: |
| 1,686 tokens | 5.53 / 5.58 s | 4.73 / 4.70 s (-15.1%) | 4.97 / 4.98 s (-10.4%) | 4.55 / 4.65 s (-17.2%) |
| 18,038 tokens | 39.75 / 39.59 s | 39.16 / 39.22 s (-1.2%) | 38.47 / 38.25 s (-3.3%) | 37.92 / 37.88 s (-4.5%) |

`gufo bench` (`--speculative none`) on upstream: `pp2048` 534.7 -> 558.9 tok/s
(+4.5%), `pp8192` unchanged (sliced). The bench prompt prefills at ~535 tok/s
against ~300 for the real text, so it leaves less read time to hide.

Greedy replies identical across all arms, pinned and upstream; 9/9
`glm53flash.*` tests green. Kept.

## E71 — Upstream Gufo pin, and the store changes as a Gufo branch

The extension moved from the Gufo fork pin (`617680335`, an older upstream
with this extension's expert store changes) to upstream Gufo main. Upstream's store reads slower for this model's prompts, so the
store changes were rebuilt on current upstream main as the Gufo branch
`perf/glm53-expert-store` (`61e0a8079`, on `56b540a43`). With it, the
extension uses two-stage piece readiness when the store defines
`GUFO_EXPERT_STORE_EAGER_PIECES`; on upstream it makes the plain calls.

The branch adds to upstream main: decode evictions that keep size classes
(gufo-org/gufo#2017), a 256-row host stage for prompt-scale prefetch with a
32-row device stage for decode-scale jobs, the wide prefetch merge, APU
coherent tables, routes and split with admission copies on their own stream,
two-stage piece readiness, and direct-to-slot reads of admitted misses when
an expert-tails file is attached.

Served streamed `UD-Q3_K_XL` with tails on a second drive (fitted cache),
real text, greedy, fresh server per run after a page-cache drop, release
builds of the same extension code, average of two runs. Prompts: 1,686
tokens (single pass), 18,038 tokens (sliced), 1,504 tokens with 256 decoded
tokens. Replies identical across all arms; with DFlash2 (`Q4_K_M`) every arm
accepted the same 173 drafts. tok/s, against the fork pin:

`--speculative off`:

| Gufo | 1,686 | 18,038 | 1,504 | Decode |
| --- | ---: | ---: | ---: | ---: |
| Fork pin | 378.2 | 511.6 | 422.5 | 13.27 |
| Upstream main `56b540a43` | 357.1 (-5.6%) | 457.7 (-10.5%) | 414.7 (-1.8%) | 13.25 (-0.2%) |
| `perf/glm53-expert-store` | 374.3 (-1.0%) | 508.9 (-0.5%) | 418.7 (-0.9%) | 13.42 (+1.1%) |

DFlash2:

| Gufo | 1,686 | 18,038 | 1,504 | Decode |
| --- | ---: | ---: | ---: | ---: |
| Fork pin | 356.7 | 507.0 | 391.6 | 22.68 |
| Upstream main `56b540a43` | 328.9 (-7.8%) | 449.6 (-11.3%) | 384.3 (-1.9%) | 21.86 (-3.6%) |
| `perf/glm53-expert-store` | 346.7 (-2.8%) | 506.2 (-0.2%) | 399.0 (+1.9%) | 22.35 (-1.5%) |

The branch rows come from a later series than the other two; within one
series the branch was +11-12% over upstream on the 18,038-token prompt.

Each change's share, added in turn to upstream main `55d5a8bf3` (before
gufo-org/gufo#2033 split reads into 1 MiB tasks over 16 workers),
`--speculative off`:

| Gufo | 1,686 | 18,038 | 1,504 | Decode |
| --- | ---: | ---: | ---: | ---: |
| Upstream main `55d5a8bf3` | 350.2 | 458.6 | 420.7 | 13.22 |
| + #2017 | 355.4 | 458.8 | 419.2 | 13.39 |
| + wide merge | 353.9 | 492.6 | 415.9 | 13.37 |
| + APU group | 353.3 | 492.8 | 414.6 | 13.46 |
| + two-stage | 367.0 | 500.6 | 420.8 | 13.46 |

Checks on the branch before its last two commits (A B B A, two runs per arm):

- The fork pin's 8 MiB read tasks on 8 workers instead of #2033's 1 MiB on
  16: no effect beyond run-to-run spread (DFlash2 decode +1.0%, prompts
  -1.3 to +1.1%).
- Blocking route wait over 16 tokens and split uploads only with an overlap
  callback (fork pin): no effect (DFlash2 decode +0.8%).
- Direct-to-slot reads with tails, and a deferred two-stage batch's admission
  copies moved from the caller's stream to the admission stream (where the
  fork pin had them): DFlash2 decode +2.7% (22.35 vs 21.76, every run),
  decode without drafting +1.6%, 1,686-token prefill +4.7% without drafting
  (the comparison arm's two runs differed by 6%), +1.1% with DFlash2. The two
  were not measured apart.

The published extension pins upstream main; the README shows how to build it
on the branch. Store work: [BACKLOG.md](BACKLOG.md) item 8.

## E72 — Prefill k-pool scorer reads each pooled key once per 64 queries: +6.0% prefill at 53K tokens

`KpoolScoresWmmaKernel` scores each prompt token's indexer query against
every pooled key. It ran one block per query and 512-pool slice, and each
block read its pooled keys and converted them to FP16 again, so a
2,048-token slice read every key 2,048 times. Its share of an 8,192-token
prefill pass grew with depth, from 2.2% in the second pass of a 13K-token
prompt to 13.1% in the sixth pass of a 53K-token prompt (rocprofv3).

A block now takes 256 pools and a tile of 64 queries. Each wave holds its 16
pools in registers as FP16 WMMA B fragments for the whole tile, and the block
stages the next query in LDS while it scores the current one. The WMMA
products and the order of the sums are unchanged.

The table times the old and the new kernel on random inputs, best of 5. The
scores are bit-identical at all 18 shapes (9, 100, and 2,048 queries, 513 to
40,960 pools):

| Queries × pools | Before | E72 | Speedup |
| --- | ---: | ---: | ---: |
| 2,048 × 40,960 | 225.9 ms | 84.3 ms | 2.68× |
| 2,048 × 25,600 | 140.0 ms | 52.6 ms | 2.66× |
| 2,048 × 4,096 | 19.4 ms | 8.5 ms | 2.28× |
| 100 × 600 | 0.25 ms | 0.41 ms | 0.61× |

The new kernel is slower only for prompts of about 100 tokens against 600
pools or fewer, where the call costs under 0.5 ms.

The served runs used streamed `UD-Q3_K_XL` with every expert cached (135 GB
cache, 100% route hits, no tails), MTP drafting, and 384 greedy tokens per
request, on a `gfx1151` host with 192 GB and a 26 GiB GTT limit and Gufo
v0.44.0 (`6162ae2`). Each side had five fresh servers over three runs
(A B B A, B A, B A A B). The prompts are synthetic, built from Gufo's docs and
source. Median of the five servers, with the range:

| Prefill | Before | E72 | Delta |
| --- | ---: | ---: | ---: |
| 53,342 tokens | 470.4 tok/s (469.5–475.1) | 498.9 tok/s (497.2–501.3) | **+6.0%** |
| 53,342 tokens, time to first token | 113.4 s | 106.9 s | -5.7% |
| 13,128 tokens | 506.0 tok/s (505.2–511.5) | 513.2 tok/s (511.6–515.3) | +1.4% |

The B side also held E73, which changes only MTP drafts. A trace of each
side on a 53,319-token prompt puts the prefill gain in the scorer. The scorer
took 10.72 s of the run before and 4.19 s after, and the sixth prefill pass
went from 447 to 489 tok/s. Prompts of 16 to 69 tokens show no difference.

Greedy replies and draft acceptance are identical on all 10 requests across
all 10 servers.

## E73 — Draft screening head for a Q6_K output head: +2.1–2.9% MTP decode

E43's screen took only a Q8_0 output head. `UD-Q3_K_XL`'s head is Q6_K, so
every MTP draft ran the full head GEMV, copied 620 KB of logits to the host,
and sorted 154,880 values there. `glm53_screen_quantize` and
`glm53_screen_head` now take the GGML type and accept Q8_0 and Q6_K. The Q6_K
path builds the same 2-bit copy from the decoded weights and re-scores the
top 128 rows with `ScreenRerankQ6KKernel`. DFlash2 still screens Q8_0 heads
only. Verification decides every token, so replies do not change.
`tests/screen_head_test.cpp` adds a Q6_K case that checks the scales and the
re-scores against a host decode of the Q6_K blocks.

The served runs used streamed `UD-Q3_K_XL` with every expert cached (135 GB
cache, 100% route hits, no tails), MTP drafting, and 384 greedy tokens per
request, on a `gfx1151` host with 192 GB and a 26 GiB GTT limit and Gufo
v0.44.0 (`6162ae2`). Each side had five fresh servers over three runs
(A B B A, B A, B A A B). The prompts are synthetic, built from Gufo's docs and
source. Decode, median of the five servers:

| Request | Before | E73 | Delta |
| --- | ---: | ---: | ---: |
| 69-token prompt | 24.61 tok/s | 25.33 tok/s | +2.9% |
| 13,128-token prompt | 26.18 tok/s | 26.94 tok/s | +2.9% |
| 53,342-token prompt | 23.24 tok/s | 23.80 tok/s | +2.4% |
| Follow-up turns (25 per side) | 23.61 tok/s | 24.20 tok/s | +2.5% |

Each of the 10 requests is 2.1% to 2.9% faster, and the five servers of a
side agree within 0.3%. The B side also held E72's prefill scorer, which
does not run in decode.
In a trace of 128 decoded tokens after a 53,319-token prompt, the 118 full
head GEMVs (251.8 ms) became 116 calls each of `ScreenGemvKernel`,
`ScreenTopKernel`, and `ScreenRerankQ6KKernel` (153.9 ms), and the decode
pass went from 5,179 to 5,041 ms. The gain is below E43's +4.2% on a Q8_0
head because a Q6_K head is smaller, so the same 2-bit copy saves less. The
screen GEMV takes 1.125 ms against 2.134 ms for the full head, which is 53%
of the full head's time where the bit widths suggest 30%. The GTT peak is
172 MiB higher, which fits the 151 MiB 2-bit copy.

Greedy replies and draft acceptance are identical on all 10 requests across
all 10 servers.

## E74 — Routed experts of a sliced pass in one launch: +6.1% to +6.5% prefill (`GLM53_ROUTED_PASS=1`)

A sliced pass ran `RoutedF16` once per 2,048-token slice. The routed kernels
work in 64-slot tiles per expert, and every tile pays the same weight decode
however many of its slots are live. A slice routes about 57 slots to an
expert on average, so most experts get one part-filled tile per slice.

With `GLM53_ROUTED_PASS=1` the routed plan, the gate/up output, and the down
output hold the whole pass (`DecoderScratch::routed_rows`). `RunTrunkSliced`
then runs `RoutedF16` once after `PrepareExperts`, and each slice only
combines its own rows (`FfnPart::kCombine`). Attention, the router, and the
shared expert still run per slice, so the other workspaces keep the slice
size. A pass whose last slice has 8 tokens or fewer keeps the launch per
slice, because that slice takes the GEMV path.

Standalone kernels on one layer's shapes, 8,192 tokens, skewed routes
(gfx1151):

| Plan | Tiles | Gate/up pair | Down |
| --- | ---: | ---: | ---: |
| 4 slices of 2,048 | 1,651 | 86.1 ms | 43.6 ms |
| 2 slices of 4,096 | 1,265 | 74.6 ms | 36.8 ms |
| 1 pass of 8,192 | 1,184 | 72.7 ms | 35.4 ms |

The output checksum over all 8,192 tokens is the same for the three plans,
with uniform routes and with skewed routes. A slot's result does not depend
on its tile.

Served `UD-Q3_K_XL`, every expert cached in RAM, `--speculative mtp`, real
text, 384 greedy tokens per turn, one binary, fresh server per arm, order
A B B A A B B A A B (A default, B `GLM53_ROUTED_PASS=1`), median and range of
5 servers per side:

| Prefill | Default | `GLM53_ROUTED_PASS=1` | Delta |
| --- | ---: | ---: | ---: |
| 53,342 tokens | 498.8 (497.1 to 500.5) tok/s | 531.0 (530.0 to 532.4) tok/s | **+6.5%** |
| 13,128 tokens | 512.8 (511.3 to 514.5) tok/s | 544.2 (542.8 to 544.7) tok/s | **+6.1%** |
| 65 to 69 tokens (single pass) | 93.7 to 116.9 tok/s | 93.9 to 116.3 tok/s | unchanged |
| Decode (all turns) | 25.32 tok/s | 25.32 tok/s | unchanged |

Greedy replies are identical in all 10 turns of all 10 servers. The same
kernels compute every row from the same inputs, so the output checksum above
is equal across plans. Decode-probe logits over a 6,113-token prompt
(`--chunk 8192 --slice 2048 --stream-experts`) with E72 to E75 and
`GLM53_ROUTED_PASS=1` are byte-identical to the build before E72: KL 0 at
every position, top-1 agreement 1.000. The GTT peak grows by
1,216 MiB at the 8,192-token pass (22,591 to 23,807 MiB; the pass-wide
`mid_half_`, `y_`, and plan), which is why the knob is off by default.
Slices of 4,096 tokens fill tiles the same way but gained only +1.7% to
+2.3% in a separate experiment build, and they changed a greedy reply on the
53,342-token prompt. 9/9 `glm53flash` test binaries pass, run directly.

## E75 — Decode pool scorer with the query in registers: +4.7% decode at 53K tokens of context

`KpoolScoresKernel` scores every pooled indexer key for each decode and
verify row in exact FP32. It takes 1.6% of an MTP decode pass at 13K tokens
of context and 6.0% at 53K, and it grows with the context. One wave scores
one pool, and for each of the 32 heads every lane reads four query elements
from shared memory.

Those shared-memory reads are the limit, not the arithmetic. In a standalone
copy of the kernel (13,330 pools, 5 rows, 10.9 ns per pool and row):

| Variant | Time per pool and row |
| --- | ---: |
| DPP lane reductions in place of `__shfl_xor` | 1.00x to 1.03x of 10.9 ns |
| Every wave reads the same eight keys (wrong output, diagnostic) | 10.3 ns |
| Lane = head, half the instructions, twice the shared-memory bytes | 19.1 ns |
| Query in registers, 1 pool per wave | 4.5 ns |
| Query in registers, 4 pools per wave | 3.3 ns |

`KpoolScoresLaneKernel` and `KpoolScoresPosLaneKernel` (heads = 32,
dim = 128, 32-lane waves) load a lane's 128 query elements and the 32 head
weights into registers once, then score 4 pools per wave. A pool then costs
four key loads. The sums and their order are those of `KpoolScoresKernel`,
and the scores are bitwise equal in the standalone comparison (25 shapes,
600 to 40,960 pools, 1 to 7 rows, and the device-position variant). Other
shapes keep `KpoolScoresKernel`.

Served `UD-Q3_K_XL`, every expert cached in RAM, `--speculative mtp`, real
text, 384 greedy tokens per turn, fresh server per arm, order
A B C D D C B A A B C D with 3 servers per arm. A is the build before this
change and B is the build with it (C and D are other builds, not part of this
change). Every arm ran with `GLM53_ROUTED_PASS=1` (E74); the scorer does not
depend on it. Median and range of the 3 servers:

| Decode | Before | E75 | Delta |
| --- | ---: | ---: | ---: |
| After a 53,342-token prompt | 23.82 (23.81 to 23.85) tok/s | 24.94 (24.93 to 24.96) tok/s | **+4.7%** |
| Three more turns at that depth | 21.95 to 25.06 tok/s | 22.89 to 26.24 tok/s | +4.3% to +4.7% |
| After a 13,128-token prompt | 26.91 (26.91 to 26.98) tok/s | 27.30 (27.30 to 27.32) tok/s | **+1.4%** |
| 65 to 69 tokens of context | 24.19 to 27.04 tok/s | 24.20 to 27.07 tok/s | unchanged |

Greedy replies are identical in all 10 turns of all servers, and the scores
are bitwise equal in the standalone comparison. The logits are byte-identical
to the build before E72 (the decode-probe run in E74).
`tests/kpool_scores_test.cpp` checks these scores bit for bit against a host
reference, and E72's prefill scores within their FP16 rounding.
9/9 `glm53flash` test binaries pass, run directly.
