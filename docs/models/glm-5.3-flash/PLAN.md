# GLM-5.3 Flash as a Gufo extension: plan

Status: P0–P4 done on resident `UD-Q2_K_XL`; P5 (streamed `UD-Q3_K_XL`)
works end to end (E10), with router-predicted prefetch for prompt batches
(E14), expert tails on a second drive (E15), cached experts computed during
reads (E16) and 8,192-token prompt passes in 2,048-token slices (E17); no
cache ranking (E11).

## Goal

A Gufo source extension (provider `glm53`, GGUF key `gguf:glm5-next`) that
serves Z.ai's [GLM-5.3-Flash](https://huggingface.co/zai-org/GLM-5.3-Flash)
on Linux x86-64 AMD Strix Halo (`gfx1151`, 128 GB unified memory). It follows
the DeepSeek V4.1 Flash extension (`ds41-gufo-extension`): dense weights
resident, routed experts streamed from the SSD through Gufo's experimental
expert store, native MTP speculation, vision, and Gufo's full text API.

The work comes in two stages, both on Unsloth's
[GGUF builds](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF):

1. **`UD-Q2_K_XL`, fully resident** (101.2 GiB). Correctness, prefill, serving
   and MTP, with no streaming involved.
2. **`UD-Q3_K_XL`, streamed** (137.4 GiB). This is the production target. It
   uses the same expert store as ds41, at about the same cache-to-expert ratio
   as ds41's production `UD-IQ2_XXS`.

## Model

From the base `config.json`, the GGUF metadata and llama.cpp
`src/models/glm5-next.cpp` (added in ggml-org/llama.cpp#27773, `649dcb103`):

| Item | Value |
| --- | --- |
| Size | 320B total, 18B active |
| Layers | 45 trunk layers (`blk.0`–`blk.44`) and one nextn/MTP layer (`blk.45`) |
| Width | hidden 4096, vocab 154,880, context 1,048,576 |
| FFN | layers 0–2 dense SwiGLU (12,288); layers 3–44 and `blk.45` MoE: 288 routed experts (2,048 wide), top-8, 1 shared expert (2,048) |
| Routing | sigmoid scores, `exp_probs_b` bias (noaux_tc), one group, normalized top-k, scale 2.5; SwiGLU clamp 10 on routed and shared experts |
| Residual | mHC with `hc_mult` 4, 20 Sinkhorn iterations, eps 1e-6 (`hc_attn_*`, `hc_ffn_*`, as in DeepSeek V4) |
| Linear attention | 34 KDA layers (every layer except 3, 7, …, 43): 64 heads × 128; separate Q/K/V projections 4096 → 8192, each with a causal depthwise conv (kernel 4); low-rank decay gate `ssm_f_a`/`ssm_f_b` (rank 128) with `ssm_dt` bias, `ssm_a`, lower bound −5; `ssm_beta`; low-rank output gate `ssm_g_a`/`ssm_g_b`; head RMSNorm |
| Sparse attention | 11 MLA layers (3, 7, …, 43) and `blk.45`: 64 heads, q_lora 1536, kv_lora 512, qk/v head dim 256, **no RoPE** (`rope.dimension_count` 0); absorbed `attn_k_b`/`attn_v_b`; DSA lightning indexer (32 heads × 128, top-2048) over keys pooled 4 to 1 (`indexer_compressor_gate`/`_ape`), so 512 pools are selected; `index_share_mtp` |
| MTP | `blk.45`: `eh_proj` (8192 → 4096), `enorm`, `hnorm`, its own MLA attention, its own 288 experts, and the shared head |
| Vision | `mmproj` (BF16 1.16 GB / F16 1.13 GB): 24-layer ViT, hidden 1024, patch 14, 448 px |

Two parts of the model are new compared with ds41: the KDA layers and the
k-pool indexer. ds41 already has kernels for mHC, the sigmoid router with
bias, clamped SwiGLU, absorbed MLA decode, top-k selection and the quantized
expert GEMVs. Ling-3.2-air (`ling32-gufo-extension`) has the KDA layers: the
same gate form, with 32 heads instead of 64.

## Model files

From the GGUF headers ([gguf_bytes.py](../../../tools/glm53/gguf_bytes.py)):

| Part | `UD-Q2_K_XL` | `UD-Q3_K_XL` |
| --- | ---: | ---: |
| Routed experts, trunk (42 × 288) | 92.23 GiB: IQ2_XS gate/up, IQ3_XXS/IQ4_XS down | 125.17 GiB: IQ3_XXS gate/up, IQ4_XS/Q6_K down |
| One expert (gate + up + down) | 7.81 MiB | 10.60 MiB |
| Attention (KDA + MLA) | 4.34 GiB: Q5_K, Q6_K, Q8_0 | 5.92 GiB: Q8_0 |
| Shared experts, dense FFN | 1.03 GiB | 1.50 GiB |
| Embedding, output head | 0.41 + 0.33 GiB (Q5_K, Q4_K) | 0.63 + 0.48 GiB (Q8_0, Q6_K) |
| Router, indexer, mHC | 0.31 GiB | 0.31 GiB |
| MTP layer | 0.15 GiB + 2.44 GiB experts (Q2_K/Q3_K) | 0.19 GiB + 3.20 GiB experts (Q3_K/Q4_K) |
| **Total** | **101.24 GiB** | **137.39 GiB** |

Quant types needed: Q8_0, Q6_K, Q5_K, Q4_K, Q3_K, Q2_K, IQ4_XS, IQ3_XXS and
IQ2_XS. ds41's vendored llama.cpp MMQ (`kernels/rocm/mmq/`) and GEMVs
already cover all of them.

## Memory

| | `UD-Q2_K_XL` resident | `UD-Q3_K_XL` streamed |
| --- | ---: | ---: |
| Resident weights | 101.2 GiB + 1.1 GiB mmproj | 12.2 GiB (9.0 with MTP experts streamed) + 1.1 GiB mmproj |
| Expert cache | n/a | about 95 GiB, about 76% of the 125 GiB of experts |
| KDA state, per session | about 140 MiB (34 × 64 × 128 × 128 × FP32, plus conv), constant | same |
| MLA latent + indexer keys | about 15 KiB/token over 12 layers: 3.7 GiB at 256K | same |

MemTotal is 124.4 GiB. Resident `UD-Q2_K_XL` leaves about 20 GiB for
sessions, scratch and the prompt cache, which is more than ds41's resident
`IQ1_M` had (112.4 GiB).

## Expected speed

**Decode, single user, AR.** Bytes read per token, against ds41's 240 GB/s
ceiling:

| | `UD-Q2_K_XL` | `UD-Q3_K_XL` |
| --- | ---: | ---: |
| Non-routed (attention, shared, dense, head, router, indexer, mHC) | 6.0 GiB | 8.2 GiB |
| Routed (8 × 42 experts) | 2.6 GiB | 3.5 GiB |
| Total | 9.2 GB | 12.6 GB |
| Ceiling | 26 tok/s | 19 tok/s |
| Expected | 21–24 tok/s (resident at about 0.9 of the ceiling) | 13–15 tok/s (streamed at 0.7–0.77, as ds41's `UD-IQ2_XXS`) |

MTP should add about 1.3–1.4× on mixed text. That is the size of DSpark's
gain on ds41 (18.5 → 25 tok/s); prompt lookup adds more on repetitive output.
The KDA state is constant and the sparse layers attend to at most 2,048
tokens, so decode should stay flat with depth.

**Prefill.** About 36 GFLOP/token in weight GEMMs, against ds41's ~15
(8.5 routed + 6.5 dense), so about 2.3× the matmul work. Taking ds41's
0.58 ms/token for that work, plus about 0.3 ms for attention and the rest,
gives **550–650 tok/s** with mature kernels. The chunked KDA scan is the
unknown. Streamed builds also pay for expert misses in prefill: a
2,048-token batch touches almost every expert in every layer.

## Correctness oracle

The semantic reference is the authors' implementation: transformers'
`models/glm5_next/modeling_glm5_next.py` (5.25 or later) with
`zai-org/GLM-5.3-Flash`'s `config.json`. Notably the config sets
`index_kpool_always_select_tail`, so the incomplete last pool is always
attended; the Unsloth GGUF lacks the key, and llama.cpp then defaults it off.

The numeric reference is `tools/oracle/fp64_ref.py`: the same weights
dequantized exactly, every operation in float64. It is the quantized model's
true output, so it measures every implementation's own error; llama.cpp is
one more implementation measured against it, not the reference.

- `glm53_decode_probe --tokens IDS --dump DIR` and `tools/oracle/llama_dump.cpp`
  write logits (and chosen intermediates) for the same token ids;
  `tools/oracle/compare_dump.py` reports per-layer cosine and logit KL.
- Gate for every kernel change: against FP64, mean KL and top-1 agreement no
  worse than llama.cpp master's on the same text, and no worse than the
  previous build (the bar moves with each accepted change).

Activation rounding inside the quantized matvecs (8-bit activations) is the
remaining error for any fast implementation; it compounds over 45 layers and
occasionally flips a near-tied expert choice. A 0.002 KL bound is below what
any such implementation reaches.

Results on 2026-12-02 (UD-Q2_K_XL, mean KL / top-1 agreement vs FP64):

| Text | llama.cpp CPU | Extension decoder |
|---|---|---|
| Prose, 155 tokens (llama.cpp `78a8ae14`) | 0.0108 / 94.8% | 0.0088 / 96.1% |
| Markdown, first 512 tokens (llama.cpp master `18264f8ee`) | 0.0389 / 87.7% | 0.0315 / 88.9% |
| Markdown, 2,820 tokens: positions < 2,051 / >= 2,051 (sparse selection) | — | 0.0255 / 92.8%, 0.0248 / 90.0% |

## Phases

Each phase ends with its tests green, an `E<n>` entry in `EXPERIMENTS.md`,
and the oracle gate where it applies.

### P0: scaffold (no GPU)

- `extension.json`, `extension.cmake`, `flake.nix` pinned to the same Gufo
  revision as ds41 (`f816a9bf`, extension API ≥ 0.3.43), `UPSTREAM.md`,
  `CHANGELOG.md`, `.github/workflows/release.yml`.
- Multi-shard GGUF loader and typed weight table for `glm5-next`: copy ds41's
  `runtime/model_data.cpp` and drop the ds41 tensors.
- Tokenizer (byte-level BPE, 154,880 tokens), from the GGUF and checked
  against llama.cpp's token ids on a fixture corpus.
- Chat template and tool dialect: GLM's
  `<tool_call>name<arg_key>…</arg_key><arg_value>…</arg_value></tool_call>`,
  `<think>` reasoning, and the reasoning-budget mapping. Test fixtures come
  from the GGUF's Jinja template.
- `cpu` tests: loader, tokenizer, chat template, text contract.

### P1: resident decode, correct (`UD-Q2_K_XL`)

One token at a time, every layer, without performance work:

1. Embedding, mHC (`hc_mult` 4): port ds41's `hc_mixes`, `hc_sinkhorn`,
   `hc_collapse_norm` and `hc_expand`. Check against llama.cpp whether GLM
   uses V4's mHC or V4.1's shifted variant.
2. Dense FFN (layers 0–2) and shared experts, with the SwiGLU clamp.
3. Router (sigmoid with bias, top-8, ×2.5) and routed experts: ds41's
   `router_route` and `gemv_experts_swiglu`, with a 288-expert table.
4. KDA decode: port Ling-3.2's conv1d+SiLU and fused recurrence for 64 heads,
   with the low-rank f/g gates and `ssm_dt` bias. Keep the state in FP32.
5. MLA decode without RoPE: absorbed q·k_b over the 512 latent, then v_b.
   The latent cache is FP16 at first.
6. k-pool indexer: pooled keys (gate × ape, 4 to 1), the scores for 32 heads,
   then top-512 pools plus the tail (`kpool_select_tail`), then the selected
   tokens fed to the MLA. Adapt ds41's `compress_pool`, `indexer_score` and
   `topk`.
7. Output head and sampling through Gufo.

Exit: the oracle gate at depths up to 4K, by running the prompt through the
decode path; `gufo prompt` produces coherent chat.

### P2: prefill

- Batched dense and shared GEMMs: WMMA via ds41's `dense_f16` and MMQ paths.
- Routed prefill: ds41's `routed_plan_device` and `routed_f16`, grouped by
  expert.
- Chunked KDA (WY/UT form, chunk 64): either port Ling-3.2's
  prompt-chunk path or write it fresh. It must give the same state as the
  token-by-token recurrence (test: state diff ≤ 1e-5 relative).
- MLA and indexer prefill over 2,048-row batches; sparse attention over the
  selected 2,048 tokens per row.
- Exit: the oracle gate at 16K and 64K; `gufo bench -p 2048 -d 0/8192/65536`
  recorded as the first card.

### P3: serving

- Sessions, snapshots and the continuation adapter. The state is the KDA
  state and conv windows per layer, the MLA latent, the pooled indexer keys
  and the mHC tail. Rollback for speculation needs per-token KDA state
  snapshots, as in Ling-3.2's `_snap` kernels.
- RAM and disk prompt cache (`--cache-disk`).
- Functional suites `conversation`, `tools`, `long-context`, `cache`,
  `reasoning-budget`, plus `pi_agent.py`.

### P4: MTP speculation

- `blk.45` as a drafter: `eh_proj(enorm(E(t)), hnorm(h))`, its MLA (sharing
  the indexer with the trunk, `index_share_mtp`), its MoE, the shared head.
  Depth 1 first, then chained drafts if acceptance holds.
- Verification of k rows through the trunk, with KDA rollback.
- Prompt lookup through Gufo's `prompt_lookup.hpp`.
- Exit: greedy output identical to AR; acceptance and tok/s recorded.

### P5: streamed experts (`UD-Q3_K_XL`)

- Declare the layout to Gufo's `<gufo/ext/experimental/expert_stream.hpp>`:
  three pieces per layer (gate, up, down), table width 288, the 42 trunk MoE
  layers (`blk.3`-`blk.44`). Kernels take per-projection tables, as ds41's do.
- `--stream-experts`, `--expert-cache-bytes`, `TextRunnerExpertCacheClaim`.
- An expert trace (`GLM53_EXPERT_TRACE`) for Gufo's
  `tools/expert_stream/{prefetch,evict}_sim.py`, and a static ranking from
  routing traces of the agent and chat workloads, to seed the cache.
- Router prediction: the next layer's router on this layer's FFN input
  feeds the store's background reads. Done for prompt batches; decode and
  verify do not predict (E14).
- The MTP layer's experts stay resident (3.2 GiB). Streaming them gains at
  most the cache they free (3.2 GiB more cache: decode +3.6%, E18), and
  their prompt passes would need FP16 routed kernels for Q3_K gate/up and
  Q4_K down first (MMQ reads resident experts only). Streamed decode with
  MTP: 2 drafts stay the best (E17).
- `.expert-tails` on the second NVMe (`tools/glm53/pack_expert_tails.py`):
  done, E15.
- Exit: identical replies resident (where they fit) and streamed; the card
  for `UD-Q3_K_XL`; a decision between `UD-IQ3_XXS` (112 GiB, about 90%
  cached) and `UD-IQ4_XS` from KL against cached-fraction speed.
  Status: replies identical and the card written (BENCHMARKS.md, E17-E22).
  The quant decision waits on storage: KL between quants needs reference
  logits from `Q8_0` (the FP64 tool measures an implementation against
  its own quantized weights, not one quant against another), which does
  not fit beside the streamed builds, and the candidates (112.1 and 146.1
  GiB) fit the model drive only after `UD-Q2_K_XL` moves off it.

### P6: vision

- ViT encoder from `mmproj` (24 layers, patch 14, 448 px) and image prompt
  construction. Check the clamp key from Unsloth's `Shard_Rewrite`
  (`clip.vision.swiglu_clamp`). Suites `image-inputs` and `tool-images`.

The sidecar (`clip.projector_type = glm5v`, BF16, 348 tensors) is llama.cpp's
`mtmd_graph_glm4v`: two 14 x 14 patch convolutions summed (the two frames of
a still image) plus bias; 24 blocks of RMSNorm, QKV with bias, per-head
q/k RMSNorm, 2D vision M-RoPE (four 16-dim sections), full attention, output
projection with bias, RMSNorm and a biased SwiGLU FFN (clamp 10); `post_ln`;
a 2 x 2 patch merger (`[2][2][1024][4096]` plus bias), an FC 4096 -> 4096,
LayerNorm, exact GELU, and a SwiGLU 4096 -> 10240 -> 4096. One output row per
2 x 2 patches, placed between `<|begin_of_image|>` and `<|end_of_image|>` at
ordinary text positions (the text model has no M-RoPE). Preprocessing aligns
each side to 28 within 12,544-6,272,000 pixels, never upscales above the
minimum, pads black at the bottom right and standardizes with the CLIP mean
and std.

Steps, each against llama.cpp's `mtmd` on the same image:
1. Oracle: dump the projector output (`after_ffn_proj`) and the logits of an
   image prompt from llama.cpp.
2. FP32 CPU reference encoder (`vision/reference.cpp`): cosine and max error
   against step 1.
3. GPU encoder (BF16 weights, FP32 accumulation): cosine against the
   reference, time per 448 px image.
4. Preprocessing and prompt construction (cache identity extended at each
   image), runner and server. Done (E25): attention is causal, so a prompt
   step may end inside an image and no span is declared.
5. Greedy replies and logit KL on image prompts against llama.cpp; suites
   `image-inputs` and `tool-images`. Done (E26): replies are not identical
   to llama.cpp's, and against float64 this build is the closer of the two.

### P7: performance

From the optimize-kernel skill, by measured size: KDA decode bandwidth,
fused mHC, MoE route round trip hidden behind the shared expert, launch
gaps (HIP graphs), and prefill WMMA rates. Benchmark card and `QUALITY.md`
(KL against BF16 logits from llama.cpp on `Q8_0`).

## Risks and open questions

- **KDA prefill** is the largest new kernel, and the slowest one if done
  naively. Measure Ling-3.2's chunk path at 64 heads before writing a new one.
- **mHC variant:** llama.cpp reuses DeepSeek V4's `dsv4_hc_*`. Confirm
  whether GLM uses V4 or V4.1 (shifted) semantics before porting ds41's
  kernels.
- **Indexer semantics:** `kpool_select_tail`, the pool padding and per-layer
  `is_indexer_full`. Copy llama.cpp's exact rules and test them against it
  at pool boundaries (token counts ≡ 0–3 mod 4).
- **No RoPE in MLA:** positions come only from the KDA layers. Long-context
  quality must be checked against llama.cpp at 128K or more, not assumed.
- **Expert locality** with 288 experts and top-8 is unknown. Record routing
  traces in P1 and run `replay_sim.py` on them before committing to the
  quant for P5.
- **llama.cpp maturity:** the port is new. Disagreements are checked against
  the reference PyTorch model (`zai-org/GLM-5.3-Flash`) on short prompts
  before either side is called wrong.
