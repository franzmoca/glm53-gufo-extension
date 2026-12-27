# GLM-5.3 Flash: model and implementation

The model as this extension implements it, the GGUF builds, memory, and the
correctness reference. Measurements are in [EXPERIMENTS.md](EXPERIMENTS.md)
(one `E<n>` section per experiment) and [BENCHMARKS.md](BENCHMARKS.md); open
work is in [BACKLOG.md](BACKLOG.md).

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

The authors' config sets `index_kpool_always_select_tail`, so the incomplete
last pool is always attended. Unsloth's GGUFs lack the key (llama.cpp then
defaults it off); this extension follows the config.

### Vision

The sidecar (`clip.projector_type = glm5v`, BF16, 348 tensors) is llama.cpp's
`mtmd_graph_glm4v`: two 14 × 14 patch convolutions summed (the two frames of
a still image) plus bias; 24 blocks of RMSNorm, QKV with bias, per-head q/k
RMSNorm, 2D vision M-RoPE (four 16-dim sections), full attention, output
projection with bias, RMSNorm and a biased SwiGLU FFN (clamp 10); `post_ln`;
a 2 × 2 patch merger (`[2][2][1024][4096]` plus bias), an FC 4096 → 4096,
LayerNorm, exact GELU, and a SwiGLU 4096 → 10240 → 4096. One output row per
2 × 2 patches, placed between `<|begin_of_image|>` and `<|end_of_image|>` at
ordinary text positions (the text model has no M-RoPE). Preprocessing aligns
each side to 28 within 12,544–6,272,000 pixels, never upscales above the
minimum, pads black at the bottom right and standardizes with the CLIP mean
and std. Text attention is causal, so a prompt step may end inside an image
(E25).

### Reasoning effort

The chat template knows three efforts, `low`, `high`, and `max`, and renders
`Max` for any other value or for none. Gufo has six. The extension maps each
to the nearest template effort, and a request with no effort gets `High`:

| Gufo effort | none | `minimal` | `low` | `medium` | `high` | `xhigh` | `max` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Template | `High` | `Low` | `Low` | `High` | `High` | `Max` | `Max` |

`Max` is opt-in. On one question it used 10.9 times the tokens of `High` for
an answer 1.4 times as long. With thinking off, the effort line stays the
same and the generation prompt closes its `<think>`.

## Model files

From the GGUF headers ([gguf_bytes.py](../../../tools/glm53/gguf_bytes.py)),
Unsloth's [GGUF builds](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF):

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

Other layouts load as well: BF16 grouped experts, IQ3_S, Q4_0 and mixed
gate/up types (E37, verified on a Bartowski `IQ3_XXS` fine-tune, 129.3 GiB).

## Memory

MemTotal is 124.4 GiB.

| | `UD-Q2_K_XL` resident | `UD-Q3_K_XL` streamed |
| --- | ---: | ---: |
| Resident weights | 101.2 GiB + 1.1 GiB mmproj | 12.2 GiB (with the MTP layer's experts, E51) + 1.1 GiB mmproj |
| Expert cache | n/a | what the sessions leave, about 98 GiB by default (`--expert-cache-bytes`) |
| KDA state, per session | about 140 MiB (34 × 64 × 128 × 128 × FP32, plus conv), constant | same |
| MLA latent + indexer keys | about 15 KiB/token over 12 layers: 3.7 GiB at 256K | same |

The KDA state is constant and the sparse layers attend to at most 2,048
tokens, so decode stays flat with depth.

## Implementation

| Part | Where |
| --- | --- |
| GGUF loader, typed weight table, expert-store layout | `runtime/glm53_model.{hpp,cpp}` |
| Decoder: mHC, KDA (chunked prefill, recurrent decode), MLA with the k-pool indexer, MoE, MTP verification and rollback | `runtime/glm53_decode.{hpp,cpp}` |
| DFlash2 and DFly2 drafters, draft width policy | `runtime/glm53_dflash.cpp`, `runtime/glm53_dfly.cpp`, `runtime/glm53_draft_policy.hpp` |
| HIP kernels (WMMA dense and routed FP16, expert GEMVs, KDA, MLA, DFlash2) | `kernels/rocm/` (vendored llama.cpp MMQ in `kernels/rocm/mmq/`) |
| Vision encoder | `vision/` |
| Runner, sessions, continuation, chat template, tool calls | `runner.cpp`, `continuation_adapter.cpp`, `chat_template.cpp`, `tool_calls.cpp` |
| Expert tails, expert ranking, GGUF sizes | `tools/glm53/` |
| Correctness reference and dumps | `tools/oracle/`, `tools/probe/` |

Streamed builds use Gufo's expert store
(`<gufo/ext/experimental/expert_stream.hpp>`): three pieces per layer (gate,
up, down), 288-wide tables, the 42 trunk MoE layers. The MTP layer's experts
stay resident. The next layer's router, run on this layer's FFN input,
predicts prompt batches' experts for background reads (E14); cached experts'
FFN runs while a single-pass prompt batch's misses are read (E70). Expert
tails on a second drive (`tools/glm53/pack_expert_tails.py`) split each
expert's read across both drives (E15, E50).

## Correctness reference

The semantic reference is the authors' implementation: transformers'
`models/glm5_next/modeling_glm5_next.py` (5.25 or later) with
`zai-org/GLM-5.3-Flash`'s `config.json`.

The numeric reference is `tools/oracle/fp64_ref.py`: the same weights
dequantized exactly, every operation in float64. It is the quantized model's
true output, so it measures every implementation's own error; llama.cpp is
one more implementation measured against it, not the reference.

- `glm53_decode_probe --tokens IDS --dump DIR` and `tools/oracle/llama_dump.cpp`
  write logits (and chosen intermediates) for the same token ids;
  `tools/oracle/compare_dump.py` reports per-layer cosine and logit KL.
- Gate for every kernel change: against FP64, mean KL and top-1 agreement no
  worse than llama.cpp's on the same text, and no worse than the previous
  build. Greedy replies identical to the previous build on served prompts.
- The chunked KDA prefill must give the token-by-token recurrence's state to
  1e-5 relative (`tests/kda_chunk_test.cpp`).

Activation rounding inside the quantized matvecs (8-bit activations) is the
remaining error for any fast implementation; it compounds over 45 layers and
occasionally flips a near-tied expert choice.

Results on 2026-12-02 (`UD-Q2_K_XL`, mean KL / top-1 agreement against FP64):

| Text | llama.cpp CPU | This extension |
|---|---|---|
| Prose, 155 tokens (llama.cpp `78a8ae14`) | 0.0108 / 94.8% | 0.0088 / 96.1% |
| Markdown, first 512 tokens (llama.cpp `18264f8ee`) | 0.0389 / 87.7% | 0.0315 / 88.9% |
| Markdown, 2,820 tokens: positions < 2,051 / ≥ 2,051 (sparse selection) | – | 0.0255 / 92.8%, 0.0248 / 90.0% |

Vision: replies are not identical to llama.cpp's `mtmd`, and against float64
this extension is the closer of the two (E26).
