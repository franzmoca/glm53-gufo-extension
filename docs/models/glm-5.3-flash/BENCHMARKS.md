# GLM-5.3 Flash benchmarks

Target: Linux x86-64 AMD Strix Halo (`gfx1151`, 128 GB unified memory),
`tuned-adm active` = `accelerator-performance`.

The pinned Gufo is upstream main `56b540a43`. The sections after the first
were measured on the earlier Gufo fork pin (`617680335`), whose expert store
reads faster on long prompts (E71).

## Streamed `UD-Q3_K_XL` on upstream Gufo and on `perf/glm53-expert-store` (E71)

Served (`result/bin/gufo serve llm`), tails on a second drive, fitted cache,
real text, greedy, fresh server per run after a page-cache drop, average of
two runs, tok/s:

| | Upstream, no drafting | Branch, no drafting | Upstream, DFlash2 | Branch, DFlash2 |
| --- | ---: | ---: | ---: | ---: |
| Prefill, 1,686 tokens (single pass) | 357.1 | 374.3 | 328.9 | 346.7 |
| Prefill, 18,038 tokens (sliced) | 457.7 | 508.9 | 449.6 | 506.2 |
| Prefill, 1,504 tokens | 414.7 | 418.7 | 384.3 | 399.0 |
| **Decode, 256 tokens** | **13.25** | **13.42** | **21.86** | **22.35** |

"Branch" is Gufo `perf/glm53-expert-store` (`61e0a8079`). DFlash2 is
`GLM-5.3-Flash-DFlash2-Q4_K_M.gguf`; replies are identical across builds and
with and without it.

## Streamed `UD-Q3_K_XL`, every expert cached, prefill (E72)

Served (`gufo serve llm`, MTP), 135 GB expert cache with 100% route hits, no
tails, Gufo v0.44.0 (`6162ae2`) on a `gfx1151` host with 192 GB and a 26 GiB
GTT limit. Median of five fresh servers per side, tok/s:

| Prompt | Before E72 | E72 |
| --- | ---: | ---: |
| 13,128 tokens | 506.0 | 513.2 |
| 53,342 tokens | 470.4 | 498.9 |

## Resident `UD-Q2_K_XL` (101.2 GiB)

### `result/bin/gufo bench -p 2048 -n 128 -d 0` (`nix build`)

| Mode | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| AR (`--speculative none`) | 520.4–549.0 | 19.60 |
| MTP (`--speculative mtp`, 2 drafts) | 421.6–454.8 | 58.13 |

### Real-prompt served corpus (`result/bin/gufo serve llm`, greedy, 192 tok, `--think off`)

Exact greedy text match (`AR == MTP-2 == MTP-3`) on all 4 cases:

| Case | AR (tok/s) | MTP-2 (tok/s) | Speedup | MTP-3 (`min_p=0.5`) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose (192 tok) | 19.46 | 25.91 | 1.33× | 25.74 | 1.32× |
| C++20 code write (192 tok) | 19.90 | 30.15 | 1.51× | 29.98 | 1.51× |
| Python code edit (192 tok) | 19.85 | 32.28 | 1.63× | 33.05 | 1.66× |
| Math reasoning (192 tok) | 19.66 | 29.87 | 1.52× | 29.81 | 1.52× |
| **Served prefill (markdown)** | 2,796 tok: **459.1 tok/s** | 13,196 tok: **454.8 tok/s** | — | — | — |

### Long-prompt prefill (`glm53_decode_probe`, AR)

| Prompt length | Chunk | Time (s) | Prefill (tok/s) |
| --- | ---: | ---: | ---: |
| 2,048 | 2,048 | 3.79 | 540.2 |
| 8,192 | 2,048 | 16.03 | 511.1 |
| 8,192 | 4,096 | 15.71 | 521.4 |
| 16,384 | 2,048 | 35.95 | 455.7 |

## Streamed `UD-Q3_K_XL` with expert tails (fitted cache, about 98 GiB)

### `result/bin/gufo bench -p 2048 -n 128 -d 0 --stream-experts` (`nix build`)

Arms run in the order AR, MTP, MTP, AR, each in a fresh process. A
2,048-token prompt is a single pass, so no slicing.

| Mode | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| AR (`--speculative none`) | 333.2–350.3 | 14.42 |
| MTP (`--speculative mtp`, 2 drafts) | 311.0–323.7 | 40.0–45.2 |

### Served, one greedy request (`gufo serve`, MTP, E22)

| Prompt | Prefill (tok/s) | Decode (tok/s) |
| --- | ---: | ---: |
| 36 tokens, 512 generated | 19.3 | 17.3 |
| 14,700 tokens, 256 generated (8,192-token passes, 2,048-token slices) | 363.1 | 18.2 |

## Streamed `UD-Q3_K_XL`, every expert cached, MTP decode (E73)

Served (`gufo serve llm`, MTP), 135 GB expert cache with 100% route hits, no
tails, Gufo v0.44.0 (`6162ae2`) on a `gfx1151` host with 192 GB and a 26 GiB
GTT limit. Median of five fresh servers per side, 384 greedy tokens, tok/s:

| Request | Before E73 | E73 |
| --- | ---: | ---: |
| 69-token prompt | 24.61 | 25.33 |
| 13,128-token prompt | 26.18 | 26.94 |
| 53,342-token prompt | 23.24 | 23.80 |
