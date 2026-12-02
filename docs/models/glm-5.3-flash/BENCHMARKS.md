# GLM-5.3 Flash benchmarks

Target: Linux x86-64 AMD Strix Halo (`gfx1151`, 128 GB unified memory),
`tuned-adm active` = `accelerator-performance`.

## Resident `UD-Q2_K_XL` (101.2 GiB)

### `result/bin/gufo bench -p 2048 -n 128 -d 0` (`nix build`)

| Mode | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| AR (`--speculative none`) | 478.7–515.6 | 19.39 |
| MTP (`--speculative mtp`, 2 drafts) | 403.7–454.8 | 58.00 |

### Real-prompt served corpus (`result/bin/gufo serve llm`, greedy, 192 tok, `--think off`)

Exact greedy text match (`AR == MTP-2 == MTP-3`) on all 4 cases:

| Case | AR (tok/s) | MTP-2 (tok/s) | Speedup | MTP-3 (`min_p=0.5`) | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| Prose (192 tok) | 19.46 | 25.91 | 1.33× | 25.74 | 1.32× |
| C++20 code write (192 tok) | 19.90 | 30.15 | 1.51× | 29.98 | 1.51× |
| Python code edit (192 tok) | 19.85 | 32.28 | 1.63× | 33.05 | 1.66× |
| Math reasoning (192 tok) | 19.66 | 29.87 | 1.52× | 29.81 | 1.52× |
| **Served prefill (markdown)** | 2,796 tok: **459.1 tok/s** | 13,196 tok: **454.8 tok/s** | — | — | — |

### Long-prompt prefill (`glm53_decode_probe`, chunk 2,048, AR)

| Prompt length | Time (s) | Prefill (tok/s) |
| --- | ---: | ---: |
| 2,048 | 4.18 | 489.4 |
| 8,192 | 17.42 | 470.3 |
| 16,384 | 35.95 | 455.7 |
