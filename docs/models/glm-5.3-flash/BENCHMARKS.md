# GLM-5.3 Flash benchmarks

Target: Linux x86-64 AMD Strix Halo (`gfx1151`, 128 GB unified memory),
`tuned-adm active` = `accelerator-performance`.

## Resident `UD-Q2_K_XL` (101.2 GiB)

### `result/bin/gufo bench -p 2048 -n 128 -d 0` (`nix build`)

| Mode | `pp2048` (tok/s) | `tg128` (tok/s) |
| --- | ---: | ---: |
| AR (`--speculative none`) | 515.6 | 19.22 |
| MTP (`--speculative mtp`, 2 drafts) | 454.8 | 56.90 |

### Long-prompt prefill (`glm53_decode_probe`, chunk 2,048, AR)

| Prompt length | Time (s) | Prefill (tok/s) |
| --- | ---: | ---: |
| 2,048 | 4.18 | 489.4 |
| 8,192 | 17.42 | 470.3 |
| 16,384 | 35.95 | 455.7 |
