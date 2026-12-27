# GLM-5.3 Flash for Gufo

Run Z.ai's **GLM-5.3-Flash** (320B total, 18B active; hybrid KDA linear
attention and DSA sparse attention, mHC, 288-expert MoE, native MTP, vision)
on a single AMD Strix Halo with 128 GB of unified memory.

This is a [Gufo](https://github.com/gufo-org/gufo) source extension: it builds
into Gufo's OpenAI-compatible server and CLI, with its own HIP kernels for
`gfx1151`.

- **Fits one machine.** `UD-Q2_K_XL` runs fully resident. `UD-Q3_K_XL` keeps
  its dense weights resident and streams routed experts from the SSD through
  Gufo's expert cache, optionally split across two drives.
- **Fast decoding.** The model's own MTP layer drafts, with a learned
  draft-width policy, or a DFlash2 block drafter does. Greedy output is
  identical to plain decoding.
- **A complete server.** Gufo's text API with reasoning, native tool calls,
  image input, and RAM and disk prompt caching.

Streamed `UD-Q3_K_XL`, tails on a second drive, served real text, greedy
([BENCHMARKS.md](docs/models/glm-5.3-flash/BENCHMARKS.md)):

| Gufo | Drafting | Prefill, 1.7K tokens | Prefill, 18K tokens | Decode |
| --- | --- | ---: | ---: | ---: |
| Upstream | none | 357 tok/s | 458 tok/s | 13.3 tok/s |
| Upstream | DFlash2 | 329 tok/s | 450 tok/s | 21.9 tok/s |
| [Expert store branch](#faster-expert-streaming) | none | 374 tok/s | 509 tok/s | 13.4 tok/s |
| [Expert store branch](#faster-expert-streaming) | DFlash2 | 347 tok/s | 506 tok/s | 22.4 tok/s |

Maintainer: Francesco Moca ([@franzmoca](https://github.com/franzmoca)).
[Report bugs here](https://github.com/franzmoca/glm53-gufo-extension/issues),
with the GGUF file names when a model does not load.

## Models

[Unsloth's GGUF builds](https://huggingface.co/unsloth/GLM-5.3-Flash-GGUF):

| Build | Size | Runs |
| --- | ---: | --- |
| `UD-Q2_K_XL` | 101.2 GiB | Resident |
| `UD-Q3_K_XL` | 137.4 GiB | `--stream-experts` |
| `mmproj-BF16.gguf` | 1.1 GiB | Vision projector, optional |

Fine-tunes with the same architecture load too, including BF16 grouped
experts, IQ3_S, Q4_0 and mixed gate/up layouts (tested on a Bartowski
`IQ3_XXS` fine-tune).

The DFlash2 drafter is
[incoai's GLM-5.3-Flash-DFlash2](https://huggingface.co/incoai/GLM-5.3-Flash-DFlash2),
as [Anbeeld's GGUFs](https://huggingface.co/Anbeeld/GLM-5.3-Flash-DFlash2-GGUF):
`Q4_K_M` (0.69 GB) is faster than `Q8_0` at the same acceptance.

## Quick start

Build Gufo with the extension. The `flake.lock` pins the Gufo revision it was
validated with:

```sh
git clone https://github.com/franzmoca/glm53-gufo-extension
cd glm53-gufo-extension
nix build    # ./result/bin/gufo
```

Without Nix, with
[Gufo's prerequisites](https://github.com/gufo-org/gufo#build-from-source):

```sh
git clone https://github.com/gufo-org/gufo
cd gufo
cmake --preset release -DGUFO_EXTENSION_DIRS=/path/to/glm53-gufo-extension
cmake --build --preset release --parallel 4
```

Download streamed `UD-Q3_K_XL` and serve it with MTP drafting:

```sh
hf download unsloth/GLM-5.3-Flash-GGUF --include "UD-Q3_K_XL/*" --local-dir glm53
./result/bin/gufo serve llm \
  --model glm53/UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf \
  --stream-experts --speculative mtp
```

Without `--speculative`, the server decodes one token at a time. For the
DFlash2 drafter, pass `--dflash-model GLM-5.3-Flash-DFlash2-Q4_K_M.gguf`
instead. For image input, see [Image input](#image-input).

The expert cache is pinned memory, so the server needs an unlimited memlock
limit (`ulimit -l unlimited`, or `LimitMEMLOCK=infinity` in a systemd unit).

## Streaming experts

With `--stream-experts`, the dense weights (12.2 GiB, with the MTP layer's
experts) stay resident and the 42 trunk MoE layers' routed experts are read
from the SSD into a cache that takes the memory the sessions leave, about
98 GiB by default (`--expert-cache-bytes` caps it). The cache is filled at
startup, so the first requests mostly hit.

**A second drive** adds its read bandwidth. Pack the back part of every
expert into a tails file on it, and link the file beside the first shard:

```sh
uv run -q --no-project --with gguf --with numpy python -I \
  tools/glm53/pack_expert_tails.py \
  --model glm53/UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf \
  --out /second-drive/GLM-5.3-Flash-UD-Q3_K_XL.expert-tails --head 0.5
ln -s /second-drive/GLM-5.3-Flash-UD-Q3_K_XL.expert-tails \
  glm53/UD-Q3_K_XL/GLM-5.3-Flash-UD-Q3_K_XL-00001-of-00004.gguf.expert-tails
```

Each missing expert is then read from both drives at once; replies do not
change.

`--head` is the share of each expert read from the model's drive; the tails
file holds the rest, so it takes about `1 - head` of the streamed experts'
size (about 60 GiB at 0.5 for `UD-Q3_K_XL`). A miss waits for the slower of
its two reads, so the best share makes both drives finish together:

```text
head = model drive rate / (model drive rate + tails drive rate)
```

Equal drives give 0.5, the default. With a model drive reading 6.0 GB/s and
a tails drive reading 4.6 GB/s while serving, it is 6.0 / 10.6 = 0.566,
which cut the read wait per token by 9% against 0.5 (E50 in
[EXPERIMENTS.md](docs/models/glm-5.3-flash/EXPERIMENTS.md)). Measure each
drive's rate for random 1 MiB reads with a few in flight, reading any large
file on it (read only):

```sh
fio --name=rate --readonly --filename=/path/to/large/file --rw=randread \
  --bs=1M --iodepth=4 --ioengine=io_uring --direct=1 --runtime=20 --time_based
```

A different share only needs the tails file packed again; the model files
stay as they are.

## Image input

Images need the vision projector, `mmproj-BF16.gguf` (1.1 GiB). The server
finds it beside the model's first shard or one directory up, where
`hf download` puts it next to the build folders:

```sh
hf download unsloth/GLM-5.3-Flash-GGUF --include mmproj-BF16.gguf --local-dir glm53
```

`--mmproj PATH` names it explicitly. Without a projector, requests with
images are refused; text works as usual.

How the vision tower uses memory depends on how it was found:

- **Resident model, or `--mmproj` given:** it loads at startup and stays in
  GPU memory.
- **Streamed experts, projector found beside the model:** it loads on demand.
  When a prompt's prefill reaches its first image, the expert cache gives up
  its coldest experts to make room, the tower loads and encodes the images,
  and it unloads as soon as the prefill is past the last image. The cache
  then grows back as missed experts are read again. Text-only requests never
  load it, so decoding always has the full cache.

On demand, each request with images pays the tower's load and some extra
expert reads afterwards. Pass `--mmproj` to keep it loaded instead, at the
cost of 1.1 GiB of expert cache for every request.

## Faster expert streaming

The extension builds on upstream Gufo. A Gufo branch,
[`perf/glm53-expert-store`](https://github.com/franzmoca/gufo/tree/perf/glm53-expert-store),
carries expert store changes that suit this model and are not upstream yet:
long prompts prefill 11-13% faster, short ones 1-5%, and decode is up to 2%
faster, with identical replies. Build the extension on it:

```sh
nix build --override-input gufo \
  github:franzmoca/gufo/61e0a8079dda4b0bf755bdb0597e4c17f7de0f1c
```

Without Nix, clone that branch instead of upstream Gufo in the build steps
above. The extension detects the branch's store and uses its two-stage
expert reads; nothing else changes.

## Options

| Option | Default | |
| --- | --- | --- |
| `--speculative mtp\|dflash2\|off` | `off` (`dflash2` with `--dflash-model`) | Draft with the model's MTP layer or a DFlash2 drafter |
| `--mtp-drafts N` | 4 | Most MTP drafts per step (1 to 7); the width policy drafts fewer when acceptance is low |
| `--dflash-model PATH` | | DFlash2 drafter GGUF |
| `--stream-experts` | automatic | Stream routed experts; on by itself when the model does not fit memory |
| `--expert-cache-bytes N` | what the sessions leave | Cap the expert cache |

## Documentation

- [MODEL.md](docs/models/glm-5.3-flash/MODEL.md): the architecture, builds,
  memory, code map and correctness reference.
- [BENCHMARKS.md](docs/models/glm-5.3-flash/BENCHMARKS.md): speed, and how it
  was measured.
- [EXPERIMENTS.md](docs/models/glm-5.3-flash/EXPERIMENTS.md): every
  optimization tried, kept or not, with its numbers.
- [BACKLOG.md](docs/models/glm-5.3-flash/BACKLOG.md): open work.
- [CHANGELOG.md](CHANGELOG.md): user-facing changes.

## License

MIT, see [LICENSE](LICENSE). Code derived from llama.cpp and ds4.c keeps its
notice in [LICENSE.ds4](LICENSE.ds4); Gufo's license is in
[LICENSES/gufo.txt](LICENSES/gufo.txt).
