# AGENTS.md

This repository is a Gufo source extension: the GLM-5.3 Flash engine (provider
`glm53`, architecture `glm5-next`), its kernels, tools and documentation. The
production target is Linux x86-64 AMD Strix Halo (`gfx1151`). The plan is
[docs/models/glm-5.3-flash/PLAN.md](docs/models/glm-5.3-flash/PLAN.md).

## Build

```sh
nix build                    # Gufo with this extension: ./result/bin/gufo
nix flake update gufo        # move the pinned upstream Gufo (flake.lock)
```

The flake builds tracked files only; stage new files before `nix build`.
Tests and development builds run from a Gufo checkout at the pinned revision,
with this repository as an extension directory:

```sh
cd /path/to/gufo
nix develop -c cmake --preset gpu-test -B build/glm53 \
  -DGUFO_EXTENSIONS='*' -DGUFO_EXTENSION_DIRS=/path/to/glm53-gufo-extension
nix develop -c cmake --build build/glm53 --target glm53flash_tests
cd build/glm53 && nix develop /path/to/gufo -c ctest -R '^glm53flash\.' --output-on-failure
```

## Extension API

Code includes Gufo only through `<gufo/ext/...>`. When the extension needs
something the API lacks, change upstream Gufo first: one small PR with its
`ext-api` change record, described on Gufo's own terms.

## Correctness

llama.cpp's `glm5-next` (`src/models/glm5-next.cpp`, from `649dcb103`) on the
same GGUF is the oracle. A kernel change keeps greedy tokens identical on the
plan's prompt set and mean KL within the plan's gate; report the numbers.

## Formatting

`.clang-format` applies to new and changed C++ lines. Check the files you
touched with `clang-format --dry-run`.

## Measuring

Measure with `result/bin/gufo` from `nix build`. Same host rules as the ds41
extension: `tuned-adm active` is `accelerator-performance`, never pin GPU
clocks, a fresh server per arm, ABBA order, nothing built during timing runs,
identical replies before reading timings, and noisy results reported as
inconclusive.

## Documentation

Model documentation lives in `docs/models/glm-5.3-flash/`: `PLAN.md`,
`EXPERIMENTS.md` (one `E<n>` section per experiment), `BACKLOG.md`,
`BENCHMARKS.md`, `QUALITY.md`. Committed artifacts contain no usernames, host
names or private paths.

## Development

- Conventional Commits with a single-line message, scope `glm53`.
- Use `gh` for GitHub operations after checking `gh auth status`.
