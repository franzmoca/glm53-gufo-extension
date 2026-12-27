# AGENTS.md

This repository is a Gufo source extension: the GLM-5.3 Flash engine (provider
`glm53`, architecture `glm5-next`), its kernels, tools and documentation. The
production target is Linux x86-64 AMD Strix Halo (`gfx1151`). The model, its
builds, the code map and the correctness reference are in
[docs/models/glm-5.3-flash/MODEL.md](docs/models/glm-5.3-flash/MODEL.md).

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

`tools/oracle/fp64_ref.py` (the same weights, every operation in float64) is
the numeric reference; llama.cpp's `glm5-next` on the same GGUF is one more
implementation measured against it. A kernel change keeps greedy replies
identical and mean KL within the gate in MODEL.md "Correctness reference";
report the numbers.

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

Model documentation lives in `docs/models/glm-5.3-flash/`: `MODEL.md`,
`EXPERIMENTS.md` (one `E<n>` section per experiment), `BACKLOG.md`,
`BENCHMARKS.md`. Committed artifacts contain no usernames, host names or
private paths, and describe fine-tunes by uploader and format, never by name.

## Development

- Conventional Commits with a single-line message, scope `glm53`.
- Add each user-facing change to the `Unreleased` section of
  [CHANGELOG.md](CHANGELOG.md), linking its experiment or PR.
- Use `gh` for GitHub operations after checking `gh auth status`.

## Releasing

A release is one `chore(glm53): release X.Y.Z` commit on `main` and its tag:

1. Set `version` in `extension.json`, and move `Unreleased` in `CHANGELOG.md`
   to `## X.Y.Z (YYYY-MM-DD)`, naming the pinned Gufo revision and the
   extension API it needs. Leave an empty `Unreleased` above it.
2. On the build at that pin, run the `glm53flash.*` tests and check that a
   served greedy reply is the same with and without MTP drafting. Record the
   results in the release PR.
3. After the commit merges, tag it and push the tag:
   `git tag -a vX.Y.Z -m X.Y.Z <commit> && git push origin vX.Y.Z`.
   `.github/workflows/release.yml` checks the tag against `extension.json` and
   publishes the changelog section as the GitHub release.

Raise the minor version when the Gufo pin or the extension API requirement
changes, and the patch version for fixes on the same pin.
