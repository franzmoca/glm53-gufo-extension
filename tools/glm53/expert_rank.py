#!/usr/bin/env python3
"""Expert-cache seeds for streamed GLM-5.3 Flash from llama.cpp imatrix files.

A GGUF imatrix (llama-imatrix --output-format gguf) holds, for each routed
expert tensor, the tokens every expert received during calibration
(`blk.N.ffn_gate_exps.weight.counts`, one value per expert). Each file's
counts are taken as per-layer shares and averaged over the files, so every
calibration set weighs the same.

    uv run -q --no-project --with gguf --with numpy python -I \\
        tools/glm53/expert_rank.py IMATRIX.gguf [IMATRIX.gguf ...] \\
        --histogram MODEL.gguf.expert-histogram

--histogram writes a GLM53_EXPERT_HISTOGRAM_V1 file ("block expert count"
lines, most used first); placed beside the first model shard, the loader
seeds the cache from it. Counts are performance hints: they never change
routing or results. The public calibration imatrices did not beat an
unranked seed on our own text (EXPERIMENTS.md E11).
"""
import argparse
from pathlib import Path

import numpy as np
from gguf import GGUFReader

FIRST_MOE = 3  # blk.0-2 are dense
N_MOE = 42  # blk.3-44; blk.45 (MTP) keeps its experts resident
N_EXPERT = 288
SCALE = 1_000_000  # histogram counts: per-layer shares in millionths


def shares(path):
    counts = np.zeros((N_MOE, N_EXPERT))
    seen = set()
    for t in GGUFReader(path).tensors:
        name = t.name
        if not name.endswith(".ffn_gate_exps.weight.counts"):
            continue
        block = int(name.split(".")[1])
        if not FIRST_MOE <= block < FIRST_MOE + N_MOE:
            continue
        data = np.asarray(t.data, dtype=np.float64).reshape(-1)
        if data.size != N_EXPERT:
            raise ValueError(f"{path}: {name} has {data.size} experts")
        counts[block - FIRST_MOE] = data
        seen.add(block)
    if len(seen) != N_MOE:
        raise ValueError(f"{path}: expert counts for {len(seen)} of {N_MOE} layers")
    if np.any(counts.sum(1) <= 0):
        raise ValueError(f"{path}: a layer has no routed tokens")
    return counts / counts.sum(1, keepdims=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("imatrix", nargs="+", type=Path)
    ap.add_argument("--histogram", type=Path, required=True)
    args = ap.parse_args()

    share = sum(shares(p) for p in args.imatrix) / len(args.imatrix)
    # Every layer routes the same tokens, so shares compare across layers.
    flat = share.reshape(-1)
    order = np.lexsort((np.arange(flat.size), -flat))  # stable: ties by index
    with args.histogram.open("x", encoding="ascii") as f:
        f.write("GLM53_EXPERT_HISTOGRAM_V1\n")
        for index in order:
            count = max(1, int(round(flat[index] * SCALE)))
            f.write(f"{index // N_EXPERT + FIRST_MOE} {index % N_EXPERT} {count}\n")
    print(f"wrote {args.histogram}: {order.size} experts")


if __name__ == "__main__":
    main()
