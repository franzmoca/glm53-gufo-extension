"""Compares a glm53_decode_probe --dump directory with llama_dump's.

    uv run -q --no-project --with numpy python -I tools/oracle/compare_dump.py REF_DIR PROBE_DIR

Per tensor present in both: the cosine similarity of each token's row
(min and mean over tokens) and the relative L2 error. For logits: mean and
max KL(ref || probe) per position and top-1 agreement.
"""

import argparse
import os
import re

import numpy as np


def layer_key(name):
    m = re.match(r"(.+)-(\d+)$", name)
    return (int(m.group(2)), m.group(1)) if m else (10**6, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ref")
    ap.add_argument("probe")
    ap.add_argument("--tokens", type=int, default=0,
                    help="compare only the first N positions")
    args = ap.parse_args()

    def rows(path):
        n = len(open(os.path.join(path, "tokens.txt")).read().split()) \
            if os.path.exists(os.path.join(path, "tokens.txt")) else None
        return n

    tokens = min(n for n in (rows(args.ref), rows(args.probe)) if n)
    if args.tokens:
        tokens = min(tokens, args.tokens)

    def load(path, name):
        x = np.fromfile(os.path.join(path, name + ".bin"), np.float32)
        n = rows(path) or tokens
        return x.reshape(n, -1)[:tokens].astype(np.float64)
    names = sorted(
        (f[:-4] for f in os.listdir(args.ref) if f.endswith(".bin")
         and os.path.exists(os.path.join(args.probe, f)) and f != "logits.bin"),
        key=layer_key)
    for name in names:
        a = load(args.ref, name)
        b = load(args.probe, name)
        cos = (a * b).sum(1) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)
        print(f"{name:20s} cos min {cos.min():.5f} mean {cos.mean():.5f}"
              f"  rel {rel:.3e}")
    la = load(args.ref, "logits")
    lb = load(args.probe, "logits")

    def logp(x):
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    pa, pb = logp(la), logp(lb)
    kl = (np.exp(pa) * (pa - pb)).sum(1)
    top = (la.argmax(1) == lb.argmax(1)).mean()
    print(f"logits: KL mean {kl.mean():.5f} median {np.median(kl):.5f}"
          f" max {kl.max():.5f} (pos {kl.argmax()}), top-1 agree {top:.3f}"
          f" over {tokens} positions")


if __name__ == "__main__":
    main()
