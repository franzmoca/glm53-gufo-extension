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
    args = ap.parse_args()
    tokens = len(open(os.path.join(args.ref, "tokens.txt")).read().split())
    names = sorted(
        (f[:-4] for f in os.listdir(args.ref) if f.endswith(".bin")
         and os.path.exists(os.path.join(args.probe, f)) and f != "logits.bin"),
        key=layer_key)
    for name in names:
        a = np.fromfile(os.path.join(args.ref, name + ".bin"), np.float32)
        b = np.fromfile(os.path.join(args.probe, name + ".bin"), np.float32)
        if a.size != b.size:
            print(f"{name:20s} size mismatch {a.size} vs {b.size}")
            continue
        a = a.reshape(tokens, -1).astype(np.float64)
        b = b.reshape(tokens, -1).astype(np.float64)
        cos = (a * b).sum(1) / np.maximum(
            np.linalg.norm(a, axis=1) * np.linalg.norm(b, axis=1), 1e-30)
        rel = np.linalg.norm(a - b) / max(np.linalg.norm(a), 1e-30)
        print(f"{name:20s} cos min {cos.min():.5f} mean {cos.mean():.5f}"
              f"  rel {rel:.3e}")
    la = np.fromfile(os.path.join(args.ref, "logits.bin"), np.float32)
    lb = np.fromfile(os.path.join(args.probe, "logits.bin"), np.float32)
    la = la.reshape(tokens, -1).astype(np.float64)
    lb = lb.reshape(tokens, -1).astype(np.float64)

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
