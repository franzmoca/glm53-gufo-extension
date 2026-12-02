"""Compares a glm53_decode_probe --dump directory with llama_dump's.

    uv run -q --no-project --with numpy python -I tools/oracle/compare_dump.py REF_DIR PROBE_DIR

Per tensor present in both: the cosine similarity of each token's row
(min and mean over tokens) and the relative L2 error. For logits: mean and
max KL(ref || probe) per position and top-1 agreement.
"""

import argparse
import os
import sys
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
    ap.add_argument("--split", type=int, default=0,
                    help="also report logits for positions < N and >= N")
    args = ap.parse_args()

    def rows(path):
        n = len(open(os.path.join(path, "tokens.txt")).read().split()) \
            if os.path.exists(os.path.join(path, "tokens.txt")) else None
        return n

    known = [n for n in (rows(args.ref), rows(args.probe)) if n]
    if not known and not args.tokens:
        sys.exit("no tokens.txt in either dump: pass --tokens N")
    tokens = min(known + ([args.tokens] if args.tokens else []))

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
    la = load(args.ref, "logits").astype(np.float32)
    lb = load(args.probe, "logits").astype(np.float32)

    def logp(x):
        x = x.astype(np.float64)
        x = x - x.max(1, keepdims=True)
        return x - np.log(np.exp(x).sum(1, keepdims=True))

    kl = np.empty(tokens)
    agree = np.empty(tokens, dtype=bool)
    for r0 in range(0, tokens, 256):  # bounded memory for long prompts
        pa, pb = logp(la[r0:r0 + 256]), logp(lb[r0:r0 + 256])
        kl[r0:r0 + 256] = (np.exp(pa) * (pa - pb)).sum(1)
        agree[r0:r0 + 256] = pa.argmax(1) == pb.argmax(1)

    def report(label, sel):
        k = kl[sel]
        print(f"logits{label}: KL mean {k.mean():.5f} median {np.median(k):.5f}"
              f" max {k.max():.5f}, top-1 agree {agree[sel].mean():.3f}"
              f" over {k.size} positions")

    report("", slice(None))
    if 0 < args.split < tokens:
        report(f" [<{args.split}]", slice(0, args.split))
        report(f" [>={args.split}]", slice(args.split, None))


if __name__ == "__main__":
    main()
