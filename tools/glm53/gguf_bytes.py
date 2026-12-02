#!/usr/bin/env python3
"""Bytes per tensor class and quant type of a (split) glm5-next GGUF.

Reads only the GGUF headers, so the shards may be truncated: the first shard
in full (it holds the tokenizer) and the first 8 MiB of the others suffice.

    python3 -I tools/glm53/gguf_bytes.py MODEL-0000*-of-0000N.gguf [--meta] [--tensors PREFIX]
"""
import argparse
import collections
import re
import struct

# ggml type id: (name, elements per block, bytes per block)
TYPES = {
    0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20),
    6: ("Q5_0", 32, 22), 7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34),
    10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110), 12: ("Q4_K", 256, 144),
    13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 16: ("IQ2_XXS", 256, 66),
    17: ("IQ2_XS", 256, 74), 18: ("IQ3_XXS", 256, 98), 19: ("IQ1_S", 256, 50),
    20: ("IQ4_NL", 32, 18), 21: ("IQ3_S", 256, 110), 22: ("IQ2_S", 256, 82),
    23: ("IQ4_XS", 256, 136), 29: ("IQ1_M", 256, 56), 30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}
SCALARS = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?",
           10: "Q", 11: "q", 12: "d"}
TRUNK_LAYERS = 45  # blk.45 is the nextn (MTP) layer


def read(f, fmt):
    fmt = "<" + fmt
    return struct.unpack(fmt, f.read(struct.calcsize(fmt)))


def read_str(f):
    (n,) = read(f, "Q")
    return f.read(n).decode("utf-8", "replace")


def read_value(f, t):
    if t == 8:
        return read_str(f)
    if t == 9:
        at, n = read(f, "IQ")
        return [read_value(f, at) for _ in range(n)]
    return read(f, SCALARS[t])[0]


def parse(paths):
    meta, tensors = {}, []
    for path in paths:
        with open(path, "rb") as f:
            if f.read(4) != b"GGUF":
                raise SystemExit(f"{path}: not a GGUF file")
            read(f, "I")
            n_tensors, n_kv = read(f, "QQ")
            for _ in range(n_kv):
                key = read_str(f)
                (t,) = read(f, "I")
                value = read_value(f, t)
                if not (isinstance(value, list) and len(value) > 64):
                    meta[key] = value
            for _ in range(n_tensors):
                name = read_str(f)
                (nd,) = read(f, "I")
                dims = read(f, "Q" * nd)
                (t,) = read(f, "I")
                read(f, "Q")
                tensors.append((name, dims, t))
    return meta, tensors


def tensor_class(name):
    m = re.match(r"blk\.(\d+)\.", name)
    if m and int(m.group(1)) >= TRUNK_LAYERS:
        return "mtp routed" if "_exps" in name else "mtp"
    if "_exps" in name:
        return "routed"
    if "_shexp" in name:
        return "shared"
    if not m:
        return "output" if name.startswith("output") else "token_embd"
    if re.search(r"ffn_(gate|up|down)\.", name):
        return "dense_ffn"
    if "indexer" in name:
        return "indexer"
    if "hc_" in name:
        return "mhc"
    if "ffn_gate_inp" in name or "exp_probs" in name:
        return "router"
    return "attn"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("shards", nargs="+")
    ap.add_argument("--meta", action="store_true", help="print non-tokenizer metadata")
    ap.add_argument("--tensors", metavar="PREFIX", help="list tensors whose name starts with PREFIX")
    args = ap.parse_args()
    meta, tensors = parse(args.shards)
    if args.meta:
        for k, v in sorted(meta.items()):
            if not k.startswith("tokenizer") and "chat_template" not in k:
                print(f"{k} = {v}")
    by_type = collections.defaultdict(collections.Counter)
    total = collections.Counter()
    for name, dims, t in tensors:
        tname, block, block_bytes = TYPES.get(t, (f"T{t}", 1, 0))
        n = 1
        for d in dims:
            n *= d
        size = n // block * block_bytes
        c = tensor_class(name)
        by_type[c][tname] += size
        total[c] += size
        if args.tensors and name.startswith(args.tensors):
            print(f"  {name} {dims} {tname}")
    gib = 1024**3
    for c in sorted(total, key=lambda c: -total[c]):
        types = ", ".join(f"{k} {v / gib:.2f}" for k, v in by_type[c].most_common())
        print(f"{c:11s} {total[c] / gib:8.2f} GiB  {types}")
    print(f"total       {sum(total.values()) / gib:8.2f} GiB, {len(tensors)} tensors")


if __name__ == "__main__":
    main()
