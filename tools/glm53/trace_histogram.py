#!/usr/bin/env python3
"""Expert-cache seed for streamed GLM-5.3 Flash from the store's routing traces.

Serve a corpus like the intended use with GLM53_EXPERT_TRACE=PATH, then

    python3 -I tools/glm53/trace_histogram.py --gufo /path/to/gufo \\
        --out MODEL-00001-of-0000N.gguf.expert-histogram TRACE [TRACE ...]

writes a GLM53_EXPERT_HISTOGRAM_V1 file ("block expert count" lines, most
used first); beside the first model shard, the loader seeds the cache from
it. Routes of decode and verify batches (at most --decode-rows tokens) weigh
--decode-weight, prompt-pass routes 1, so generation's experts rank first.
Every store layer in the trace is counted, including blk.45 when it streams
(E42 left it out, so its experts were seeded unprotected and evicted at each
draft step; E51). Counts are performance hints: they never change routing or
results.
"""
import argparse
import collections
import struct
import sys
from pathlib import Path

FIRST_MOE = 3  # store layer L is blk.(L + 3)
TOP_K = 8


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("traces", nargs="+", type=Path, help="GLM53_EXPERT_TRACE files")
    parser.add_argument("--out", type=Path, required=True, help="histogram to write")
    parser.add_argument("--gufo", type=Path, required=True,
                        help="Gufo checkout (for tools/expert_stream/expert_trace.py)")
    parser.add_argument("--decode-rows", type=int, default=8,
                        help="largest batch counted as decode or verify (default 8)")
    parser.add_argument("--decode-weight", type=int, default=16,
                        help="weight of a decode or verify route (default 16)")
    args = parser.parse_args()
    sys.path.insert(0, str(args.gufo / "tools" / "expert_stream"))
    from expert_trace import records  # noqa: E402

    counts = collections.Counter()
    decode = prompt = 0
    for path in args.traces:
        for kind, body in records(path):
            if kind != "P":
                continue
            n = body["n"]
            ids = struct.unpack(f"<{n * TOP_K}i", body["ids"])
            small = n <= args.decode_rows
            weight = args.decode_weight if small else 1
            if small:
                decode += n
            else:
                prompt += n
            for e in ids:
                if e >= 0:
                    counts[(body["layer"], e)] += weight
    with args.out.open("w") as f:
        f.write("GLM53_EXPERT_HISTOGRAM_V1\n")
        for (layer, e), c in sorted(counts.items(), key=lambda x: -x[1]):
            f.write(f"{layer + FIRST_MOE} {e} {c}\n")
    layers = len({layer for layer, _ in counts})
    print(f"{len(counts)} experts over {layers} layers; decode token-layers {decode}, "
          f"prompt token-layers {prompt}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
