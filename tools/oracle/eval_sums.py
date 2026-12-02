"""Compares llama-eval-callback tensor sums with glm53_decode_probe --tap.

    python3 -I tools/oracle/eval_sums.py EVAL.txt PROBE.txt

EVAL.txt is llama-eval-callback's output for the same prompt; PROBE.txt the
probe's. Prints, per probe tap in order, both sums and their relative
difference, flagging the first tap that departs by more than --tol.
"""

import argparse
import math
import re


def eval_sums(path):
    sums = {}
    name = None
    head = re.compile(r"common_debug_cb_eval:\s+(.+?) = \(")
    for line in open(path, encoding="utf-8", errors="replace"):
        m = head.match(line)
        if m:
            name = m.group(1).strip()
            continue
        if name is not None and line.strip().startswith("sum = "):
            sums.setdefault(name, float(line.split("=")[1]))
            name = None
    return sums


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("eval")
    ap.add_argument("probe")
    ap.add_argument("--tol", type=float, default=0.02)
    args = ap.parse_args()
    ref = eval_sums(args.eval)
    flagged = False
    for line in open(args.probe, encoding="utf-8"):
        if not line.startswith("TAP "):
            continue
        key, rest = line[4:].split(" ", 1)
        got = float(rest.split()[0].split("=")[1])
        want = ref.get(key)
        if want is None:
            print(f"{key:28s} probe {got:14.4f}  (no reference)")
            continue
        rel = abs(got - want) / max(abs(want), 1e-3)
        mark = ""
        if rel > args.tol or math.isnan(got):
            mark = "  <-- FIRST" if not flagged else "  <--"
            flagged = True
        print(f"{key:28s} probe {got:14.4f} ref {want:14.4f} rel {rel:.2e}{mark}")


if __name__ == "__main__":
    main()
