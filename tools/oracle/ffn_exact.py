"""Layer-0 dense FFN of both dumps (llama_dump and the probe, run from the
directory holding l0/ and l0_probe/) against FP64 math on the dequantized
weights: each side's relative error on its own input."""
import sys, numpy as np
sys.path.insert(0, "__import__("os").environ["LLAMA_GGUF_PY"]")
from gguf import GGUFReader
from gguf.quants import dequantize
import glob
readers = [GGUFReader(p) for p in sorted(glob.glob(__import__("os").environ["GLM53_GGUF_DIR"] + "/*.gguf"))]
W = {}
for t in (t for r in readers for t in r.tensors):
    if t.name in ("blk.0.ffn_gate.weight", "blk.0.ffn_up.weight", "blk.0.ffn_down.weight"):
        W[t.name.split(".")[2]] = dequantize(t.data, t.tensor_type).astype(np.float64).reshape(int(t.shape[1]), int(t.shape[0]))
def ffn(x):
    g = np.minimum(x @ W["ffn_gate"].T, 10.0); u = np.clip(x @ W["ffn_up"].T, -10, 10)
    return (g / (1 + np.exp(-g)) * u) @ W["ffn_down"].T
def rel(a, b): return np.linalg.norm(a - b) / np.linalg.norm(b)
for side in ("l0", "l0_probe"):
    x = np.fromfile(f"{side}/ffn_norm-0.bin", np.float32).reshape(-1, 4096).astype(np.float64)
    y = np.fromfile(f"{side}/ffn_out-0.bin", np.float32).reshape(-1, 4096).astype(np.float64)
    print(side, "rel err vs exact FP64 on own input:", f"{rel(y, ffn(x)):.3e}")
