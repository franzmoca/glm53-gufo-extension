"""FP64 reference of GLM-5.3 Flash's vision encoder (`glm5v` mmproj).

Follows llama.cpp's mtmd_graph_glm4v with the glm5v preprocessor: each side
aligned up to 28 within the pixel budget (never upscaled above the minimum),
the content resized with Pillow's bicubic to the top left of a black
canvas, CLIP standardization; two patch convolutions summed plus bias; 24
pre-norm blocks (RMSNorm, fused QKV
with bias, per-head q/k RMSNorm, 2D vision RoPE, full attention, output
projection with bias, RMSNorm, SwiGLU with bias and clamp); post RMSNorm; a
2 x 2 patch merger, FC, LayerNorm, exact GELU and a clamped SwiGLU.

    LLAMA_GGUF_PY=.../llama.cpp/gguf-py uv run -q --no-project \\
      --with numpy --with pyyaml --with pillow python -I \\
      tools/oracle/vision_ref.py MMPROJ.gguf IMAGE OUT_DIR [--layers N]

Writes OUT_DIR/<stage>.bin (F32) for the stages llama.cpp names:
patch_bias, layer_out-<i>, vit_out, after_fc_proj and after_ffn_proj
(patches in merge-block order: 2 x 2 blocks row-major, each dy, dx).
"""

import math
import os
import sys

import numpy as np
from PIL import Image

sys.path.insert(0, os.environ["LLAMA_GGUF_PY"])
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

PATCH = 14
MERGE = 2
EPS = 1e-5


def main():
    path, image_path, out = sys.argv[1:4]
    layers = int(sys.argv[sys.argv.index("--layers") + 1]) if "--layers" in sys.argv else None
    reader = GGUFReader(path)
    meta = {k: f.contents() for k, f in reader.fields.items() if k.startswith("clip.")}
    tensors = {t.name: t for t in reader.tensors}

    def W(name):
        t = tensors[name]
        a = dequantize(t.data, t.tensor_type).astype(np.float64)
        return a.reshape([int(x) for x in reversed(t.shape)])

    hidden = meta["clip.vision.embedding_length"]
    heads = meta["clip.vision.attention.head_count"]
    head_dim = hidden // heads
    n_layer = meta["clip.vision.block_count"] if layers is None else layers
    clamp = meta["clip.vision.swiglu_clamp"]
    mean = np.array(meta["clip.vision.image_mean"])
    std = np.array(meta["clip.vision.image_std"])
    min_px = meta["clip.vision.image_min_pixels"]
    max_px = meta["clip.vision.image_max_pixels"]
    os.makedirs(out, exist_ok=True)

    def save(name, a):
        a.astype(np.float32).tofile(os.path.join(out, name + ".bin"))

    # Preprocessing (mtmd_image_preprocessor_glm5v); the resize is bicubic
    # only when the image does not fit its aligned canvas.
    img = Image.open(image_path).convert("RGB")
    width, height = img.size
    factor = PATCH * MERGE
    align = lambda v: (v + factor - 1) // factor * factor  # noqa: E731
    ch, cw = align(height), align(width)
    if ch * cw < min_px:
        s = math.sqrt(min_px / (height * width))
        ch, cw = align(max(1, math.ceil(height * s))), align(max(1, math.ceil(width * s)))
    if ch * cw > max_px:
        lo, hi, best = 1, height, (factor, factor)
        while lo <= hi:
            mid = (lo + hi) // 2
            w2 = max(1, width * mid // height)
            if align(mid) * align(w2) <= max_px:
                best, lo = (align(mid), align(w2)), mid + 1
            else:
                hi = mid - 1
        ch, cw = best
    scale = min(ch / height, cw / width)
    if height * width >= min_px:
        scale = min(1.0, scale)
    content_h = max(1, min(ch, math.floor(height * scale)))
    content_w = max(1, min(cw, math.floor(width * scale)))
    if (content_w, content_h) != (width, height):
        # Pillow's bicubic, which llama.cpp's RESIZE_ALGO_BICUBIC copies.
        img = img.resize((content_w, content_h), Image.BICUBIC, reducing_gap=None)
    canvas = np.zeros((ch, cw, 3))
    canvas[:content_h, :content_w] = np.asarray(img, dtype=np.float64)
    pixels = (canvas / 255.0 - mean) / std  # [H][W][3]

    px, py = cw // PATCH, ch // PATCH
    n = px * py
    # Patch order: 2 x 2 merge blocks row-major, inside each dy then dx.
    order = []
    for ty in range(py // MERGE):
        for tx in range(px // MERGE):
            for dy in range(MERGE):
                for dx in range(MERGE):
                    order.append((ty * MERGE + dy, tx * MERGE + dx))
    patches = np.empty((n, 3, PATCH, PATCH))
    for i, (y, x) in enumerate(order):
        patches[i] = pixels[y * PATCH:(y + 1) * PATCH, x * PATCH:(x + 1) * PATCH].transpose(2, 0, 1)
    conv = W("v.patch_embd.weight") + W("v.patch_embd.weight.1")  # [1024][3][14][14]
    h = patches.reshape(n, -1) @ conv.reshape(hidden, -1).T + W("v.patch_embd.bias")
    save("patch_bias", h)

    def rms(x, w):
        return x / np.sqrt((x * x).mean(-1, keepdims=True) + EPS) * w

    # Vision RoPE: dims [0, 16) by row, [16, 32) by column, pairs (i, i + 32).
    pos = np.array(order, dtype=np.float64)  # (y, x)
    freq = 10000.0 ** (-np.arange(16) * 2.0 / 32.0)
    angle = np.concatenate([pos[:, :1] * freq, pos[:, 1:] * freq], axis=1)  # [n][32]
    cos, sin = np.cos(angle)[:, None, :], np.sin(angle)[:, None, :]

    def rope(x):  # [n][heads][64]
        a, b = x[..., :32], x[..., 32:]
        return np.concatenate([a * cos - b * sin, b * cos + a * sin], axis=-1)

    for il in range(n_layer):
        p = f"v.blk.{il}."
        a = rms(h, W(p + "ln1.weight"))
        qkv = a @ W(p + "attn_qkv.weight").T + W(p + "attn_qkv.bias")
        q, k, v = (qkv[:, i * hidden:(i + 1) * hidden].reshape(n, heads, head_dim) for i in range(3))
        q = rope(rms(q, W(p + "attn_q_norm.weight")))
        k = rope(rms(k, W(p + "attn_k_norm.weight")))
        attn = np.empty((n, heads, head_dim))
        for hd in range(heads):
            s = q[:, hd] @ k[:, hd].T / math.sqrt(head_dim)
            s = np.exp(s - s.max(-1, keepdims=True))
            attn[:, hd] = (s / s.sum(-1, keepdims=True)) @ v[:, hd]
        h = h + attn.reshape(n, hidden) @ W(p + "attn_out.weight").T + W(p + "attn_out.bias")
        b = rms(h, W(p + "ln2.weight"))
        gate = np.minimum(b @ W(p + "ffn_gate.weight").T + W(p + "ffn_gate.bias"), clamp)
        up = np.clip(b @ W(p + "ffn_up.weight").T + W(p + "ffn_up.bias"), -clamp, clamp)
        h = h + (gate / (1 + np.exp(-gate)) * up) @ W(p + "ffn_down.weight").T + W(p + "ffn_down.bias")
        save(f"layer_out-{il}", h)
        print(f"layer {il}", flush=True)
    if layers is not None:
        return
    h = rms(h, W("v.post_ln.weight"))
    save("vit_out", h)

    # 2 x 2 merger: merger[o][c][dy][dx] over the block's four patches.
    merger = W("mm.patch_merger.weight")  # [4096][1024][2][2]
    blocks = h.reshape(n // 4, MERGE, MERGE, hidden)  # [blk][dy][dx][c]
    m = np.einsum("bydc,ocyd->bo", blocks, merger) + W("mm.patch_merger.bias")
    m = m @ W("mm.model.fc.weight").T
    mu = m.mean(-1, keepdims=True)
    var = ((m - mu) ** 2).mean(-1, keepdims=True)
    m = (m - mu) / np.sqrt(var + EPS) * W("mm.post_norm.weight") + W("mm.post_norm.bias")
    m = 0.5 * m * (1 + np.vectorize(math.erf)(m / math.sqrt(2)))
    save("after_fc_proj", m)
    gate = np.minimum(m @ W("mm.gate.weight").T, clamp)
    up = np.clip(m @ W("mm.up.weight").T, -clamp, clamp)
    m = (gate / (1 + np.exp(-gate)) * up) @ W("mm.down.weight").T
    save("after_ffn_proj", m)


if __name__ == "__main__":
    main()
