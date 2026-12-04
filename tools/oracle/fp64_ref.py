"""FP64 reference forward of GLM-5.3 Flash over the dequantized GGUF weights.

Every weight is dequantized exactly (llama.cpp's gguf-py) and every
operation runs in float64, so the only error left is the weights' own
quantization: this is the quantized model's true output, against which both
llama.cpp and the extension's decoder can be measured. Attention covers the cells
selected by the k-pool indexer as in transformers' Glm5NextTextIndexer
(the incomplete tail pool always attended, per the reference config).

    LLAMA_GGUF_PY=.../llama.cpp/gguf-py uv run -q --no-project \\
      --with numpy --with pyyaml python -I tools/oracle/fp64_ref.py \\
      GGUF_DIR TOKENS.txt OUT_DIR [--tokens N] [--workers W] [--rows POS:FILE]

Writes OUT_DIR/logits.bin [N][n_vocab], OUT_DIR/l_out-<il>.bin
[N][4][4096] (F32) and OUT_DIR/tokens.txt, in llama_dump.cpp's form.
--rows replaces the input embeddings from position POS with FILE's F32 rows
(an image's, e.g. vision_ref.py's after_ffn_proj.bin); a -1 in TOKENS.txt
marks such a position.
"""

import argparse
import glob
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np

sys.path.insert(0, os.environ["LLAMA_GGUF_PY"])
from gguf import GGUFReader  # noqa: E402
from gguf.quants import dequantize  # noqa: E402

ARCH = "glm5-next"
TENSORS = {}
META = {}


def open_model(gguf_dir):
    for path in sorted(glob.glob(os.path.join(gguf_dir, "*.gguf"))):
        if "mmproj" in os.path.basename(path):
            continue
        r = GGUFReader(path)
        for t in r.tensors:
            TENSORS[t.name] = t
        for f in r.fields.values():
            META.setdefault(f.name, f)


def meta(key, default=None):
    f = META.get(key)
    if f is None:
        return default
    vals = [f.parts[i] for i in f.data]
    vals = [v.tolist()[0] if hasattr(v, "tolist") and len(v) == 1 else v.tolist()
            for v in vals]
    return vals if len(vals) > 1 else vals[0]


def weight(name, index=None):
    """Dequantized tensor as float64, shaped like gguf-py's data (outer
    dims first, so a matrix is [M][K]). `index` selects an expert."""
    t = TENSORS[name]
    data = t.data if index is None else t.data[index]
    return np.asarray(dequantize(data, t.tensor_type), dtype=np.float64)


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def silu(x):
    return x * sigmoid(x)


def rmsnorm(x, w, eps):
    y = x / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return y * w if w is not None else y


def swiglu(g, u, limit):
    if limit > 1e-6:
        g = np.minimum(g, limit)
        u = np.clip(u, -limit, limit)
    return silu(g) * u


def hc_coeffs(mixes, scale, base, hc_eps, iters):
    pre = sigmoid(mixes[:, 0:4] * scale[0] + base[0:4]) + hc_eps
    post = 2.0 * sigmoid(mixes[:, 4:8] * scale[1] + base[4:8])
    T = mixes.shape[0]
    # comb[t, src, dst] (ggml index dst + 4 * src)
    v = (mixes[:, 8:24] * scale[2] + base[8:24]).reshape(T, 4, 4)
    v = np.exp(v - v.max(axis=2, keepdims=True))
    comb = v / v.sum(axis=2, keepdims=True) + hc_eps

    def norm_cols(c):  # over src for each dst
        return c / (hc_eps + c.sum(axis=1, keepdims=True))

    def norm_rows(c):  # over dst for each src
        return c / (hc_eps + c.sum(axis=2, keepdims=True))

    comb = norm_cols(comb)
    for _ in range(1, iters):
        comb = norm_cols(norm_rows(comb))
    return pre, post, comb


def conv_silu(x, w):
    """Causal depthwise conv, kernel 4, zero initial state. x [T][C],
    w [C][4]."""
    T = x.shape[0]
    xp = np.concatenate([np.zeros((3, x.shape[1])), x], axis=0)
    y = sum(w[:, k] * xp[k:k + T] for k in range(4))
    return silu(y)


def l2norm(x, eps=1e-6):
    return x / np.sqrt(np.sum(x * x, axis=-1, keepdims=True) + eps)


def kda(xn, p, cfg):
    T = xn.shape[0]
    H, D = cfg["heads"], 128
    q = conv_silu(xn @ weight(p + "attn_q.weight").T,
                  weight(p + "ssm_conv1d_q.weight").reshape(-1, 4))
    k = conv_silu(xn @ weight(p + "attn_k.weight").T,
                  weight(p + "ssm_conv1d_k.weight").reshape(-1, 4))
    v = conv_silu(xn @ weight(p + "attn_v.weight").T,
                  weight(p + "ssm_conv1d_v.weight").reshape(-1, 4))
    f = (xn @ weight(p + "ssm_f_a.weight").T) @ weight(p + "ssm_f_b.weight").T
    f = (f + weight(p + "ssm_dt.bias")).reshape(T, H, D)
    a = weight(p + "ssm_a").reshape(H, 1)
    g = cfg["lower_bound"] * sigmoid(-(f * a))
    beta = sigmoid(xn @ weight(p + "ssm_beta.weight").T)  # [T][H]
    q = l2norm(q.reshape(T, H, D))
    k = l2norm(k.reshape(T, H, D))
    v = v.reshape(T, H, D)
    S = np.zeros((H, D, D))  # S[h, i (key), j (value)]
    o = np.empty((T, H, D))
    for t in range(T):
        S *= np.exp(g[t])[:, :, None]
        delta = (v[t] - np.einsum("hij,hi->hj", S, k[t])) * beta[t][:, None]
        S += k[t][:, :, None] * delta[:, None, :]
        o[t] = np.einsum("hij,hi->hj", S, q[t]) / np.sqrt(D)
    g2 = (xn @ weight(p + "ssm_g_a.weight").T) @ weight(p + "ssm_g_b.weight").T
    o = rmsnorm(o, weight(p + "ssm_norm.weight"), cfg["eps"])
    o = o * sigmoid(g2.reshape(T, H, D))
    return o.reshape(T, -1) @ weight(p + "attn_output.weight").T


def indexer_mask(xn, qr, p, cfg):
    """Additive [T][T] mask from the k-pool indexer, after transformers'
    Glm5NextTextIndexer: complete pools of `kpool` tokens are selectable once
    their last token is visible, the top index_topk / kpool by score are
    kept, and the incomplete tail pool is always attended."""
    T = xn.shape[0]
    kp, top, nh, hd = cfg["kpool"], cfg["top_k"] // cfg["kpool"], 32, 128
    allowed = np.zeros((T, T), dtype=bool)
    n_pool = T // kp
    if n_pool > top:
        k = xn @ weight(p + "indexer.attn_k.weight").T
        mu = k.mean(axis=1, keepdims=True)
        var = ((k - mu) ** 2).mean(axis=1, keepdims=True)
        k = (k - mu) / np.sqrt(var + cfg["norm_eps"])
        k = k * weight(p + "indexer.k_norm.weight") + weight(p + "indexer.k_norm.bias")
        gate = xn @ weight(p + "indexer_compressor_gate.weight").T
        ape = weight(p + "indexer_compressor_ape.weight").reshape(kp, hd)
        logits = gate[:n_pool * kp].reshape(n_pool, kp, hd) + ape[None]
        prob = np.exp(logits - logits.max(axis=1, keepdims=True))
        prob /= prob.sum(axis=1, keepdims=True)
        pooled = (prob * k[:n_pool * kp].reshape(n_pool, kp, hd)).sum(axis=1)
        q = (qr @ weight(p + "indexer.attn_q_b.weight").T).reshape(T, nh, hd)
        w = (xn @ weight(p + "indexer.proj.weight").T) / np.sqrt(nh)
        sc = np.maximum(np.einsum("thd,pd->thp", q, pooled) / np.sqrt(hd), 0)
        score = np.einsum("th,thp->tp", w, sc)
    for t in range(T):
        visible = (t + 1) // kp  # complete pools ending at or before t
        if visible > top:
            pools = np.argsort(-score[t, :visible], kind="stable")[:top]
            cells = (pools[:, None] * kp + np.arange(kp)).ravel()
            allowed[t, cells] = True
        else:
            allowed[t, :visible * kp] = True
        allowed[t, visible * kp:t + 1] = True  # the incomplete tail
    return np.where(allowed, 0.0, -np.inf)


def mla(xn, p, cfg):
    T = xn.shape[0]
    H = cfg["heads"]
    qr = rmsnorm(xn @ weight(p + "attn_q_a.weight").T,
                 weight(p + "attn_q_a_norm.weight"), cfg["eps"])
    q = (qr @ weight(p + "attn_q_b.weight").T).reshape(T, H, 256)
    c = rmsnorm(xn @ weight(p + "attn_kv_a_mqa.weight").T,
                weight(p + "attn_kv_a_norm.weight"), cfg["eps"])  # [T][512]
    kb = weight(p + "attn_k_b.weight").reshape(H, 512, 256)
    vb = weight(p + "attn_v_b.weight").reshape(H, 256, 512)
    qa = np.einsum("thd,hld->thl", q, kb)
    s = np.einsum("thl,sl->hts", qa, c) / 16.0
    s = s + indexer_mask(xn, qr, p, cfg)[None]
    s = np.exp(s - s.max(axis=2, keepdims=True))
    s /= s.sum(axis=2, keepdims=True)
    lat = np.einsum("hts,sl->thl", s, c)
    out = np.einsum("thl,hvl->thv", lat, vb).reshape(T, -1)
    return out @ weight(p + "attn_output.weight").T


def expert_job(args):
    p, e, x, limit = args
    g = x @ weight(p + "ffn_gate_exps.weight", e).T
    u = x @ weight(p + "ffn_up_exps.weight", e).T
    return e, swiglu(g, u, limit) @ weight(p + "ffn_down_exps.weight", e).T


def init_worker(gguf_dir):
    open_model(gguf_dir)


def moe(xn, p, il, cfg, pool):
    T = xn.shape[0]
    probs = sigmoid(xn @ weight(p + "ffn_gate_inp.weight").T)
    sel = probs + weight(p + "exp_probs_b.bias")
    top = np.argsort(-sel, axis=1, kind="stable")[:, :cfg["k"]]
    w = np.take_along_axis(probs, top, axis=1)
    w = w / np.maximum(w.sum(axis=1, keepdims=True), 6.103515625e-5)
    w *= cfg["scale"]
    out = np.zeros_like(xn)
    jobs = []
    for e in np.unique(top):
        rows = np.nonzero((top == e).any(axis=1))[0]
        jobs.append((p, int(e), xn[rows], cfg["clamp_exp"][il]))
    for e, y in pool.map(expert_job, jobs):
        rows = np.nonzero((top == e).any(axis=1))[0]
        we = (w * (top == e))[rows].sum(axis=1, keepdims=True)
        out[rows] += we * y
    shexp = swiglu(xn @ weight(p + "ffn_gate_shexp.weight").T,
                   xn @ weight(p + "ffn_up_shexp.weight").T,
                   cfg["clamp_shexp"][il])
    return out + shexp @ weight(p + "ffn_down_shexp.weight").T


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("gguf_dir")
    ap.add_argument("tokens")
    ap.add_argument("out")
    ap.add_argument("--tokens", dest="n", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--rows", action="append", default=[])
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    open_model(args.gguf_dir)
    tokens = [int(x) for x in open(args.tokens).read().split()]
    if args.n:
        tokens = tokens[:args.n]
    T = len(tokens)
    with open(os.path.join(args.out, "tokens.txt"), "w") as f:
        f.write("".join(f"{t}\n" for t in tokens))

    n_layer = meta(f"{ARCH}.block_count") - meta(f"{ARCH}.nextn_predict_layers", 1)
    kv = meta(f"{ARCH}.attention.head_count_kv")
    clamp_exp = meta(f"{ARCH}.swiglu_clamp_exp")
    cfg = {
        "eps": meta(f"{ARCH}.attention.layer_norm_rms_epsilon"),
        "hc_eps": meta(f"{ARCH}.hyper_connection.epsilon"),
        "iters": meta(f"{ARCH}.hyper_connection.sinkhorn_iterations"),
        "heads": meta(f"{ARCH}.attention.head_count"),
        "lower_bound": meta(f"{ARCH}.kda.gate_lower_bound", -5.0),
        "dense": meta(f"{ARCH}.leading_dense_block_count"),
        "norm_eps": meta(f"{ARCH}.attention.layer_norm_epsilon", 1e-6),
        "kpool": meta(f"{ARCH}.attention.indexer.kpool", 4),
        "top_k": meta(f"{ARCH}.attention.indexer.top_k", 2048),
        "k": meta(f"{ARCH}.expert_used_count"),
        "scale": meta(f"{ARCH}.expert_weights_scale"),
        "clamp_exp": clamp_exp,
        "clamp_shexp": meta(f"{ARCH}.swiglu_clamp_shexp", clamp_exp),
    }
    print(f"{T} tokens, {n_layer} layers, eps {cfg['eps']}", flush=True)

    emb = TENSORS["token_embd.weight"]
    x = np.stack([np.asarray(dequantize(emb.data[max(t, 0)], emb.tensor_type),
                             dtype=np.float64) for t in tokens])
    for spec in args.rows:
        pos, path = spec.split(":", 1)
        rows = np.fromfile(path, dtype=np.float32).reshape(-1, x.shape[1])
        pos = int(pos)
        n = min(len(rows), T - pos)
        x[pos:pos + n] = rows[:n]
    X = np.repeat(x[:, None, :], 4, axis=1)  # [T][4][4096]

    # Children import numpy single-threaded; the parent keeps its BLAS threads.
    for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[var] = "1"
    import multiprocessing as mp
    pool = ProcessPoolExecutor(args.workers, mp.get_context("spawn"),
                               initializer=init_worker,
                               initargs=(args.gguf_dir,))

    def block(X, p, kind):
        mixes = rmsnorm(X.reshape(T, -1), None, cfg["eps"]) @ \
            weight(p + f"hc_{kind}_fn.weight").T
        pre, post, comb = hc_coeffs(mixes, weight(p + f"hc_{kind}_scale.weight"),
                                    weight(p + f"hc_{kind}_base.weight"),
                                    cfg["hc_eps"], cfg["iters"])
        cur = np.einsum("ts,tsd->td", pre, X)
        return cur, post, comb

    def post_mix(y, X, post, comb):
        return post[:, :, None] * y[:, None, :] + np.einsum("tsd,tsx->tdx", comb, X)

    for il in range(n_layer):
        t0 = time.time()
        p = f"blk.{il}."
        cur, post, comb = block(X, p, "attn")
        xn = rmsnorm(cur, weight(p + "attn_norm.weight"), cfg["eps"])
        y = mla(xn, p, cfg) if kv[il] else kda(xn, p, cfg)
        X = post_mix(y, X, post, comb)
        cur, post, comb = block(X, p, "ffn")
        xn = rmsnorm(cur, weight(p + "ffn_norm.weight"), cfg["eps"])
        if il < cfg["dense"]:
            y = swiglu(xn @ weight(p + "ffn_gate.weight").T,
                       xn @ weight(p + "ffn_up.weight").T,
                       cfg["clamp_shexp"][il]) @ weight(p + "ffn_down.weight").T
        else:
            y = moe(xn, p, il, cfg, pool)
        X = post_mix(y, X, post, comb)
        X.astype(np.float32).tofile(os.path.join(args.out, f"l_out-{il}.bin"))
        print(f"layer {il} {'MLA' if kv[il] else 'KDA'} {time.time() - t0:.1f} s",
              flush=True)
    pool.shutdown()

    h = rmsnorm(X.mean(axis=1), weight("output_norm.weight"), cfg["eps"])
    out = TENSORS["output.weight"]
    logits = np.empty((T, out.data.shape[0]))
    step = 8192
    for r0 in range(0, out.data.shape[0], step):
        W = np.asarray(dequantize(out.data[r0:r0 + step], out.tensor_type),
                       dtype=np.float64)
        logits[:, r0:r0 + W.shape[0]] = h @ W.T
    logits.astype(np.float32).tofile(os.path.join(args.out, "logits.bin"))
    print("done", flush=True)


if __name__ == "__main__":
    main()
