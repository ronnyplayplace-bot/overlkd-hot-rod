#!/usr/bin/env python3
"""BCQ P0.3: quantization error of the candidate codecs on real Qwen4-35B-A3B BF16 weights.

Error metric: imatrix-weighted relative MSE in the UNROTATED basis,
  err = sum_k a_k * sum_r (W - What)^2  /  sum_k a_k * sum_r W^2,
with What = (Q(W') @ H) * s, W' = (W * s) @ H (H orthonormal Walsh-Hadamard per block, s random
signs on the input channels). Scale groups are 128 contiguous weights of a row in the rotated
basis (XCOAL strides them at pack time; after rotation that should not matter, re-check in P3).
Scale/assignment searches use the rotated-basis diagonal of the imatrix (block mean of a).
RTN-level only (no GPTQ): ranks codecs and rotations, not final quality.

usage: rotation_test.py [n_hot n_cold]   (reads /mnt/external/bcq/src, ~/q36-runs/pq-p0)
"""
import json, struct, sys, time
import numpy as np

SRC = '/mnt/external/bcq/src/'
IMAT = '/home/server/q36-runs/pq-p0/routing-imatrix.gguf'
sys.path.insert(0, '/home/server/llama-inkling2/gguf-py')
import gguf

rng = np.random.default_rng(1234)
G = 128


def st_tensor(shard, name):
    """BF16 safetensors tensor as float32 memmap-backed array."""
    fn = SRC + shard
    with open(fn, 'rb') as f:
        n = struct.unpack('<Q', f.read(8))[0]
        h = json.loads(f.read(n))
    v = h[name]
    assert v['dtype'] == 'BF16', v['dtype']
    a, b = v['data_offsets']
    raw = np.memmap(fn, np.uint16, 'r', 8 + n + a, ((b - a) // 2,))
    return raw, v['shape']


def bf16(raw, lo=None, hi=None):
    r = np.asarray(raw[lo:hi]).astype(np.uint32) << 16
    return r.view(np.float32)


def hadamard(n):
    H = np.array([[1.0]], np.float32)
    while H.shape[0] < n:
        H = np.block([[H, H], [H, -H]])
    return H / np.sqrt(n)


def rotate(W, blk, s, inv=False):
    if blk == 0:
        return W
    R, K = W.shape
    H = hadamard(blk)
    if not inv:
        return ((W * s).reshape(R, K // blk, blk) @ H).reshape(R, K)
    return ((W.reshape(R, K // blk, blk) @ H).reshape(R, K)) * s


def f16(x):
    return x.astype(np.float16).astype(np.float32)


# ---------------- codecs: each returns the dequantized matrix in the rotated basis ----------------
# v: (ngroups, 128) values, a: (ngroups, 128) weights.

def best_scale(v, a, levels_fn, base, grid):
    """Pick per-group scale = base * f over grid minimizing weighted err; levels_fn(v/s) -> q."""
    best = np.full(v.shape[0], np.inf, np.float32)
    bs = np.zeros(v.shape[0], np.float32)
    for f in grid:
        s = np.maximum(base * f, 1e-12)[:, None]
        e = (a * (v - levels_fn(v / s) * s) ** 2).sum(1)
        m = e < best
        best[m] = e[m]
        bs[m] = s[m, 0]
    return bs


def q_uniform(v, a, lo, hi, offset):
    """Uniform grid levels (q + offset), q in [lo, hi]; e.g. q4s: offset 0, -8..7; u2: offset .5, -2..1."""
    fn = lambda t: np.clip(np.round(t - offset), lo, hi) + offset
    amax = np.abs(v).max(1)
    s = best_scale(v, a, fn, amax / max(abs(lo + offset), abs(hi + offset)), np.linspace(0.5, 1.15, 27))
    q = fn(v / s[:, None])
    s = f16((a * v * q).sum(1) / np.maximum((a * q * q).sum(1), 1e-20))   # LS refine
    return fn(v / np.maximum(s, 1e-12)[:, None]) * s[:, None]


def nearest1d(t, lv):
    lv = np.sort(lv)
    mid = (lv[1:] + lv[:-1]) / 2
    return lv[np.searchsorted(mid, t)]


def q_levels(v, a, lv):
    """Scalar codebook lv (normalized to max |lv| = 1) with per-group scale search."""
    lv = np.asarray(lv, np.float32) / np.abs(lv).max()
    fn = lambda t: nearest1d(t, lv)
    s = best_scale(v, a, fn, np.abs(v).max(1), np.linspace(0.5, 1.15, 27))
    q = fn(v / s[:, None])
    s = f16((a * v * q).sum(1) / np.maximum((a * q * q).sum(1), 1e-20))
    return fn(v / np.maximum(s, 1e-12)[:, None]) * s[:, None]


NF4 = [-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
       0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]


def lloyd1d(t, w, k, it=30):
    lv = np.quantile(t, (np.arange(k) + 0.5) / k)
    for _ in range(it):
        idx = np.searchsorted((lv[1:] + lv[:-1]) / 2, t)
        num = np.bincount(idx, w * t, k)
        den = np.bincount(idx, w, k)
        lv = np.where(den > 0, num / np.maximum(den, 1e-30), lv)
    return np.sort(lv)


def train_n2(vs, as_):
    """4 Lloyd levels on rms-normalized values, shared by all given matrices."""
    t = np.concatenate([(v / np.sqrt((v * v).mean(1, keepdims=True) + 1e-30)).ravel() for v in vs])
    w = np.concatenate([a.ravel() for a in as_])
    sub = rng.choice(t.size, min(t.size, 4_000_000), replace=False)
    lv = lloyd1d(t[sub], w[sub], 4)
    return (lv - lv[::-1]) / 2   # symmetrize


def kmeans2d(p, w, k, it=25):
    c = p[rng.choice(len(p), k, replace=False)].copy()
    for _ in range(it):
        d = ((p[:, None, :] - c[None]) ** 2).sum(2)
        idx = d.argmin(1)
        for j in range(k):
            m = idx == j
            if m.any():
                c[j] = (p[m] * w[m, None]).sum(0) / w[m].sum()
            else:
                c[j] = p[rng.integers(len(p))]
    return c


def pair_norm(v):
    return v / np.sqrt((v * v).mean(1, keepdims=True) + 1e-30)


def train_pv(vs, as_, k):
    p = np.concatenate([pair_norm(v).reshape(-1, 2) for v in vs])
    w = np.concatenate([(a.reshape(-1, 2).mean(1)) for a in as_])
    sub = rng.choice(len(p), min(len(p), 400_000), replace=False)
    return f16(kmeans2d(p[sub], w[sub], k))


def q_pv(v, a, cb):
    n = v.shape[0]
    s = np.sqrt((v * v).mean(1) + 1e-30)
    p = v.reshape(n, -1, 2)
    aw = a.reshape(n, -1, 2)
    for _ in range(3):   # assign <-> LS scale
        t = p / s[:, None, None]
        idx = ((t[:, :, None, :] - cb[None, None]) ** 2).sum(3).argmin(2)
        q = cb[idx]
        s = (aw * p * q).sum((1, 2)) / np.maximum((aw * q * q).sum((1, 2)), 1e-20)
        s = np.maximum(f16(s), 1e-12)
    return (q * s[:, None, None]).reshape(n, -1)


# ---------------- driver ----------------

def wmse(W, What, act):
    return float(((W - What) ** 2 * act).sum() / ((W * W) * act).sum())


def run_matrix(W, act, rots, codecs, shared=None):
    """W (R,K) float32, act (K,) imatrix weights. Returns {(rot, codec): err}."""
    R, K = W.shape
    out = {}
    for blk in rots:
        if blk > K:
            continue
        s = rng.choice([-1.0, 1.0], K).astype(np.float32)
        Wr = rotate(W, blk, s)
        ar = act if blk == 0 else np.repeat(act.reshape(-1, blk).mean(1), blk)
        v = Wr.reshape(-1, G)
        a = np.broadcast_to(ar.reshape(1, K // G, G), (R, K // G, G)).reshape(-1, G)
        for name, fn in codecs.items():
            q = fn(v, a, blk, shared).reshape(R, K)
            out[(blk, name)] = wmse(W, rotate(q, blk, s, inv=True), act[None, :])
    return out


def main():
    n_hot = int(sys.argv[1]) if len(sys.argv) > 1 else 3
    n_cold = int(sys.argv[2]) if len(sys.argv) > 2 else 3
    r = gguf.GGUFReader(IMAT)
    im = {t.name: np.asarray(t.data, np.float32) for t in r.tensors}

    # channel alignment check: post-attention hc_norm weight vs router input second moment
    raw, shp = st_tensor('model-00033-of-00033.safetensors', 'model.language_model.layers.3.mlp_hyper_connection.hc_norm.weight')
    nw = bf16(raw)
    m2 = im['blk.3.ffn_gate_inp.weight.in_sum2'].ravel() / im['blk.3.ffn_gate_inp.weight.counts'].ravel()[0]
    print(f'alignment: hc_norm shape {shp}, router in_sum2 {m2.shape}')
    if nw.size % m2.size == 0:
        nw2 = np.abs(nw.reshape(-1, m2.size)).mean(0)
        for lab, x in (('w', nw2), ('1+w', np.abs(1 + nw.reshape(-1, m2.size)).mean(0))):
            c = np.corrcoef(np.log(x ** 2 + 1e-12), np.log(m2 + 1e-12))[0, 1]
            sh = np.corrcoef(np.log(x ** 2 + 1e-12), np.log(np.roll(m2, 1) + 1e-12))[0, 1]
            print(f'  corr(log norm^2 [{lab}], log E[x^2]) = {c:+.3f}  (rolled by 1: {sh:+.3f})')

    c4 = {
        'q4s':  lambda v, a, b, sh: q_uniform(v, a, -8, 7, 0.0),
        'nf4b': lambda v, a, b, sh: q_levels(v, a, NF4),
    }
    c2 = {
        'u2':   lambda v, a, b, sh: q_uniform(v, a, -2, 1, 0.5),
        'n2':   lambda v, a, b, sh: q_levels(v, a, sh[b]['n2']),
        'pv2e': lambda v, a, b, sh: q_pv(v, a, train_pv([v], [a], 16)),
        'pv2g': lambda v, a, b, sh: q_pv(v, a, sh[b]['pv2']),
        'pv25e': lambda v, a, b, sh: q_pv(v, a, train_pv([v], [a], 32)),
    }

    results = []   # (layer, kind, class, expert, rot, codec, err)
    for L in (3, 4):
        cnt = im[f'blk.{L}.ffn_gate_exps.weight.counts'].ravel()
        order = np.argsort(-cnt)
        hot, cold = order[:n_hot], order[-(n_cold + 8):-8][:n_cold]   # skip the never-selected tail
        print(f'layer {L}: hot {list(hot)} (counts {cnt[hot].astype(int).tolist()}), '
              f'cold {list(cold)} (counts {cnt[cold].astype(int).tolist()})', flush=True)
        for kind, tname, iname, Kdim in (('gate_up', 'gate_up_proj', 'ffn_gate_exps', 2048),
                                         ('down', 'down_proj', 'ffn_down_exps', 512)):
            raw, shp = st_tensor('model-00013-of-00033.safetensors', f'model.language_model.layers.{L}.mlp.experts.{tname}')
            per = shp[1] * shp[2]
            mats = {}
            for cls, es in (('hot', hot), ('cold', cold)):
                for e in es:
                    W = bf16(raw, e * per, (e + 1) * per).reshape(shp[1], shp[2])
                    act = im[f'blk.{L}.{iname}.weight.in_sum2'][e] / max(cnt[e], 1)
                    mats[(cls, int(e))] = (W, act.astype(np.float32) + 1e-8)
            # shared (global over sampled experts of this tensor) codebooks per rotation
            shared = {}
            for blk in (0, 32, 256, Kdim):
                if blk > Kdim:
                    continue
                vs, as_ = [], []
                for (W, act) in mats.values():
                    s = rng.choice([-1.0, 1.0], Kdim).astype(np.float32)
                    Wr = rotate(W, blk, s)
                    ar = act if blk == 0 else np.repeat(act.reshape(-1, blk).mean(1), blk)
                    vs.append(Wr.reshape(-1, G))
                    as_.append(np.broadcast_to(ar.reshape(1, -1, G), (W.shape[0], Kdim // G, G)).reshape(-1, G))
                shared[blk] = {'n2': train_n2(vs, as_), 'pv2': train_pv(vs, as_, 16)}
            for (cls, e), (W, act) in mats.items():
                t0 = time.time()
                res = run_matrix(W, act, (0, 32, 256, Kdim), {**c4, **c2}, shared)
                for (blk, cn), err in res.items():
                    results.append((L, kind, cls, e, 'full' if blk == Kdim else blk, cn, err))
                print(f'  {kind} {cls} e{e}: {time.time() - t0:.0f}s', flush=True)

    # trunk (4-bit codecs only), 2048 sampled rows
    for shard, tname, iname in (('model-00032-of-00033.safetensors', 'layers.3.self_attn.q_proj.weight', 'blk.3.attn_q'),
                                ('model-00032-of-00033.safetensors', 'layers.4.linear_attn.in_proj_qkv.weight', 'blk.4.attn_qkv_gate'),
                                ('model-00033-of-00033.safetensors', 'layers.3.self_attn.o_proj.weight', 'blk.3.attn_output')):
        raw, shp = st_tensor(shard, 'model.language_model.' + tname)
        W = bf16(raw).reshape(shp)
        W = W[np.sort(rng.choice(shp[0], min(shp[0], 2048), replace=False))]
        act = im[iname + '.weight.in_sum2'].ravel() / im[iname + '.weight.counts'].ravel()[0] + 1e-8
        res = run_matrix(W, act.astype(np.float32), [0, 32, 256, shp[1]], c4)
        for (blk, cn), err in res.items():
            results.append(('T', 'trunk', tname.split('.', 2)[2].replace('.weight', ''), 0, 'full' if blk == shp[1] else blk, cn, err))
        print(f'  trunk {tname} done', flush=True)

    # ---- report: geometric mean of err per (kind, class, rot, codec) ----
    from collections import defaultdict
    agg = defaultdict(list)
    for L, kind, cls, e, blk, cn, err in results:
        agg[(kind, cls, blk, cn)].append(err)
    keys = sorted(set((k[0], k[1]) for k in agg))
    cods = ['q4s', 'nf4b', 'u2', 'n2', 'pv2e', 'pv2g', 'pv25e']
    print('\nweighted rel MSE x1e-3 (geomean over experts/layers), rows = rotation block')
    for kind, cls in keys:
        print(f'\n{kind} / {cls}')
        print('rot   ' + ''.join(f'{c:>9}' for c in cods))
        for blk in (0, 32, 256, 'full'):
            row = [agg.get((kind, cls, blk, c)) for c in cods]
            if not any(row):
                continue
            print(f'{str(blk):5} ' + ''.join(f'{np.exp(np.mean(np.log(x))) * 1e3:9.2f}' if x else f'{"-":>9}' for x in row))
    json.dump([list(map(lambda z: z if not isinstance(z, np.integer) else int(z), r)) for r in results],
              open('/home/server/q36-runs/pq-p0/p0.3-results.json', 'w'))


if __name__ == '__main__':
    main()
