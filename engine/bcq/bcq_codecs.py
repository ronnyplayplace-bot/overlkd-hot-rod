"""BCQ codecs, rotation, scale groups and GPTQ (torch; runs on the pc).

Codecs (bits per weight incl. f16 scales):
  q8r   8.125  int8 symmetric, g128 RTN (router, head, HC, attn, shared_expert, small/sensitive tensors)
  q6r   6.125  int6 symmetric (-31..31), g128 GPTQ (sensitive trunk: GDN)
  nf4b  4.125  NF4 levels x group scale (hot experts, fallback trunk)
  pv25  2.625  2D pair-VQ, 32 entries (warm experts)
  pv2   2.125  2D pair-VQ, 16 entries (cold experts)
Pairs are adjacent k (2i, 2i+1), as the GEMV shader reads them (f16vec2 of x).
Scale groups follow the XCOAL load order of tests/bcq_bench/bcq_gemv.comp: load li = t*LPR + j covers
x groups (t*XPL+e)*LPR + j (8 k each), and scale group = li*WPL/128. GPTQ uses static groups, so a
group's k set may be strided.
"""
import math
import torch

BITS = {'q8r': 8.125, 'q6r': 6.125, 'nf4b': 4.125, 'pv25': 2.625, 'pv2': 2.125}
NF4 = torch.tensor([-1.0, -0.6962, -0.5251, -0.3949, -0.2844, -0.1848, -0.0911, 0.0,
                    0.0796, 0.1609, 0.2461, 0.3379, 0.4407, 0.5626, 0.7230, 1.0]).half().float()
G = 128


def wpl(codec):
    return 32 if codec in ('nf4b', 'q6r', 'q8r') else 64


def xcoal_groups(K, codec):
    """group id (0..K/128-1) for every k under the XCOAL layout (LPR = min(32, K/WPL))."""
    W = wpl(codec)
    if codec == 'q8r' or K % W:
        return torch.arange(K) // G
    LPR = min(32, K // W)
    if K % (LPR * W):
        return torch.arange(K) // G
    T = K // (LPR * W)
    XPL = W // 8
    g = torch.empty(K, dtype=torch.long)
    for t in range(T):
        for j in range(LPR):
            li = t * LPR + j
            for e in range(XPL):
                xg = (t * XPL + e) * LPR + j
                g[xg * 8:(xg + 1) * 8] = li * W // G
    return g


# ---------------- rotation: random-sign Walsh-Hadamard, block 32 along K ----------------

def _h32(dev):
    H = torch.ones(1, 1)
    while H.shape[0] < 32:
        H = torch.cat([torch.cat([H, H], 1), torch.cat([H, -H], 1)], 0)
    return (H / math.sqrt(32)).to(dev)


def signs(K, seed, dev):
    g = torch.Generator().manual_seed(seed)
    return (torch.randint(0, 2, (K,), generator=g) * 2 - 1).float().to(dev)


def rot(W, s):
    """W' = (W * s) @ blockdiag(H32): rotate the input (last) dim. W [..., K] float."""
    K = W.shape[-1]
    H = _h32(W.device)
    return ((W * s).reshape(*W.shape[:-1], K // 32, 32) @ H).reshape(W.shape)


def unrot(Wr, s):
    K = Wr.shape[-1]
    H = _h32(Wr.device)
    return (Wr.reshape(*Wr.shape[:-1], K // 32, 32) @ H).reshape(Wr.shape) * s


def rot_hessian(H, s):
    """H' = R^T H R for x' = x R, R = diag(s) blockdiag(H32). H [..., K, K]."""
    return rot(rot(H, s).transpose(-1, -2), s).transpose(-1, -2)


# ---------------- codebooks ----------------

def kmeans2d(p, k, iters=30, seed=0, w=None):
    g = torch.Generator(device='cpu').manual_seed(seed)
    c = p[torch.randperm(len(p), generator=g)[:k].to(p.device)].clone()
    w = torch.ones(len(p), device=p.device) if w is None else w
    for _ in range(iters):
        idx = torch.cdist(p, c).argmin(1)
        num = torch.zeros_like(c).index_add_(0, idx, p * w[:, None])
        den = torch.zeros(k, device=p.device).index_add_(0, idx, w)
        c = torch.where(den[:, None] > 0, num / den.clamp_min(1e-30)[:, None], c)
    return c


_GAUSS = {}


def gauss_codebook(k, dev):
    """Fixed codebook for rotated weights: k-means on N(0,1) pairs (rotated weights are Gaussian, P0.3)."""
    if k not in _GAUSS:
        g = torch.Generator().manual_seed(1234)
        _GAUSS[k] = kmeans2d(torch.randn(400_000, 2, generator=g), k, iters=60)
    return _GAUSS[k].half().float().to(dev)


def fit_codebook(W, k, dev, grp=None):
    """Per-tensor codebook (unrotated down): k-means on rms-normalized pairs of W [..., K]."""
    if grp is not None:
        order = torch.argsort(grp.to(W.device), stable=True)
        W = W[..., order]
    v = W.reshape(-1, G)
    if len(v) > 8192:   # 8192 groups = 524K pairs
        v = v[torch.randperm(len(v), device=v.device)[:8192]]
    v = v.float()
    v = v / v.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
    return kmeans2d(v.reshape(-1, 2).to(dev), k).half().float()


# ---------------- static group scales ----------------

def group_scales(W, codec, grp, d, cb=None):
    """W [E, R, K] (rotated basis), grp [K] group ids, d [E, K] Hessian diagonal.
    Returns scales [E, R, ngroups] (f16-rounded)."""
    E, R, K = W.shape
    ng = int(grp.max()) + 1
    order = torch.argsort(grp, stable=True)
    v = W[:, :, order].reshape(E, R, ng, -1)                 # [E,R,ng,gs]
    a = d[:, order].reshape(E, 1, ng, -1)
    if codec == 'q8r':
        s = v.abs().amax(-1) / 127
    elif codec == 'q6r':
        amax = v.abs().amax(-1).clamp_min(1e-12) / 31.0
        best = torch.full_like(amax, float('inf'))
        s = amax.clone()
        for f in torch.linspace(0.75, 1.05, 13).tolist():
            sc = amax * f
            q = torch.clamp(torch.round(v / sc[..., None]), -31, 31) * sc[..., None]
            e = (a * (v - q) ** 2).sum(-1)
            m = e < best
            best = torch.where(m, e, best)
            s = torch.where(m, sc, s)
    elif codec == 'nf4b':
        lv = NF4.to(W.device)
        amax = v.abs().amax(-1).clamp_min(1e-12)
        best = torch.full_like(amax, float('inf'))
        s = amax.clone()
        for f in torch.linspace(0.55, 1.1, 23).tolist():
            sc = amax * f
            q = nearest_levels(v / sc[..., None], lv) * sc[..., None]
            e = (a * (v - q) ** 2).sum(-1)
            m = e < best
            best = torch.where(m, e, best)
            s = torch.where(m, sc, s)
    else:  # pv: weighted rms init + 3-iter weighted LS scale refine (matches P0.3 q_pv)
        s = ((a * v * v).sum(-1) / a.sum(-1).clamp_min(1e-30)).sqrt().clamp_min(1e-10)
        if cb is not None:
            gs = v.shape[-1]
            s_out = torch.empty_like(s)
            for e in range(E):
                pe = v[e].reshape(R, ng, gs // 2, 2)
                ae = a[e, 0].reshape(1, ng, gs // 2, 2)
                se = s[e]
                for _ in range(3):
                    te = (pe / se[..., None, None]).reshape(-1, 2)
                    idx = torch.cdist(te, cb).argmin(-1).reshape(R, ng, gs // 2)
                    qe = cb[idx]
                    se = (ae * pe * qe).sum((-2, -1)) / (ae * qe * qe).sum((-2, -1)).clamp_min(1e-20)
                    se = se.clamp_min(1e-10)
                s_out[e] = se
            s = s_out
    return s.clamp_min(1e-10).half().float()


def nearest_levels(t, lv):
    mid = (lv[1:] + lv[:-1]) / 2
    return lv[torch.bucketize(t.contiguous(), mid)]


# ---------------- quantizers for one column / one pair ----------------

def q_col(w, s, codec):
    """w [E,R], s [E,R] -> dequantized column."""
    if codec == 'q8r':
        return torch.clamp(torch.round(w / s), -127, 127) * s
    if codec == 'q6r':
        return torch.clamp(torch.round(w / s), -31, 31) * s
    return nearest_levels(w / s, NF4.to(w.device)) * s


def q_pair(w2, s, cb):
    """w2 [E,R,2], s [E,R], cb [k,2] -> (dequantized [E,R,2], idx [E,R])."""
    t = w2 / s[..., None]
    d = (t[..., None, :] - cb).pow(2).sum(-1)               # [E,R,k]
    idx = d.argmin(-1)
    return cb[idx] * s[..., None], idx


# ---------------- GPTQ ----------------

def gptq(W, H, codec, grp, cb=None, damp=0.08, block=128):
    """Batched GPTQ. W [E,R,K] float32 (basis already rotated), H [E,K,K] float32.
    damp: float or [E] tensor of per-expert damping fractions.
    Returns (What [E,R,K], codes [E,R,K or K/2] uint8, scales [E,R,ng] f16)."""
    E, R, K = W.shape
    W = W.clone()
    H = H.clone()
    diag = torch.diagonal(H, dim1=-2, dim2=-1)
    dead = diag <= 0
    diag[dead] = 1.0
    W[dead[:, None, :].expand_as(W)] = 0
    s = group_scales(W, codec, grp.to(W.device), diag.clone(), cb=cb)
    d_t = torch.as_tensor(damp, device=W.device, dtype=W.dtype)
    lam = d_t * diag.mean(-1)
    H += torch.diag_embed(lam[:, None].expand(E, K))
    L = torch.linalg.cholesky(H)
    Hinv = torch.cholesky_inverse(L)
    U = torch.linalg.cholesky(Hinv, upper=True)
    del H, L, Hinv
    gk = grp.to(W.device)
    pair = codec in ('pv2', 'pv25')
    Q = torch.zeros_like(W)
    codes = torch.zeros(E, R, K // 2 if pair else K, dtype=torch.uint8, device=W.device)
    nf4_mid = (NF4.to(W.device)[1:] + NF4.to(W.device)[:-1]) / 2 if codec == 'nf4b' else None
    for i1 in range(0, K, block):
        i2 = min(i1 + block, K)
        W1 = W[:, :, i1:i2].clone()
        U1 = U[:, i1:i2, i1:i2]
        Err = torch.zeros_like(W1)
        j = 0
        while j < i2 - i1:
            k = i1 + j
            sc = s[:, :, gk[k]]
            if pair:
                q2, idx = q_pair(W1[:, :, j:j + 2], sc, cb)
                codes[:, :, k // 2] = idx.to(torch.uint8)
                for c in range(2):
                    jj = j + c
                    e = (W1[:, :, jj] - q2[:, :, c]) / U1[:, jj, jj][:, None]
                    W1[:, :, jj:] -= e[:, :, None] * U1[:, jj, jj:][:, None, :]
                    Q[:, :, i1 + jj] = q2[:, :, c]
                    Err[:, :, jj] = e
                j += 2
            else:
                q = q_col(W1[:, :, j], sc, codec)
                if codec == 'q8r':
                    codes[:, :, k] = (torch.round(q / sc) + 128).clamp(0, 255).to(torch.uint8)
                elif codec == 'q6r':
                    codes[:, :, k] = (torch.round(q / sc) + 32).clamp(1, 63).to(torch.uint8)
                else:
                    codes[:, :, k] = torch.bucketize((q / sc).contiguous(), nf4_mid).to(torch.uint8)
                e = (W1[:, :, j] - q) / U1[:, j, j][:, None]
                W1[:, :, j:] -= e[:, :, None] * U1[:, j, j:][:, None, :]
                Q[:, :, k] = q
                Err[:, :, j] = e
                j += 1
        W[:, :, i2:] -= Err @ U[:, i1:i2, i2:]
    return Q, codes, s.half()


def rtn(W, codec, grp, cb=None):
    """Round-to-nearest with the same static scales (no Hessian): for small tensors and P2 scans."""
    E, R, K = W.shape
    d = torch.ones(E, K, device=W.device)
    s = group_scales(W, codec, grp.to(W.device), d, cb=cb)
    sk = s[:, :, grp.to(W.device)]                          # [E,R,K]
    if codec in ('pv2', 'pv25'):
        t = (W / sk).reshape(E, R, K // 2, 2)
        idx = torch.stack([torch.cdist(t[e].reshape(-1, 2), cb).argmin(1) for e in range(E)]).reshape(E, R, K // 2)
        Q = cb[idx].reshape(E, R, K) * sk
        return Q, idx.to(torch.uint8), s.half()
    if codec == 'q8r':
        c = torch.clamp(torch.round(W / sk), -127, 127)
        return c * sk, (c + 128).to(torch.uint8), s.half()
    if codec == 'q6r':
        c = torch.clamp(torch.round(W / sk), -31, 31)
        return c * sk, (c + 32).to(torch.uint8), s.half()
    lv = NF4.to(W.device)
    c = torch.bucketize((W / sk).contiguous(), (lv[1:] + lv[:-1]) / 2)
    return lv[c] * sk, c.to(torch.uint8), s.half()


def _selftest():
    torch.manual_seed(0)
    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    E, R, K = 2, 64, 512
    W = torch.randn(E, R, K, device=dev)
    X = torch.randn(E, 4096, K, device=dev) * torch.linspace(0.2, 3, K, device=dev)
    H = X.transpose(1, 2) @ X
    s = signs(K, 7, dev)
    assert torch.allclose(unrot(rot(W, s), s), W, atol=1e-4)
    Hr = rot_hessian(H, s)
    Wr = rot(W, s)
    ref = lambda Wh: (((W - Wh) @ X.transpose(1, 2)) ** 2).mean() / ((W @ X.transpose(1, 2)) ** 2).mean()
    for codec in ('q6r', 'nf4b', 'pv25', 'pv2'):
        grp = xcoal_groups(K, codec)
        # verify stable argsort keeps (2i, 2i+1) adjacent
        order = torch.argsort(grp, stable=True)
        assert (order[1::2] - order[0::2] == 1).all(), f'pair broken for {codec}'
        cb = gauss_codebook(32 if codec == 'pv25' else 16, dev) if codec.startswith('pv') else None
        Qg, codes, sc = gptq(Wr, Hr, codec, grp, cb)
        Qr, _, _ = rtn(Wr, codec, grp, cb)
        eg, er = ref(unrot(Qg, s)).item(), ref(unrot(Qr, s)).item()
        print(f'{codec}: rtn {er:.5f} gptq {eg:.5f}')
        assert eg < er, codec
    for Ktest in (512, 2048, 4096, 1536):
        for codec in ('q6r', 'nf4b', 'pv2', 'pv25'):
            g = xcoal_groups(Ktest, codec)
            assert torch.bincount(g).eq(128).all(), (Ktest, codec)
    print('selftest ok')


if __name__ == '__main__':
    _selftest()
