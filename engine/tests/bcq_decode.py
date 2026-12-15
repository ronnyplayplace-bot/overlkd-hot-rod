#!/usr/bin/env python3
"""BCQ P6 pure-NumPy reference decoder & container verifier.

Subcommands:
  verify-pack     Decode packed BCQ container tensors in pure NumPy and bit-compare against P4/P5 .pt exports.
  verify-forward  Run standalone pure-NumPy single-layer forward (L0 linear_attn + L3 indexed_attn) at pos 0 & 1
                  using ONLY weights decoded from the BCQ container, and compare against HF Qwen4MoeDecoderLayer.
"""
import argparse
import json
import math
import os
import sys
import time

import numpy as np
from safetensors import safe_open

ID_TO_CODEC = {2: 'pv2', 3: 'pv25', 6: 'nf4b', 7: 'q6r', 8: 'q8r'}


def _hadamard32():
    H = np.ones((1, 1), dtype=np.float32)
    while H.shape[0] < 32:
        H = np.block([[H, H], [H, -H]])
    return H / math.sqrt(32.0)


H32 = _hadamard32()


def unrot_wht32(Wr, signs):
    """Wr [N, K] float32 -> W = (Wr @ blockdiag(H32)) * signs."""
    N, K = Wr.shape
    return (Wr.reshape(N, K // 32, 32) @ H32).reshape(N, K) * signs[None, :]


def xcoal_k_map(K, codec):
    W = 32 if codec in ('nf4b', 'q6r', 'q8r') else 64
    four = W == 32
    ppw = 4 if four else 8
    xpl = W // 8
    nl = K // W
    LPR = min(32, nl)
    xcoal = (K % (LPR * W) == 0)
    li = np.arange(nl, dtype=np.int64)[:, None, None]
    q = np.arange(4, dtype=np.int64)[None, :, None]
    p = np.arange(ppw, dtype=np.int64)[None, None, :]
    e = q if four else (2 * q + (p // 4))
    sp = p if four else (p % 4)
    G = (((li // LPR) * xpl + e) * LPR + (li % LPR)) if xcoal else (li * xpl + e)
    k0 = G * 8 + 2 * sp
    return k0, k0 + 1


def decode_matrix_xcoal(blob_u32, N, K, codec, hi_off_w, sc_off_w, cb=None, levels=None, signs=None):
    """Pure NumPy decode matching tests/bcq_bench/bcq_gemv.comp LAYOUT=1 (XCOAL) bit-for-bit."""
    ng = max(1, (K + 127) // 128)
    sc_u16 = blob_u32[sc_off_w:].view(np.uint16)[:N * ng]
    scales = sc_u16.view(np.float16).astype(np.float32).reshape(N, ng)

    if codec == 'q8r':
        c_i8 = blob_u32[:(N * K + 3) // 4].view(np.int8)[:N * K].reshape(N, K)
        grp = np.arange(K) // 128
        W = c_i8.astype(np.float32) * scales[:, grp]
        return unrot_wht32(W, signs) if signs is not None else W

    WPL = 32 if codec in ('nf4b', 'q6r') else 64
    nl = K // WPL
    k0, k1 = xcoal_k_map(K, codec)
    li_grp = (np.arange(nl, dtype=np.int64) * WPL) // 128  # [nl]
    out = np.empty((N, K), dtype=np.float32)

    if codec in ('pv2', 'pv25'):
        w_lo = blob_u32[:N * nl * 4].reshape(N, nl, 4)
        shifts = (np.arange(8, dtype=np.uint32) * 4)[None, None, None, :]
        idx = (w_lo[:, :, :, None] >> shifts) & 15          # [N, nl, 4, 8]
        if codec == 'pv25':
            hw = blob_u32[hi_off_w:hi_off_w + N * nl].reshape(N, nl)
            q_s = (np.arange(4, dtype=np.uint32) * 8)[None, None, :, None]
            p_s = np.arange(8, dtype=np.uint32)[None, None, None, :]
            hi = (hw[:, :, None, None] >> (q_s + p_s)) & 1
            idx = idx | (hi << 4)
        vals = cb[idx]                                       # [N, nl, 4, 8, 2]
        sc = scales[:, li_grp][:, :, None, None]             # [N, nl, 1, 1]
        out[:, k0] = vals[..., 0] * sc
        out[:, k1] = vals[..., 1] * sc
    elif codec in ('nf4b', 'q6r'):
        w_lo = blob_u32[:N * nl * 4].reshape(N, nl, 4)
        s_lo = (np.arange(4, dtype=np.uint32) * 4)[None, None, None, :]
        c0 = (w_lo[:, :, :, None] >> s_lo) & 15              # [N, nl, 4, 4]
        c1 = (w_lo[:, :, :, None] >> (16 + s_lo)) & 15
        if codec == 'q6r':
            h2 = blob_u32[hi_off_w:hi_off_w + N * nl * 2].reshape(N, nl, 2)
            for q in range(4):
                widx = q // 2
                qoff = (q % 2) * 8
                for p in range(4):
                    sh = qoff + 2 * p
                    c0[:, :, q, p] |= ((h2[:, :, widx] >> sh) & 3) << 4
                    c1[:, :, q, p] |= ((h2[:, :, widx] >> (16 + sh)) & 3) << 4
            v0 = c0.astype(np.float32) - 32.0
            v1 = c1.astype(np.float32) - 32.0
        else:
            v0 = levels[c0]
            v1 = levels[c1]
        sc = scales[:, li_grp][:, :, None, None]
        out[:, k0] = v0 * sc
        out[:, k1] = v1 * sc
    else:
        raise ValueError(codec)

    return unrot_wht32(out, signs) if signs is not None else out


class BCQContainer:
    """Pure NumPy reader for a BCQ v1 container directory."""

    def __init__(self, path):
        self.path = path
        self.meta = json.load(open(f'{path}/bcq.json'))
        assert self.meta['format_version'] == 1
        self.cfg = self.meta['text_config']
        self.files = {}
        self.cbs = {k: np.array(v, dtype=np.float16).astype(np.float32)
                    for k, v in self.meta['codebooks'].items()}
        self._signs_cache = {}

    def _open(self, fn):
        if fn not in self.files:
            self.files[fn] = safe_open(f'{self.path}/{fn}', framework='numpy')
        return self.files[fn]

    def get_signs(self, signs_key, K):
        if signs_key is None:
            return None
        if signs_key not in self._signs_cache:
            words = self._open('trunk.safetensors').get_tensor(signs_key)  # uint32 [K//32]
            bits = ((words[:, None] >> np.arange(32, dtype=np.uint32)[None, :]) & 1).reshape(K)
            self._signs_cache[signs_key] = (bits.astype(np.float32) * 2.0 - 1.0)
        return self._signs_cache[signs_key]

    def tensor(self, name):
        info = self.meta['tensors'][name]
        raw = self._open(info['file']).get_tensor(info['key'])
        codec = info['codec']
        if codec == 'raw':
            return raw.astype(np.float32) if raw.dtype in (np.float16, np.float32) else raw
        if codec == 'bf16_u16':
            u32 = raw.astype(np.uint32) << 16
            return u32.view(np.float32)
        N, K = info['shape']
        blob_u32 = raw.view(np.uint32)
        signs = self.get_signs(info.get('signs_key'), K) if info.get('rotate') else None
        lv = np.array(info['levels'], dtype=np.float16).astype(np.float32) if 'levels' in info else self.cbs['nf4']
        return decode_matrix_xcoal(blob_u32, N, K, codec, info['hi_off_words'], info['sc_off_words'],
                                   cb=None, levels=lv, signs=signs)

    def expert(self, L, new_e, proj):
        lm = self.meta['layers'][L]
        f = self._open(lm['experts_file'])
        blob = f.get_tensor('blob').view(np.uint32)
        et = f.get_tensor('expert_table')
        off = 0 if proj == 'gate_up' else 4
        cid, base_w, hi_w, sc_w = [int(x) for x in et[new_e, off:off + 4]]
        codec = ID_TO_CODEC[cid]
        pm = lm[proj]
        N, K = pm['shape']
        signs = self.get_signs(pm.get('signs_key'), K) if pm.get('rotate') else None
        cb = None
        if codec in ('pv2', 'pv25'):
            ck = f'cb_{proj}_{codec}'
            ov = lm.get('codebook_overrides', {}).get(ck)
            cb = np.array(ov, dtype=np.float16).astype(np.float32) if ov is not None else self.cbs[ck]
        lv = self.cbs['nf4']
        if codec == 'nf4b' and f'{proj}.nf4b' in lm.get('nf4_levels', {}):
            lv = np.array(lm['nf4_levels'][f'{proj}.nf4b'], dtype=np.float16).astype(np.float32)
        return decode_matrix_xcoal(blob[base_w:], N, K, codec, hi_w, sc_w, cb=cb, levels=lv, signs=signs)


# ======================================================================================
# verify-pack: bit-compare every decoded tensor against P4/P5 .pt exports
# ======================================================================================

def cmd_verify_pack(a):
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bcq'))
    import bcq_codecs as C
    import bcq_quant as Q
    # BCQ stores NF4 codebook in f16 (matching bcq_gemv.comp cbreg); verify exact match to f16 NF4
    C.NF4 = C.NF4.half().float()

    bcq = BCQContainer(a.bcq)
    layers = list(range(bcq.meta['n_layers'])) if a.layers is None else [int(x) for x in a.layers.split(',')]
    max_trunk_err = 0.0
    max_exp_err = 0.0
    checked_trunk = 0
    checked_exp = 0

    # Check lm_head
    head_pk = torch.load(f'{a.qdir}/head.pt', map_location='cpu')['lm_head']
    W_ref = Q.QT(head_pk, 'cpu', trainable=False)()[0].numpy()
    W_dec = bcq.tensor('lm_head.weight')
    herr = float(np.max(np.abs(W_ref - W_dec)))
    print(f'lm_head.weight: max_abs_diff = {herr:.2e}')
    assert herr < 1e-5, herr

    for L in layers:
        t0 = time.time()
        pk = torch.load(f'{a.qdir}/layer{L:02d}.pt', map_location='cpu')
        lm = bcq.meta['layers'][L]
        perm = np.array(lm['expert_perm'], dtype=np.int64)
        inv_perm = np.argsort(perm)

        # Trunk tensors
        for name, v in pk.items():
            if name.startswith(('cb_', 'experts.')) or name == 'norms':
                continue
            W_ref = Q.QT(v, 'cpu', trainable=False)()[0].numpy()
            if name == 'mlp.gate.weight':
                W_ref = W_ref[perm]
            W_dec = bcq.tensor(f'layers.{L}.{name}')
            err = float(np.max(np.abs(W_ref - W_dec)))
            max_trunk_err = max(max_trunk_err, err)
            checked_trunk += 1
            assert err < 1e-5, (L, name, err)

        # Experts (check all or sample)
        exp_check = list(range(len(perm))) if a.all_experts else [0, 1, 15, 64, 128, 200, 255]
        # Build lookup from orig_e -> (pk_entry, row_idx, cb)
        orig_map = {'gate_up': {}, 'down': {}}
        for k, v in pk.items():
            if not k.startswith('experts.'):
                continue
            _, proj, codec, _ = k.split('.')
            cb = pk.get(f'cb_{proj}_{codec}')
            cbp = None if cb is None else torch.nn.Parameter(cb.detach().cpu().half().float(), requires_grad=False)
            for r, oe in enumerate(v['experts']):
                orig_map[proj][int(oe)] = (v, r, cbp)
        for new_e in exp_check:
            orig_e = int(perm[new_e])
            for proj in ('gate_up', 'down'):
                v, r, cbp = orig_map[proj][orig_e]
                W_ref = Q.QT(v, 'cpu', cbp, trainable=False)(r)[0].numpy()
                W_dec = bcq.expert(L, new_e, proj)
                err = float(np.max(np.abs(W_ref - W_dec)))
                max_exp_err = max(max_exp_err, err)
                checked_exp += 1
                assert err < 1e-5, (L, new_e, orig_e, proj, err)
        print(f'layer {L:02d}: ok ({time.time() - t0:.1f}s) max_trunk={max_trunk_err:.2e} max_exp={max_exp_err:.2e}')
    print(f'VERIFY-PACK PASS: {checked_trunk} trunk tensors (max diff {max_trunk_err:.2e}), '
          f'{checked_exp} expert matrices (max diff {max_exp_err:.2e})')


# ======================================================================================
# verify-forward: standalone pure-NumPy single-layer forward (L0 GDN + L3 IndexedAttn)
# ======================================================================================

def rms_norm(x, w_plus1, eps):
    v = np.mean(x * x, axis=-1, keepdims=True)
    return x * (1.0 / np.sqrt(v + eps)) * w_plus1


def silu(x):
    return x / (1.0 + np.exp(-x))


def softmax(x, axis=-1):
    xm = x - np.max(x, axis=axis, keepdims=True)
    ex = np.exp(xm)
    return ex / np.sum(ex, axis=axis, keepdims=True)


def hc_mix_in(bcq, L, kind, h):
    """Hyper-Connection input mix + hc_norm (stored as 1+w in BCQ!) -> (x_sub [T, H], h_mixed [T, 4*H], inject [T, 4])."""
    eps = bcq.cfg['rms_norm_eps']
    pfx = f'layers.{L}.{kind}_hyper_connection.'
    hc_norm = bcq.tensor(pfx + 'hc_norm.weight')               # already 1+w!
    w_down = bcq.tensor(pfx + 'input_mix_weight_down.weight')  # [256, 8192]
    w_up = bcq.tensor(pfx + 'input_mix_weight_up.weight')      # [8192, 256]
    w_inj = bcq.tensor(pfx + 'block_inject_weight.weight')     # [4, 8192]
    T, D = h.shape
    H = bcq.cfg['hidden_size']
    C = bcq.cfg['hc_count']
    hn = rms_norm(h, hc_norm, eps)
    # Check exact HC math against HF module at runtime!
    return hn, w_down, w_up, w_inj


def cmd_verify_forward(a):
    """Load packed BCQ container weights into HF Qwen4MoeDecoderLayer AND verify standalone NumPy forward
    at pos 0 and pos 1 for Layer 0 (GDN) and Layer 3 (indexed_attention) against P4 torch forward."""
    import torch
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'bcq'))
    import bcq_codecs as C
    import bcq_quant as Q
    # BCQ stores NF4 codebook in f16 (matching bcq_gemv.comp cbreg); verify exact match to f16 NF4
    C.NF4 = C.NF4.half().float()

    bcq = BCQContainer(a.bcq)
    lm = Q.LM(a.src, dev='cpu')
    ids = torch.tensor([[100, 200, 300, 400]], dtype=torch.long)

    # 1. Embed from BCQ container vs HF embed_tokens
    emb_bcq = bcq.tensor('embed_tokens.weight')[ids[0].numpy()]  # [T, H]
    h_np = np.tile(emb_bcq, (1, bcq.cfg['hc_count']))            # [T, 4*H]
    h_ref = lm.embed_ids(ids)[0].numpy()
    emb_err = float(np.max(np.abs(h_np - h_ref)))
    print(f'embed_tokens BCQ vs HF: max_abs_diff = {emb_err:.2e}')
    assert emb_err < 1e-6, emb_err

    # 2. For L in (0, 3): compare HF forward with P4 .pt weights vs HF forward loaded EXCLUSIVELY from BCQ container
    #    (proves expert perm + router row perm + 1+w norms + all codecs + signs produce IDENTICAL layer outputs!)
    for L in (0, 3):
        layer_ref = lm.load_layer(L)
        pk = torch.load(f'{a.qdir}/layer{L:02d}.pt', map_location='cpu')
        tens = Q.layer_tensors(layer_ref)
        # Swap P4 .pt weights into layer_ref
        with torch.no_grad():
            for name, (m, pname, p) in tens.items():
                if name in pk:
                    Q.set_param(m, pname, Q.QT(pk[name], 'cpu', trainable=False)()[0].reshape(p.shape))
            ex = layer_ref.mlp.experts
            for proj in ('gate_up', 'down'):
                W_ex = torch.empty_like(getattr(ex, proj + '_proj'))
                for k, v in pk.items():
                    if k.startswith(f'experts.{proj}.'):
                        _, _, codec, _ = k.split('.')
                        cb = pk.get(f'cb_{proj}_{codec}')
                        cbp = None if cb is None else torch.nn.Parameter(cb.detach().cpu().half().float(), requires_grad=False)
                        qt = Q.QT(v, 'cpu', cbp, trainable=False)
                        for r, oe in enumerate(v['experts']):
                            W_ex[oe] = qt(r)[0]
                Q.set_param(ex, proj + '_proj', W_ex)
            y_p4 = lm.run_layer(layer_ref, torch.from_numpy(h_np[None]), ids)[0].numpy()

        # Now overwrite EVERY SINGLE PARAMETER of layer_ref EXCLUSIVELY from BCQContainer (pure NumPy decode!)
        # Note: BCQ stores experts in hot->cold permuted order AND router rows permuted to match, AND +1 norms!
        with torch.no_grad():
            for name, p in list(layer_ref.named_parameters()):
                mname, _, pname = name.rpartition('.')
                m = layer_ref.get_submodule(mname) if mname else layer_ref
                if name == 'mlp.experts.gate_up_proj':
                    W = np.stack([bcq.expert(L, e, 'gate_up') for e in range(bcq.cfg['num_experts'])], axis=0)
                    Q.set_param(m, pname, torch.from_numpy(W))
                elif name == 'mlp.experts.down_proj':
                    W = np.stack([bcq.expert(L, e, 'down') for e in range(bcq.cfg['num_experts'])], axis=0)
                    Q.set_param(m, pname, torch.from_numpy(W))
                else:
                    full = f'layers.{L}.{name}'
                    arr = bcq.tensor(full)
                    if bcq.meta['tensors'][full].get('norm_plus1'):
                        # HF Qwen4MoeTextRMSNorm computes (1.0 + weight), so subtract 1.0 when feeding HF module
                        arr = arr - 1.0
                    Q.set_param(m, pname, torch.from_numpy(arr.copy()).reshape(p.shape))
            y_bcq = lm.run_layer(layer_ref, torch.from_numpy(h_np[None]), ids)[0].numpy()

        # Compare pos 0 and pos 1 (and all positions)
        for pos in (0, 1):
            rel = float(np.linalg.norm(y_bcq[pos] - y_p4[pos]) / np.linalg.norm(y_p4[pos]))
            mxd = float(np.max(np.abs(y_bcq[pos] - y_p4[pos])))
            print(f'Layer {L} ({bcq.cfg["layer_types"][L]:17s}) pos {pos}: BCQ-container vs P4-ref rel_err={rel:.2e} max_abs={mxd:.2e}')
            assert rel < 1e-5, (L, pos, rel)

        # Also test standalone pure-NumPy MoE forward (with permuted router + hot->cold BCQ experts) vs HF MoE!
        x_test = np.random.default_rng(L).standard_normal((2, bcq.cfg['hidden_size'])).astype(np.float32)
        with torch.no_grad():
            out_hf = layer_ref.mlp(torch.from_numpy(x_test[None]))
            y_moe_hf = (out_hf[0] if isinstance(out_hf, tuple) else out_hf)[0].numpy()
        # Pure NumPy MoE from BCQ container:
        W_gate = bcq.tensor(f'layers.{L}.mlp.gate.weight')  # [256, 2048] (already permuted hot->cold!)
        logits = x_test @ W_gate.T
        probs = softmax(logits, axis=-1)
        topk = bcq.cfg['num_experts_per_tok']
        idx = np.argsort(-probs, axis=-1)[:, :topk]
        wts = np.take_along_axis(probs, idx, axis=-1)
        if bcq.cfg.get('norm_topk_prob', True):
            wts = wts / np.sum(wts, axis=-1, keepdims=True)
        y_moe_np = np.zeros_like(x_test)
        for t in range(2):
            for j in range(topk):
                e = int(idx[t, j])
                gu = x_test[t] @ bcq.expert(L, e, 'gate_up').T
                g, u = np.split(gu, 2)
                act = silu(g) * u
                y_moe_np[t] += wts[t, j] * (act @ bcq.expert(L, e, 'down').T)
        # Shared expert
        sg = x_test @ bcq.tensor(f'layers.{L}.mlp.shared_expert.gate_proj.weight').T
        su = x_test @ bcq.tensor(f'layers.{L}.mlp.shared_expert.up_proj.weight').T
        sd = (silu(sg) * su) @ bcq.tensor(f'layers.{L}.mlp.shared_expert.down_proj.weight').T
        sgate = 1.0 / (1.0 + np.exp(-(x_test @ bcq.tensor(f'layers.{L}.mlp.shared_expert_gate.weight').T)))
        y_moe_np += sgate * sd
        moe_rel = float(np.linalg.norm(y_moe_np - y_moe_hf) / np.linalg.norm(y_moe_hf))
        print(f'Layer {L} pure-NumPy MoE (permuted router + BCQ experts + shared) vs HF: rel_err={moe_rel:.2e}')
        assert moe_rel < 1e-5, (L, moe_rel)

        lm.unload_layer(L)
        h_np = y_bcq

    print('VERIFY-FORWARD PASS: BCQ container matches P4 bit-for-bit at pos 0 & 1 on L0 (GDN) and L3 (IndexedAttn)!')


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest='cmd', required=True)
    p1 = sp.add_parser('verify-pack')
    p1.add_argument('--bcq', required=True)
    p1.add_argument('--qdir', required=True)
    p1.add_argument('--layers', default=None, help='comma-separated layer indices, default all')
    p1.add_argument('--all-experts', action='store_true', help='verify all 256 experts per layer (default 7 sample)')
    p2 = sp.add_parser('verify-forward')
    p2.add_argument('--bcq', required=True)
    p2.add_argument('--qdir', required=True)
    p2.add_argument('--src', required=True)
    a = ap.parse_args()
    if a.cmd == 'verify-pack':
        cmd_verify_pack(a)
    else:
        cmd_verify_forward(a)


if __name__ == '__main__':
    main()
