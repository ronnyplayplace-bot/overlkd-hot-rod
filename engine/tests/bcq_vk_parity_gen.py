#!/usr/bin/env python3
"""Generate real-weight golden binary fixtures from a packed BCQ container for tests/bcq_vk_parity."""
import json
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_decode import BCQContainer, silu  # noqa: E402


def pack_cb_u32(bcq):
    """Global codebook buffer CB[128] u32: [0..15]=nf4 (lo16), [32..47]=pv2 (f16vec2), [64..95]=pv25 (f16vec2)."""
    cb = np.zeros(128, dtype=np.uint32)
    nf4 = np.array(bcq.meta['codebooks']['nf4'], dtype=np.float16).view(np.uint16).astype(np.uint32)
    cb[0:16] = nf4
    for base, key in [(32, 'cb_gate_up_pv2'), (64, 'cb_gate_up_pv25')]:
        arr = np.array(bcq.meta['codebooks'][key], dtype=np.float16).view(np.uint16).astype(np.uint32)  # [k, 2]
        cb[base:base + len(arr)] = arr[:, 0] | (arr[:, 1] << 16)
    return cb


def main():
    bcq_dir = sys.argv[1]
    out_dir = sys.argv[2]
    os.makedirs(out_dir, exist_ok=True)
    bcq = BCQContainer(bcq_dir)
    rng = np.random.default_rng(42)

    pack_cb_u32(bcq).tofile(f'{out_dir}/cb.bin')

    # ---- Dense tests: q8r (L3 q_proj & L0 router), q6r (L0 in_proj_qkv & out_proj, rotated!), nf4b (L0 hot expert) ----
    dense_cases = [
        # (name_or_expert, M, lpr_override)
        ('layers.3.self_attn.q_proj.weight', 1),
        ('layers.3.self_attn.q_proj.weight', 4),
        ('layers.0.mlp.gate.weight', 1),
        ('layers.0.linear_attn.in_proj_qkv.weight', 1),
        ('layers.0.linear_attn.in_proj_qkv.weight', 4),
        ('layers.0.linear_attn.out_proj.weight', 1),
        ('layers.0.attn_hyper_connection.input_mix_weight_up.weight', 1),  # K=256 q8r!
        ('EXPERT:0:0:gate_up', 1),   # nf4b rotated K=2048
        ('EXPERT:0:0:down', 1),      # nf4b rotated K=512
    ]
    meta_rows = []
    f_trunk = bcq._open('trunk.safetensors')
    for i, (spec, M) in enumerate(dense_cases):
        if spec.startswith('EXPERT:'):
            _, Ls, es, proj = spec.split(':')
            L, e = int(Ls), int(es)
            lm = bcq.meta['layers'][L]
            fe = bcq._open(lm['experts_file'])
            et = fe.get_tensor('expert_table')
            off = 0 if proj == 'gate_up' else 4
            cid, base_w, hi_w, sc_w = [int(x) for x in et[e, off:off + 4]]
            assert cid == 6, f'expected nf4b expert at L={L} e={e} {proj}, got cid={cid}'
            N, K = lm[proj]['shape']
            lpr = min(32, K // 32)
            # Slice just this expert's words from blob
            blob = fe.get_tensor('blob').view(np.uint32)
            end_w = sc_w + (N * (K // 128) + 1) // 2
            end_w = (end_w + 15) & ~15
            w_u32 = np.ascontiguousarray(blob[base_w:base_w + end_w])
            W_ref = bcq.expert(L, e, proj)
            do_rot = 1 if lm[proj]['rotate'] else 0
            s_u32 = f_trunk.get_tensor(lm[proj]['signs_key']) if do_rot else np.zeros(K // 32, dtype=np.uint32)
        else:
            info = bcq.meta['tensors'][spec]
            cid = int(info['codec_id'])
            N, K = info['shape']
            hi_w, sc_w = int(info['hi_off_words']), int(info['sc_off_words'])
            lpr = int(info['lpr']) if cid != 8 else min(32, K // 16)
            w_u32 = np.ascontiguousarray(f_trunk.get_tensor(info['key']).view(np.uint32))
            W_ref = bcq.tensor(spec)
            do_rot = 1 if info.get('rotate') else 0
            s_u32 = f_trunk.get_tensor(info['signs_key']) if do_rot else np.zeros(K // 32, dtype=np.uint32)

        X = rng.standard_normal((M, K)).astype(np.float32) * 0.5
        Y_ref = (X @ W_ref.T).astype(np.float32)
        w_u32.tofile(f'{out_dir}/dense_{i}_w.bin')
        X.tofile(f'{out_dir}/dense_{i}_x.bin')
        np.ascontiguousarray(s_u32, dtype=np.uint32).tofile(f'{out_dir}/dense_{i}_s.bin')
        Y_ref.tofile(f'{out_dir}/dense_{i}_yref.bin')
        meta_rows.append([cid, N, K, M, hi_w, sc_w, lpr, do_rot])
    np.array(meta_rows, dtype=np.uint32).tofile(f'{out_dir}/dense_meta.bin')

    # ---- Fused MoE test on Layer 0: pick 8 experts covering nf4b + pv25 + pv2 on BOTH gate_up and down! ----
    L = 0
    lm = bcq.meta['layers'][L]
    fe = bcq._open(lm['experts_file'])
    blob = fe.get_tensor('blob')
    et = fe.get_tensor('expert_table')
    gu_c = lm['gate_up']['codecs']
    dn_c = lm['down']['codecs']
    picks = []
    for want in ('nf4b', 'pv25', 'pv2'):
        for e in range(len(gu_c)):
            if gu_c[e] == want and e not in picks:
                picks.append(e)
                if len([x for x in picks if gu_c[x] == want]) >= (2 if want == 'nf4b' else 3):
                    break
    assert len(picks) == 8, picks
    print(f'MoE L0 mixed 8 experts: {[(e, gu_c[e], dn_c[e]) for e in picks]}')

    M, K, I, top_k = 4, 2048, 512, 8
    X = rng.standard_normal((M, K)).astype(np.float32) * 0.5
    tk = np.tile(np.array(picks, dtype=np.uint32)[None, :], (M, 1))
    # Rotate picks slightly across batch rows for real M=4 test
    for m in range(1, M):
        tk[m] = np.roll(tk[0], m)
    tw = rng.uniform(0.05, 0.25, size=(M, top_k)).astype(np.float32)
    tw /= tw.sum(axis=-1, keepdims=True)

    act_ref = np.zeros((M, top_k, I), dtype=np.float32)
    y_ref = np.zeros((M, K), dtype=np.float32)
    for m in range(M):
        for s in range(top_k):
            e = int(tk[m, s])
            gu = X[m] @ bcq.expert(L, e, 'gate_up').T
            g, u = np.split(gu, 2)
            a = silu(g) * u
            act_ref[m, s] = a
            y_ref[m] += tw[m, s] * (a @ bcq.expert(L, e, 'down').T)

    np.array([M, K, I, top_k], dtype=np.uint32).tofile(f'{out_dir}/moe_meta.bin')
    blob.tofile(f'{out_dir}/moe_blob.bin')
    et.tofile(f'{out_dir}/moe_et.bin')
    tk.tofile(f'{out_dir}/moe_tk.bin')
    tw.tofile(f'{out_dir}/moe_tw.bin')
    X.tofile(f'{out_dir}/moe_x.bin')
    f_trunk.get_tensor(lm['gate_up']['signs_key']).tofile(f'{out_dir}/moe_sgu.bin')
    f_trunk.get_tensor(lm['down']['signs_key']).tofile(f'{out_dir}/moe_sdn.bin')
    act_ref.tofile(f'{out_dir}/moe_act_ref.bin')
    y_ref.tofile(f'{out_dir}/moe_y_ref.bin')
    print(f'Wrote fixtures to {out_dir}')


if __name__ == '__main__':
    main()
