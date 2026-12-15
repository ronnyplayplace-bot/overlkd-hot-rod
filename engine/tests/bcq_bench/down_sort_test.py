#!/usr/bin/env python3
"""BCQ: does sorting each expert's 512 intermediate channels by activation energy (exact: permute
gate_up rows and down columns together) lower unrotated down error? Same metric as rotation_test.py."""
import numpy as np
import rotation_test as rt

r = rt.gguf.GGUFReader(rt.IMAT)
im = {t.name: np.asarray(t.data, np.float32) for t in r.tensors}
cod = {'q4s': lambda v, a: rt.q_uniform(v, a, -8, 7, 0.0), 'nf4b': lambda v, a: rt.q_levels(v, a, rt.NF4),
       'pv2': lambda v, a: rt.q_pv(v, a, rt.train_pv([v], [a], 16)), 'pv25': lambda v, a: rt.q_pv(v, a, rt.train_pv([v], [a], 32))}
for L in (3, 4):
    cnt = im[f'blk.{L}.ffn_gate_exps.weight.counts'].ravel()
    order = np.argsort(-cnt)
    raw, shp = rt.st_tensor('model-00013-of-00033.safetensors', f'model.language_model.layers.{L}.mlp.experts.down_proj')
    per = shp[1] * shp[2]
    for cls, e in (('hot', order[0]), ('hot', order[1]), ('cold', order[-9])):
        W = rt.bf16(raw, e * per, (e + 1) * per).reshape(shp[1], shp[2])
        act = im[f'blk.{L}.ffn_down_exps.weight.in_sum2'][e] / max(cnt[e], 1) + 1e-8
        out = []
        for lab, p in (('nat', np.arange(512)), ('sort', np.argsort(-act))):
            Wp, ap = W[:, p], act[p]
            v = Wp.reshape(-1, rt.G)
            a = np.broadcast_to(ap.reshape(1, 4, rt.G), (shp[1], 4, rt.G)).reshape(-1, rt.G)
            out.append({c: rt.wmse(Wp, f(v, a).reshape(Wp.shape), ap[None]) * 1e3 for c, f in cod.items()})
        print(f'L{L} {cls} e{e}: ' + '  '.join(f'{c} {out[0][c]:.2f}->{out[1][c]:.2f} ({(out[1][c] / out[0][c] - 1) * 100:+.0f}%)' for c in cod), flush=True)
