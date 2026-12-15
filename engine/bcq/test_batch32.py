#!/usr/bin/env python3
"""Row independence in fp32: if batch-vs-alone stays ~1e-2 in fp32 it is a cross-row bug, not bf16 noise."""
import os, sys, torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_quant import LM
lm = LM(os.path.expanduser('~/bcq/src'))
ids = torch.load(os.path.expanduser('~/bcq/work/corpus.pt'))['eval'][:4]
with torch.no_grad():
    for L in (0, 3, 4):
        layer = lm.load_layer(L)
        for m in layer.modules():
            for k, p in list(m._parameters.items()):
                if p is not None and p.is_floating_point():
                    m._parameters[k] = torch.nn.Parameter(p.float(), requires_grad=False)
        hb = lm.embed_ids(ids).float()
        ob = lm.run_layer(layer, hb, ids.to(lm.dev))
        oiso = lm.run_layer(layer, hb[:1], ids[:1].to(lm.dev))
        oiso2 = lm.run_layer(layer, hb[:1], ids[:1].to(lm.dev))
        d = ((ob[:1] - oiso).norm() / oiso.norm()).item()
        d2 = ((oiso2 - oiso).norm() / oiso.norm()).item()
        print(f'layer {L} fp32: batch-vs-alone {d:.2e}, alone twice {d2:.2e}', flush=True)
        lm.unload_layer(L)
