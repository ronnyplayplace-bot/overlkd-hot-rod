#!/usr/bin/env python3
"""Does a row's output depend on the other rows in its batch? Compare row 0 alone vs inside a batch of 4."""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_quant import LM  # noqa: E402

lm = LM(os.path.expanduser('~/bcq/src'))
ids = torch.load(os.path.expanduser('~/bcq/work/corpus.pt'))['eval'][:4]
with torch.no_grad():
    hb = lm.embed_ids(ids)
    h1 = lm.embed_ids(ids[:1])
    for L in range(int(sys.argv[1]) if len(sys.argv) > 1 else 8):
        layer = lm.load_layer(L)
        ob = lm.run_layer(layer, hb, ids.to(lm.dev))
        o1 = lm.run_layer(layer, h1, ids[:1].to(lm.dev))
        # same input for both: isolates this layer
        oiso = lm.run_layer(layer, hb[:1], ids[:1].to(lm.dev))
        d_layer = ((ob[:1].float() - oiso.float()).norm() / oiso.float().norm()).item()
        d_acc = ((ob[:1].float() - o1.float()).norm() / o1.float().norm()).item()
        print(f'layer {L} {lm.cfg.layer_types[L]:17s} batch-vs-alone this layer {d_layer:.2e}  accumulated {d_acc:.2e}', flush=True)
        hb, h1 = ob, o1
        lm.unload_layer(L)
