#!/usr/bin/env python3
"""Check bcq_quant.LM's layer-major loop against HF's own forward on the first 2 layers, and time a layer."""
import os
import sys
import time

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from bcq_quant import LM  # noqa: E402

src = os.path.expanduser('~/bcq/src')
lm = LM(src)
torch.manual_seed(0)
ids = torch.randint(0, 200000, (2, 512))
with torch.no_grad():
    layers = [lm.load_layer(i) for i in range(2)]
    h = lm.embed_ids(ids)
    for l in layers:
        h = lm.run_layer(l, h, ids.to(lm.dev))
    mine = lm.model.hyper_connection_mixer(h)
    n = lm.cfg.num_hidden_layers
    lm.model.config.num_hidden_layers = 2
    emb = torch.nn.functional.embedding(ids, lm.embed).to(lm.dev)
    ref = lm.model(inputs_embeds=emb, ple_input_ids=ids.to(lm.dev), use_cache=False).last_hidden_state
    lm.model.config.num_hidden_layers = n
    err = ((mine.float() - ref.float()).norm() / ref.float().norm()).item()
    print(f'layer-major vs HF forward, 2 layers: rel err {err:.2e}')
    assert err < 1e-2, err
    for i in range(2):
        lm.unload_layer(i)
    L = 3
    t = time.time()
    layer = lm.load_layer(L)
    torch.cuda.synchronize()
    tl = time.time() - t
    x = torch.randn(4, 2048, lm.cfg.hidden_size * lm.cfg.hc_count, device=lm.dev, dtype=torch.bfloat16)
    xi = torch.randint(0, 200000, (4, 2048), device=lm.dev)
    lm.run_layer(layer, x, xi)
    torch.cuda.synchronize()
    t = time.time()
    lm.run_layer(layer, x, xi)
    torch.cuda.synchronize()
    print(f'layer {L}: load {tl:.1f}s, forward 4x2048 tokens {time.time() - t:.2f}s, '
          f'peak mem {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB')
