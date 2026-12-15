#!/usr/bin/env python3
"""Compare p36 greedy decode with the llama.cpp reference (ref-llamacpp.json).
usage: qwen4_parity.py REF.json MODEL [chunk]   (needs tests/qwen4_parity built)"""
import json, subprocess, sys, os, tempfile

ref = json.load(open(sys.argv[1]))
with tempfile.NamedTemporaryFile("w", suffix=".txt", delete=False, dir=os.path.dirname(os.path.abspath(sys.argv[1]))) as f:
    for r in ref:
        f.write(f"{len(r['tokens'])} " + " ".join(map(str, r["prompt_tokens"])) + "\n")
    inp = f.name
cmd = [os.path.join(os.path.dirname(__file__), "qwen4_parity"), sys.argv[2], inp] + sys.argv[3:4]
out = subprocess.run(cmd, capture_output=True, text=True)
os.unlink(inp)
if out.returncode:
    sys.stderr.write(out.stderr[-3000:]); sys.exit(1)
runs, cur = [], []
for line in out.stdout.splitlines():
    if line == "END":
        runs.append(cur); cur = []
    elif line[:1].isdigit():
        cur.append([(int(a), float(b)) for a, b in (x.split(":") for x in line.split()[1:])])
fail = 0
for r, got in zip(ref, runs):
    want = r["tokens"]
    first = next((i for i, (w, g) in enumerate(zip(want, got)) if g[0][0] != w), None)
    # top-1 logprob deltas over the agreeing prefix
    n = len(want) if first is None else first
    dl = [abs(got[i][0][1] - r["probs"][i]["logprob"]) for i in range(n)]
    print(f"{r['prompt'][:28]!r:32} match {n}/{len(want)}  max|dlogp| {max(dl) if dl else float('nan'):.4f}")
    if first is not None:
        fail += 1
        alt = [t["id"] for t in r["probs"][first]["top_logprobs"][:3]]
        print(f"   diverge at {first}: ref {want[first]} (top3 {alt}) p36 {got[first][:3]}")
sys.exit(1 if fail else 0)
