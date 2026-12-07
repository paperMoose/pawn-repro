"""Experiment 1: does GAB's board-reading matter?

For each checkpoint, score three versions of the same weights:
  normal  - GAB mixes its templates based on the board (as trained)
  frozen  - every layer uses its average mix for every board (geometry kept, board-reading removed)
  off     - no GAB bias at all

Usage: PYTHONPATH=. uv run scripts/freeze_gab.py runs/abl_2m/final runs/pawn1m_180m/final
"""

import json
import sys

import mlx.core as mx
import numpy as np

from pawn import model as M
from pawn.engine import Engine, load_puzzles, puzzle_results
from train import load_shards, validate

orig = M.GAB.__call__
MODE = {"mode": "normal", "record": None}


def patched(self, x, templates):
    mode = MODE["mode"]
    if mode == "record":
        z = M.nn.silu(M.lin(self.hidden, M.lin(self.squeeze, x).reshape(x.shape[0], -1)))
        MODE["record"].setdefault(id(self), []).append(np.array(M.lin(self.mix, z).astype(mx.float32)))
        return orig(self, x, templates)
    if mode == "frozen":
        t = templates.astype(x.dtype).reshape(self.t, 64 * 64)
        bias = (self.mean_w.astype(x.dtype).reshape(self.heads, self.t) @ t).reshape(1, self.heads, 64, 64)
        return mx.broadcast_to(bias, (x.shape[0], self.heads, 64, 64))
    if mode == "off":
        return mx.zeros((x.shape[0], self.heads, 64, 64), x.dtype)
    return orig(self, x, templates)


M.GAB.__call__ = patched
val = load_shards(["data/shards/val.npz"])
puzzles = load_puzzles()
results = {}

for path in sys.argv[1:]:
    model = M.load(path)
    # average mix per layer over 16K training-distribution positions
    MODE.update(mode="record", record={})
    for s in range(0, 16384, 4096):
        idx = np.arange(s, s + 4096)
        model(mx.array(val["sq"][idx].astype(np.int32)), mx.array(val["meta"][idx].astype(np.int32)))
    for b in model.blocks:
        b.gab.mean_w = mx.array(np.concatenate(MODE["record"][id(b.gab)]).mean(0))

    res = {}
    for mode in ("normal", "frozen", "off"):
        MODE["mode"] = mode
        solved = puzzle_results(Engine(model), puzzles)
        v = validate(model, val)
        res[mode] = {"puzzles": float(solved.mean()), "move_loss": round(v["move_loss"], 4),
                     "top1": round(v["top1"], 4), "solved": solved}
    base = res["normal"]["solved"]
    print(f"\n{path}")
    print(f"  {'version':8} {'puzzles':>8} {'move loss':>10} {'top-1':>7}   vs normal: gained / lost puzzles")
    for mode, r in res.items():
        gained, lost = int((r["solved"] & ~base).sum()), int((~r["solved"] & base).sum())
        print(f"  {mode:8} {r['puzzles']:8.2%} {r['move_loss']:10.4f} {r['top1']:7.2%}   {gained:5d} / {lost:5d}")
    results[path] = {m: {k: v for k, v in r.items() if k != "solved"} for m, r in res.items()}

with open("runs/exp_freeze_gab.json", "w") as f:
    json.dump(results, f, indent=2)
