"""Run our GAB checks on the ORIGINAL Pawn weights, using the original code.

  cd <original pawn checkout> && PYTHONPATH=. <this repo>/.venv/bin/python <this repo>/scripts/check_original_gab.py

Measures, per layer: board-reader hidden units that ever switch on, and how much the
GAB bias changes from board to board. Then scores puzzles normal / recipe locked / GAB off.
"""

import csv
import json
import os
import sys

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from pawn import model as M
from pawn.engine import Engine

REPRO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PUZZLES = sys.argv[1] if len(sys.argv) > 1 else os.path.join(REPRO, "data", "puzzles.csv")
MODE = {"mode": "normal", "rec": None}
orig = M.GAB.__call__


def patched(self, x, templates):
    B, c = x.shape[0], self.cfg
    z = x.reshape(B, 64, c.gab_pool, -1).mean(-1).reshape(B, -1)
    pre = self.compress(z)
    z = self.norm1(nn.gelu(pre))
    w = self.norm2(nn.gelu(self.mix(z)).reshape(B, c.heads, c.gab_templates))
    if MODE["mode"] == "record":
        MODE["rec"].setdefault(id(self), []).append((np.array(pre.astype(mx.float32)), np.array(w.astype(mx.float32))))
    elif MODE["mode"] == "frozen":
        w = mx.broadcast_to(self.mean_w.astype(w.dtype), w.shape)
    elif MODE["mode"] == "off":
        return None
    return templates(w).reshape(B, c.heads, 64, 64).astype(x.dtype)


M.GAB.__call__ = patched


def solved_list(engine, rows):
    """Same protocol and logic as pawn.engine.puzzle_accuracy, but returns per-puzzle results."""
    boards = [chess.Board(r["FEN"]) for r in rows]
    moves = [r["Moves"].split() for r in rows]
    solved = [None] * len(rows)
    ply = 0
    while True:
        active = [i for i in range(len(rows)) if solved[i] is None]
        if not active:
            break
        need = []
        for i in active:
            if ply >= len(moves[i]):
                solved[i] = True
            elif ply % 2 == 0:
                boards[i].push_uci(moves[i][ply])
            else:
                need.append(i)
        for i, mv in zip(need, engine.best_moves([boards[i] for i in need])):
            boards[i].push(mv)
            if mv.uci() != moves[i][ply]:
                solved[i] = boards[i].is_checkmate()
        ply += 1
    return np.array(solved, dtype=bool)


model = M.load("weights/pawn-1m")
rows = list(csv.DictReader(open(PUZZLES)))
print("params", M.count_params(model), "puzzles", len(rows))

# positions to measure on: every puzzle position after the opponent's setup move
boards = []
for r in rows:
    b = chess.Board(r["FEN"])
    b.push_uci(r["Moves"].split()[0])
    boards.append(b)
eng = Engine(model)
MODE.update(mode="record", rec={})
eng.logits(boards[:4096])
blocks = [b.gab for b in model.blocks]
print("\nlayer  units ever on (of 32)  mean pre-act  recipe vs average board  bias vs average board")
health = []
for i, g in enumerate(blocks):
    pre = np.concatenate([p for p, _ in MODE["rec"][id(g)]])
    w = np.concatenate([x for _, x in MODE["rec"][id(g)]])           # (N, heads, 16)
    mean_w = w.mean(0)
    g.mean_w = mx.array(mean_w)
    rel_w = (np.linalg.norm(w - mean_w, axis=2) / np.linalg.norm(mean_w, axis=1)).mean()
    T = np.array(model.templates.weight.astype(mx.float32))         # (4096, 16)
    tb = np.array(model.templates.bias.astype(mx.float32))
    bias_mean = mean_w @ T.T + tb                                     # (heads, 4096)
    dev = np.einsum("nht,ft->nhf", w[:512] - mean_w, T)              # bias change for 512 boards
    rel_b = (np.linalg.norm(dev, axis=2) / np.linalg.norm(bias_mean, axis=1)).mean()
    on = int((pre > -3).any(0).sum())
    health.append({"layer": i + 1, "units_on": on, "mean_pre": float(pre.mean()), "recipe_change": float(rel_w), "bias_change": float(rel_b)})
    print(f"  {i + 1}        {on:5d}            {pre.mean():8.2f}          {rel_w:6.1%}                 {rel_b:6.1%}")

res = {}
for mode in ("normal", "frozen", "off"):
    MODE["mode"] = mode
    res[mode] = solved_list(Engine(model), rows)
base = res["normal"]
print("\nversion   puzzles   gained / lost vs normal")
for mode, s in res.items():
    print(f"  {mode:7} {s.mean():8.2%}   {int((s & ~base).sum()):5d} / {int((~s & base).sum()):5d}")

json.dump({"health": health, "puzzles": {k: float(v.mean()) for k, v in res.items()},
           "flips": {k: [int((v & ~base).sum()), int((~v & base).sum())] for k, v in res.items()}},
          open(os.path.join(REPRO, "runs", "original_gab_check.json"), "w"), indent=2)
