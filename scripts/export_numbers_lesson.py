"""Real moves per piece type, plus Pawn's learned knight template, for the 'how the numbers get set' lesson.

  PYTHONPATH=. uv run scripts/export_numbers_lesson.py   ->  lab/numbers-lesson.json
"""

import json

import mlx.core as mx
import numpy as np

from pawn import model as M

d = np.load("data/shards/val.npz")
best = d["moves"][np.arange(len(d["moves"])), d["weights"].argmax(1)]  # the move Stockfish liked most
frm, to = best // 64, best % 64
piece = d["sq"][np.arange(len(frm)), frm]  # 1..6 = our P N B R Q K, board mirrored so we're always at the bottom

out = {"pieces": {}}
for code, name in zip(range(2, 7), ["knight", "bishop", "rook", "queen", "king"]):
    sel = np.flatnonzero(piece == code)[:30000]
    pairs = np.stack([frm[sel], to[sel]], 1)
    out["pieces"][name] = {"moves": pairs.ravel().tolist(), "count": len(sel),
                           "common_from": int(np.bincount(frm[sel], minlength=64).argmax())}

# Pawn's own knight-shaped template (map 14), flipped so the pattern points up
T = np.array(M.load("runs/pawn1m_180m/final").templates.astype(mx.float32))
out["pawn_knight_map"] = np.round(-T[13], 3).tolist()

with open("lab/numbers-lesson.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print({k: (v["count"], v["common_from"]) for k, v in out["pieces"].items()})
