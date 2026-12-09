"""Puzzle score with and without lookahead.

Usage: PYTHONPATH=. uv run scripts/eval_search.py runs/pawn1m_180m/final [--settings 1:0,1:3,1:5,2:3] [--limit N]
Each setting is depth:k; depth 0 means no search (plain Pawn). Writes runs/search_<model>.json.
"""

import argparse
import json
import os
import time

from pawn import model as M
from pawn.engine import Engine, load_puzzles, puzzle_accuracy
from pawn.search import SearchEngine

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--settings", default="0:0,1:3,1:5,1:10,2:3,2:5")
ap.add_argument("--limit", type=int, default=None)
a = ap.parse_args()

model = M.load(a.ckpt)
puzzles = load_puzzles()[: a.limit]
name = a.ckpt.rstrip("/").split("/")[-2]
out_path = f"runs/search_{name}.json"
results = json.load(open(out_path)) if os.path.exists(out_path) and not a.limit else {}
for s in a.settings.split(","):
    depth, k = map(int, s.split(":"))
    eng = Engine(model) if depth == 0 else SearchEngine(model, k=k, depth=depth)
    t = time.time()
    acc, buckets = puzzle_accuracy(eng, puzzles, by_rating=True)
    secs = time.time() - t
    key = "none" if depth == 0 else f"depth{depth}_k{k}"
    results[key] = {"all": float(acc), **{b: float(x) for b, x in buckets.items()}, "seconds": round(secs, 1)}
    print(f"{key:12s} {acc * 100:6.2f}%  " + "  ".join(f"{b}:{x * 100:.0f}" for b, x in buckets.items()) + f"  ({secs:.0f}s)", flush=True)
if not a.limit:
    json.dump(results, open(out_path, "w"), indent=1)
