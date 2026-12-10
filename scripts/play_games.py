"""Pawn (no search) vs Stockfish capped at a UCI_Elo. Records every Pawn move's top-3 guesses.

Usage: PYTHONPATH=. uv run scripts/play_games.py runs/pawn1m_180m/final --elo 2000 --games 10
Writes site-clip/games_<elo>.json: one entry per game with result and per-ply moves.
"""

import argparse
import json

import chess
import chess.engine
import numpy as np

from pawn import model as M
from pawn.board import index_to_move
from pawn.engine import Engine

ap = argparse.ArgumentParser()
ap.add_argument("ckpt")
ap.add_argument("--elo", type=int, default=2000)
ap.add_argument("--games", type=int, default=10)
ap.add_argument("--movetime", type=float, default=0.1)
ap.add_argument("--tag", default="")
a = ap.parse_args()

eng = Engine(M.load(a.ckpt))
sf = chess.engine.SimpleEngine.popen_uci("/opt/homebrew/bin/stockfish")
sf.configure({"UCI_LimitStrength": True, "UCI_Elo": a.elo})

games, score = [], 0.0
for g in range(a.games):
    pawn_white = g % 2 == 0
    b = chess.Board()
    plies = []
    while not b.is_game_over(claim_draw=True) and b.ply() < 300:
        if b.turn == pawn_white:
            logits, v = eng.evaluate([b])
            lg = logits[0]
            p = np.exp(lg - lg.max())
            p /= p.sum()
            top = [int(i) for i in np.argsort(-p)[:3] if np.isfinite(lg[i])]
            guesses = [{"san": b.san(index_to_move(b, i)), "p": round(float(p[i]), 4)} for i in top]
            m = index_to_move(b, top[0])
            plies.append({"by": "pawn", "uci": m.uci(), "san": b.san(m), "top": guesses, "win": round(float(v[0]), 3)})
        else:
            m = sf.play(b, chess.engine.Limit(time=a.movetime)).move
            plies.append({"by": "sf", "uci": m.uci(), "san": b.san(m)})
        b.push(m)
    res = b.result(claim_draw=True)
    pts = {"1-0": 1.0, "0-1": 0.0}.get(res, 0.5)
    pts = pts if pawn_white else 1 - pts
    score += pts
    games.append({"pawn_white": pawn_white, "result": res, "pawn_points": pts, "plies": plies})
    print(f"game {g}: pawn {'white' if pawn_white else 'black'} {res} ({len(plies)} plies)", flush=True)
sf.quit()
print(f"elo {a.elo}: pawn scored {score}/{a.games}")
json.dump({"elo": a.elo, "ckpt": a.ckpt, "games": games}, open(f"site-clip/games_{a.elo}{a.tag}.json", "w"))
