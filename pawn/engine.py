"""Batched move selection with legal-move masking, and DeepMind-protocol puzzle scoring."""

import csv

import chess
import mlx.core as mx
import numpy as np

from pawn.board import encode_fen, index_to_move, legal_mask


class Engine:
    def __init__(self, model):
        self.model = model

    def evaluate(self, boards):
        """-> (masked logits (B,4096) np, win prob for side to move (B,) np)."""
        enc = [encode_fen(b.fen()) for b in boards]
        sq = mx.array(np.stack([e[0] for e in enc]).astype(np.int32))
        meta = mx.array(np.array([[e[1], e[2]] for e in enc], np.int32))
        logits, v = self.model(sq, meta)
        logits = np.array(logits)
        mask = np.stack([legal_mask(b) for b in boards])
        logits[~mask] = -np.inf
        return logits, np.array(mx.sigmoid(v))

    def best_moves(self, boards):
        logits, _ = self.evaluate(boards)
        return [index_to_move(b, int(i)) for b, i in zip(boards, logits.argmax(1))]


def load_puzzles(path="data/puzzles.csv"):
    with open(path) as f:
        return [(r["FEN"], r["Moves"].split(), int(r["Rating"])) for r in csv.DictReader(f)]


def puzzle_accuracy(engine, puzzles=None, batch=1024, by_rating=False, return_solved=False):
    puzzles = puzzles or load_puzzles()
    solved = puzzle_results(engine, puzzles, batch)
    acc = solved.mean()
    if not by_rating:
        return (acc, solved) if return_solved else acc
    ratings = np.array([p[2] for p in puzzles])
    buckets = {}
    for lo in range(400, 2800, 400):
        sel = (ratings >= lo) & (ratings < lo + 400)
        if sel.any():
            buckets[f"{lo}-{lo + 399}"] = solved[sel].mean()
    return (acc, buckets, solved) if return_solved else (acc, buckets)


def puzzle_results(engine, puzzles, batch=1024):
    """-> bool array, one entry per puzzle: solved under DeepMind's protocol."""
    solved = np.zeros(len(puzzles), bool)
    boards = []
    for fen, moves, _ in puzzles:
        b = chess.Board(fen)
        b.push_uci(moves[0])
        boards.append(b)
    active = list(range(len(puzzles)))
    ply = 1
    while active:
        nxt = []
        for s in range(0, len(active), batch):
            ids = active[s : s + batch]
            for i, m in zip(ids, engine.best_moves([boards[i] for i in ids])):
                b, line = boards[i], puzzles[i][1]
                b.push(m)
                if b.is_checkmate():
                    solved[i] = True
                elif m.uci() == line[ply]:
                    if ply + 1 >= len(line):
                        solved[i] = True
                    else:
                        b.push_uci(line[ply + 1])
                        nxt.append(i)
        active = nxt
        ply += 2
    return solved
