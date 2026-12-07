"""Stream the Lichess eval dump (jsonl on stdin) into training shards.

  zstd -dc data/lichess_db_eval.jsonl.zst | uv run prep.py --limit 180000000

Each position becomes: 64 square ids, castling idx, ep idx, up to 5 candidate
moves with soft weights (softmax of win prob / T), and the best line's win prob.
Positions from the puzzle set are dropped. The first --val positions go to a
validation shard.
"""

import argparse
import csv
import os
import sys
from multiprocessing import Pool

import chess
import numpy as np
import orjson

from pawn.board import encode_fen, move_index, win_prob

K = 5
TEMP = 0.02
SHARD = 1_000_000


def puzzle_keys(path):
    keys = set()
    with open(path) as f:
        for row in csv.DictReader(f):
            b = chess.Board(row["FEN"])
            keys.add(key(b.fen()))
            for m in row["Moves"].split():
                b.push_uci(m)
                keys.add(key(b.fen()))
    return keys


def key(fen):
    # placement, side, castling. EP conventions differ between sources, so ignore it.
    return " ".join(fen.split()[:3])


def parse(lines):
    n = len(lines)
    sq = np.zeros((n, 64), np.uint8)
    meta = np.zeros((n, 2), np.uint8)
    moves = np.zeros((n, K), np.uint16)
    weights = np.zeros((n, K), np.float16)
    value = np.zeros(n, np.float16)
    keys = []
    j = 0
    for line in lines:
        d = orjson.loads(line)
        fen = d["fen"]
        ev = max(d["evals"], key=lambda e: (len(e["pvs"]), e["depth"]))
        black = fen.split()[1] == "b"
        mv, wp = [], []
        for pv in ev["pvs"][:K]:
            if not pv.get("line"):
                continue
            m = pv["line"].split()[0]
            idx = move_index(m, black)
            if idx in mv:
                continue
            p = win_prob(pv.get("cp"), pv.get("mate"))
            mv.append(idx)
            wp.append(1 - p if black else p)
        if not mv:
            continue
        wp = np.array(wp)
        w = np.exp((wp - wp.max()) / TEMP)
        w /= w.sum()
        sq[j], meta[j, 0], meta[j, 1] = encode_fen(fen)
        moves[j, : len(mv)] = mv
        weights[j, : len(mv)] = w
        value[j] = wp.max()
        keys.append(key(fen))
        j += 1
    return sq[:j], meta[:j], moves[:j], weights[:j], value[:j], keys


def chunks(stream, size):
    buf = []
    for line in stream:
        buf.append(line)
        if len(buf) == size:
            yield buf
            buf = []
    if buf:
        yield buf


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/shards")
    ap.add_argument("--limit", type=int, default=180_000_000)
    ap.add_argument("--val", type=int, default=120_000)
    ap.add_argument("--puzzles", default="data/puzzles.csv")
    ap.add_argument("--workers", type=int, default=12)
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    banned = puzzle_keys(args.puzzles)
    print(f"{len(banned)} puzzle positions banned", file=sys.stderr)

    parts, count, shard_i, dropped, total = [], 0, 0, 0, 0

    def flush(name):
        nonlocal parts, count
        cat = [np.concatenate(x) for x in zip(*parts)]
        np.savez(os.path.join(args.out, name), sq=cat[0], meta=cat[1],
                 moves=cat[2], weights=cat[3], value=cat[4])
        parts, count = [], 0

    val_done = False
    with Pool(args.workers) as pool:
        for sq, meta, mv, w, v, keys in pool.imap(parse, chunks(sys.stdin.buffer, 20_000)):
            keep = np.array([k not in banned for k in keys], bool)
            dropped += (~keep).sum()
            parts.append((sq[keep], meta[keep], mv[keep], w[keep], v[keep]))
            count += keep.sum()
            total += keep.sum()
            if not val_done and count >= args.val:
                flush("val.npz")
                val_done = True
            elif val_done and count >= SHARD:
                flush(f"train_{shard_i:04d}.npz")
                shard_i += 1
                print(f"{total:,} positions, {dropped} puzzle drops", file=sys.stderr, flush=True)
            if total >= args.limit + args.val:
                break
        if parts and count:
            flush(f"train_{shard_i:04d}.npz")
        print(f"done: {total:,} positions, {shard_i + 1} train shards, {dropped} dropped", file=sys.stderr, flush=True)
        # Stopping early leaves imap's feeder thread blocked on stdin, and Pool shutdown then
        # deadlocks (seen on the 180M run). Everything is written, so exit hard.
        os._exit(0)


if __name__ == "__main__":
    main()
