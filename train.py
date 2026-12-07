"""Train Pawn on prepared shards.

  uv run train.py --name pawn1m_2m --data data/shards_2m
"""

import argparse
import glob
import json
import os
import time
from functools import partial

import mlx.core as mx
import mlx.nn as nn
import mlx.optimizers as optim
import numpy as np

from pawn.engine import Engine, load_puzzles, puzzle_accuracy
from pawn.model import Config, Pawn, num_params, save

FIELDS = ("sq", "meta", "moves", "weights", "value")


def load_shards(paths):
    parts = [np.load(p) for p in paths]
    return {k: np.concatenate([p[k] for p in parts]) for k in FIELDS}


def to_mx(d, idx):
    return (
        mx.array(d["sq"][idx].astype(np.int32)),
        mx.array(d["meta"][idx].astype(np.int32)),
        mx.array(d["moves"][idx].astype(np.int32)),
        mx.array(d["weights"][idx].astype(np.float32)),
        mx.array(d["value"][idx].astype(np.float32)),
    )


def loss_fn(model, sq, meta, moves, weights, value):
    logits, v = model(sq, meta)
    logp = logits - mx.logsumexp(logits, axis=-1, keepdims=True)
    move_loss = -(mx.take_along_axis(logp, moves, axis=-1) * weights).sum(-1).mean()
    value_loss = nn.losses.binary_cross_entropy(v, value, with_logits=True, reduction="mean")
    return move_loss + 0.5 * value_loss, (move_loss, value_loss, logits)


def schedule(peak, total, decay_frac=0.25):
    warmup = min(500, max(1, total // 10))  # short lab runs would otherwise be all warmup
    decay_start = total * (1 - decay_frac)

    def lr(step):
        step = step.astype(mx.float32)
        w = mx.minimum(1.0, (step + 1) / warmup)
        d = mx.clip((total - step) / (total - decay_start), 0.0, 1.0)
        return peak * w * d

    return lr


def is_muon(path, w, gab_opt="muon"):
    if gab_opt == "adam" and ".gab." in path:
        return False
    return path.startswith("blocks") and w.ndim == 2 and "norm" not in path and "static_mix" not in path


def validate(model, val, batch=4096):
    n = len(val["value"])
    tot = {"move_loss": 0.0, "value_loss": 0.0, "top1": 0.0}
    for s in range(0, n, batch):
        idx = np.arange(s, min(s + batch, n))
        sq, meta, moves, weights, value = to_mx(val, idx)
        _, (ml, vl, logits) = loss_fn(model, sq, meta, moves, weights, value)
        top1 = (logits.argmax(-1) == moves[:, 0]).sum()
        tot["move_loss"] += ml.item() * len(idx)
        tot["value_loss"] += vl.item() * len(idx)
        tot["top1"] += top1.item()
    return {k: v / n for k, v in tot.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True)
    ap.add_argument("--data", default="data/shards")
    ap.add_argument("--batch", type=int, default=1024)
    ap.add_argument("--limit", type=int, default=0, help="max training positions (0 = all)")
    ap.add_argument("--muon-lr", type=float, default=0.02)
    ap.add_argument("--adam-lr", type=float, default=3e-3)
    ap.add_argument("--eval-every", type=int, default=20000)
    ap.add_argument("--puzzles-every", type=int, default=50000)
    ap.add_argument("--config", default="{}", help="JSON overrides for model Config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--log-every", type=int, default=500)
    ap.add_argument("--gab-opt", choices=["muon", "adam"], default="muon", help="optimizer for GAB weights")
    args = ap.parse_args()

    mx.random.seed(args.seed)
    rng = np.random.default_rng(args.seed)
    out = os.path.join("runs", args.name)
    os.makedirs(out, exist_ok=True)
    log = open(os.path.join(out, "log.jsonl"), "a")

    def emit(rec):
        print(json.dumps(rec), flush=True)
        log.write(json.dumps(rec) + "\n")
        log.flush()

    train = load_shards(sorted(glob.glob(os.path.join(args.data, "train_*.npz"))))
    val = load_shards([os.path.join(args.data, "val.npz")])
    n = len(train["value"]) if not args.limit else min(args.limit, len(train["value"]))
    steps = n // args.batch
    perm = rng.permutation(len(train["value"]))[: steps * args.batch]
    puzzles = load_puzzles()

    model = Pawn(Config(**json.loads(args.config)))
    mx.eval(model.parameters())
    emit({"event": "start", "params": num_params(model), "positions": n, "steps": steps, "args": vars(args)})

    opt = optim.MultiOptimizer(
        [
            optim.Muon(learning_rate=schedule(args.muon_lr, steps), weight_decay=0.0),
            optim.AdamW(learning_rate=schedule(args.adam_lr, steps)),
        ],
        [lambda path, w: is_muon(path, w, args.gab_opt)],
    )
    loss_and_grad = nn.value_and_grad(model, loss_fn)
    state = [model.state, opt.state]

    @partial(mx.compile, inputs=state, outputs=state)
    def step(sq, meta, moves, weights, value):
        (loss, (ml, vl, _)), grads = loss_and_grad(model, sq, meta, moves, weights, value)
        opt.update(model, grads)
        return loss, ml, vl

    t0, seen, run_ml = time.time(), 0, None
    for i in range(steps):
        batch = to_mx(train, perm[i * args.batch : (i + 1) * args.batch])
        loss, ml, vl = step(*batch)
        mx.eval(state, loss)
        seen += args.batch
        run_ml = ml.item() if run_ml is None else 0.99 * run_ml + 0.01 * ml.item()
        last = i == steps - 1
        if (i + 1) % args.log_every == 0 or last:
            emit({"step": i + 1, "positions": seen, "move_loss": round(run_ml, 4),
                  "pos_per_s": round(seen / (time.time() - t0))})
        if (i + 1) % args.eval_every == 0 or last:
            emit({"step": i + 1, "val": validate(model, val)})
            save(model, os.path.join(out, "latest"))
        if (i + 1) % args.puzzles_every == 0 or last:
            if last:
                acc, buckets, solved = puzzle_accuracy(Engine(model), puzzles, by_rating=True, return_solved=True)
                np.save(os.path.join(out, "puzzles_solved.npy"), solved)
                emit({"step": i + 1, "puzzles": {"all": acc, **buckets}})
            else:
                emit({"step": i + 1, "puzzles": puzzle_accuracy(Engine(model), puzzles)})
    save(model, os.path.join(out, "final"))
    emit({"event": "done", "hours": round((time.time() - t0) / 3600, 2)})


if __name__ == "__main__":
    main()
