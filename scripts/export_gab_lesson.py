"""Export real GAB data from the 2M and 180M checkpoints for the GAB lesson page.

  PYTHONPATH=. uv run scripts/export_gab_lesson.py   ->  lab/gab-lesson.json
"""

import glob
import json
import os

import chess
import mlx.core as mx
import numpy as np

from pawn import model as M
from pawn.board import encode_fen

MODELS = {"2m": "runs/abl_2m/final", "180m": "runs/pawn1m_180m/final"}
POSITIONS = {
    "start": ("Starting position", chess.STARTING_FEN),
    "open": ("Open middlegame", "2r2rk1/pp3ppp/4b3/3q4/3P4/2P2N2/P1Q2PPP/R3R1K1 w - - 0 18"),
    "closed": ("Locked pawn chains", "r1bq1rk1/pp1nbppp/2n1p3/2ppP3/3P1P2/2PB1N2/PP4PP/RNBQ1RK1 w - - 0 9"),
    "endgame": ("King and pawn ending", "8/8/4k3/8/3PK3/8/8/8 w - - 0 1"),
}

rec = []
orig = M.GAB.__call__


def spy(self, x, templates):
    z = M.lin(self.squeeze, x).reshape(x.shape[0], -1)
    pre = M.lin(self.hidden, z)
    w = M.lin(self.mix, M.nn.silu(pre))
    rec.append((np.array(pre.astype(mx.float32)), np.array(w.astype(mx.float32)).reshape(x.shape[0], self.heads, self.t)))
    return orig(self, x, templates)


M.GAB.__call__ = spy


def run(model, sq, meta):
    rec.clear()
    model(mx.array(sq.astype(np.int32)), mx.array(meta.astype(np.int32)))
    return [r[0] for r in rec], [r[1] for r in rec]


def relations():
    r = {k: np.zeros((64, 64)) for k in ("same file", "same rank", "diagonal", "knight jump", "next door", "same square")}
    for a in range(64):
        for b in range(64):
            fa, ra, fb, rb = a % 8, a // 8, b % 8, b // 8
            df, dr = abs(fa - fb), abs(ra - rb)
            r["same square"][a, b] = a == b
            if a == b:
                continue
            r["same file"][a, b] = df == 0
            r["same rank"][a, b] = dr == 0
            r["diagonal"][a, b] = df == dr
            r["knight jump"][a, b] = {df, dr} == {1, 2}
            r["next door"][a, b] = max(df, dr) == 1
    return r


REL = relations()


def label(t):
    best, score = None, 0.0
    for name, m in REL.items():
        c = np.corrcoef(t.ravel(), m.ravel())[0, 1]
        if abs(c) > abs(score):
            best, score = name, c
    if abs(score) < 0.25:
        return {"name": None, "corr": round(float(score), 2)}
    return {"name": best, "corr": round(float(score), 2)}


val = np.load("data/shards/val.npz")
vsq, vmeta = val["sq"][:8192], val["meta"][:8192]
pos_enc = [encode_fen(fen) for _, fen in POSITIONS.values()]
psq = np.stack([e[0] for e in pos_enc])
pmeta = np.array([[e[1], e[2]] for e in pos_enc])

out = {"positions": {k: {"name": n, "fen": f} for k, (n, f) in POSITIONS.items()}, "models": {}}
for key, path in MODELS.items():
    model = M.load(path)
    T = np.array(model.templates.astype(mx.float32))
    pres, ws = [], []
    for s in range(0, len(vsq), 4096):
        p, w = run(model, vsq[s : s + 4096], vmeta[s : s + 4096])
        pres.append(p)
        ws.append(w)
    pre = [np.concatenate([b[l] for b in pres]) for l in range(len(model.blocks))]
    wv = [np.concatenate([b[l] for b in ws]) for l in range(len(model.blocks))]
    _, pw = run(model, psq, pmeta)
    out["models"][key] = {
        "templates": np.round(T, 3).tolist(),
        "labels": [label(T[i]) for i in range(len(T))],
        "mean_mix": [np.round(w.mean(0), 3).tolist() for w in wv],
        "mix": {k: [np.round(pw[l][i], 3).tolist() for l in range(len(pw))] for i, k in enumerate(POSITIONS)},
        "units_on": [int((p > -3).any(0).sum()) for p in pre],
        "variation": [round(float((w.std(0)).mean()), 4) for w in wv],
    }

# GAB health over the 180M run, from the saved checkpoints
timeline = []
for path in sorted(glob.glob("runs/pawn1m_180m/history/step_*")):
    step = int(path.rsplit("_", 1)[1])
    if step == 0:
        continue  # mislabelled copy
    model = M.load(path)
    pre, w = run(model, vsq[:4096], vmeta[:4096])
    timeline.append({"positions": step * 1024, "units_on": [int((p > -3).any(0).sum()) for p in pre],
                     "variation": [round(float(x.std(0).mean()), 4) for x in w]})
model = M.load(MODELS["180m"])
pre, w = run(model, vsq[:4096], vmeta[:4096])
timeline.append({"positions": 179998309, "units_on": [int((p > -3).any(0).sum()) for p in pre],
                 "variation": [round(float(x.std(0).mean()), 4) for x in w]})
out["timeline"] = timeline

# the layer/head whose recipe changes shape most between the four positions in the 2M model
# (cosine distance, so one position's extra-strong recipe doesn't dominate): the clearest demo
m2 = out["models"]["2m"]


def shape_change(lh):
    V = np.array([m2["mix"][k][lh[0]][lh[1]] for k in POSITIONS])
    n = np.linalg.norm(V, axis=1)
    if (n < 1e-6).any():
        return -1.0
    U = V / n[:, None]
    return 1 - (U @ U.T)[np.triu_indices(len(V), 1)].mean()


best = max(((l, h) for l in range(8) for h in range(4)), key=shape_change)
out["showcase"] = {"layer": best[0], "head": best[1]}
out["freeze"] = json.load(open("runs/exp_freeze_gab.json"))

os.makedirs("lab", exist_ok=True)
with open("lab/gab-lesson.json", "w") as f:
    json.dump(out, f, separators=(",", ":"))
print("showcase", best, "| labels 180m:", [l["name"] for l in out["models"]["180m"]["labels"]])
print("labels 2m:", [l["name"] for l in m2["labels"]])
print("timeline", [(t["positions"] // 1_000_000, sum(t["units_on"])) for t in timeline])
print(os.path.getsize("lab/gab-lesson.json") // 1024, "KB")
