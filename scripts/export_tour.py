"""Export the extra real numbers the story video (/tour) needs, beyond arch.json.

  PYTHONPATH=. uv run scripts/export_tour.py   ->  lab/tour-lesson.json

One tiny forward pass of the 180M model on the arch-lesson position, on the CPU, to read
GAB's recipe in round 3. Everything else is read from files already on disk: training logs,
the freeze-test JSONs, and the GAB lesson export. Re-run it to refresh the "what's next" runs.
"""

import glob
import json
import os

import mlx.core as mx

mx.set_default_device(mx.cpu)  # the GPU is busy with experiments; this is one position

import numpy as np

from pawn import model as M
from pawn.board import encode_fen

RUN = "runs/pawn1m_180m/final"
FEN = "r1bq1rk1/pp1nbppp/2p1p3/3n2B1/2BP4/2N1PN2/PP3PPP/2RQK2R w K - 1 10"  # same as export_arch_lesson.py
LAYER, HEAD, G5 = 2, 0, 38  # round 3, listener 1, the bishop on g5
OUT = "lab/tour-lesson.json"

r3 = lambda x: round(float(x), 4)
solved = lambda p: p["all"] if isinstance(p, dict) else p  # older logs store a bare number


def recipe():
    rec = []
    orig = M.GAB.__call__

    def spy(self, x, templates):
        z = M.lin(self.squeeze, x).reshape(x.shape[0], -1)
        w = M.lin(self.mix, M.nn.silu(M.lin(self.hidden, z)))
        rec.append(np.array(w.astype(mx.float32)).reshape(x.shape[0], self.heads, self.t))
        return orig(self, x, templates)

    M.GAB.__call__ = spy
    model = M.load(RUN)
    sq, castle, ep = encode_fen(FEN)
    model(mx.array(sq[None].astype(np.int32)), mx.array(np.array([[castle, ep]], np.int32)))
    M.GAB.__call__ = orig
    T = np.array(model.templates.astype(mx.float32))
    return rec[LAYER][0, HEAD], T


def log(name):
    path = f"runs/{name}/log.jsonl"
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def status(name):
    L = log(name)
    if L is None:
        return {"name": name, "state": "queued"}
    start = next((x for x in L if x.get("event") == "start"), {})
    puz = [x for x in L if "puzzles" in x and "step" in x]
    done = any(x.get("event") == "done" for x in L)
    last = max((x.get("positions", 0) for x in L if "positions" in x and "step" in x), default=0)
    return {"name": name, "state": "done" if done else "running", "params": start.get("params"),
            "puzzles": solved(puz[-1]["puzzles"]) if done and puz else None,
            "progress": round(last / start["positions"], 3) if start.get("positions") else None}


def main():
    w, T = recipe()
    gab = json.load(open("lab/gab-lesson.json"))
    mean = np.array(gab["models"]["180m"]["mean_mix"][LAYER][HEAD])
    E7 = 52
    out = {
        "recipe": {
            "layer": LAYER + 1, "head": HEAD + 1,
            "w": [r3(x) for x in w], "mean_w": [r3(x) for x in mean],
            "g5e7": r3(w @ T[:, G5, E7]), "g5e7_mean": r3(mean @ T[:, G5, E7]),
            "per_map": [r3(x) for x in w * T[:, G5, E7]],
        },
        "maps_g5": np.round(T[:, G5, :], 3).tolist(),  # what each of the 16 maps says for g5 listening
        "map_labels": gab["models"]["180m"]["labels"],
    }

    # the 180M training run: move loss and puzzle score as it trained
    L = log("pawn1m_180m")
    out["train"] = {
        "loss": [[x["positions"], x["move_loss"]] for x in L if "move_loss" in x and "positions" in x and (x["step"] % 2000 == 0 or x["step"] < 2000)],
        "puzzles": [[x["step"] * 1024, solved(x["puzzles"])] for x in L if "puzzles" in x and "step" in x],
        "steps": next(x["steps"] for x in L if x.get("event") == "start"),
    }
    # lab runs 1 and 2: the same 1M positions, normal step size vs 10x smaller
    out["lr_runs"] = {k: solved([x for x in log(k) if "puzzles" in x and "step" in x][-1]["puzzles"]) for k in ("lab_001", "lab_002")}

    # findings, from the result files behind FINDINGS.md
    fz = json.load(open("runs/exp_freeze_gab.json"))
    fz20 = json.load(open("runs/exp_freeze_gab_20m.json"))
    og = json.load(open("runs/original_gab_check.json"))
    out["findings"] = {
        "repro": {"2m": [fz["runs/abl_2m/final"]["normal"]["puzzles"], 0.523], "180m": [fz["runs/pawn1m_180m/final"]["normal"]["puzzles"], 0.746]},
        "freeze_180m": {k: v["puzzles"] for k, v in fz["runs/pawn1m_180m/final"].items()},
        "units_180m": gab["models"]["180m"]["units_on"],
        # check_gab.py on the 20M pair, as tabulated in FINDINGS.md section 4
        "units_20m": {"muon": [0, 1, 1, 5, 3, 2, 1, 1], "adam": [32, 16, 27, 20, 30, 23, 27, 29]},
        "puzzles_20m": {"muon": fz20["runs/gabopt_20m_muon_s0/final"]["normal"]["puzzles"], "adam": fz20["runs/gabopt_20m_adam_s0/final"]["normal"]["puzzles"]},
        "freeze_20m": {k.split("_")[2]: {a: b["puzzles"] for a, b in v.items()} for k, v in fz20.items()},
        "original": {"units": [h["units_on"] for h in og["health"]], "puzzles": og["puzzles"], "flips": og["flips"]},
    }

    # follow-up tests: scaling, the 100M run and the sweeps, from their logs
    out["scaling"] = [status(n) for n in ("scale_0.4m", "gabopt_20m_muon_s0", "scale_2.0m", "scale_3.5m")]
    out["sweeps"] = [status(n) for n in ("sweep_lr_half", "sweep_lr_double", "sweep_templates_8", "sweep_templates_32", "sweep_gab_static", "sweep_gab_norm", "sweep_nogab")]
    out["big"] = status("pawn3.5m_100m")

    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT}: {os.path.getsize(OUT) / 1e3:.0f} KB; g5->e7 hint {out['recipe']['g5e7']} (average recipe {out['recipe']['g5e7_mean']})")


if __name__ == "__main__":
    main()
