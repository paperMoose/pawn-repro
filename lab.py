"""Pawn lab: a course you run yourself.   uv run lab.py  ->  http://localhost:8800

Missions walk through one idea each: idea -> guess -> run -> reveal -> explain.
The X-ray looks inside any trained run on any puzzle.
"""

import functools
import glob
import json
import math
import os
import random
import subprocess
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np

from pawn.board import encode_fen, index_to_move, legal_mask
from pawn.engine import Engine, load_puzzles, puzzle_results
from pawn.model import lin
from pawn.model import load as load_model

ROOT = os.path.dirname(os.path.abspath(__file__))
LAB = os.path.join(ROOT, "lab")
EXPS = os.path.join(LAB, "experiments.json")
PROGRESS = os.path.join(LAB, "progress.json")
POSITIONS = 1_024_000

KNOBS = {
    "baseline": {"label": "Baseline", "options": [{"label": "Baseline"}]},
    "gab": {"label": "GAB", "options": [{"label": "GAB off", "config": {"gab": False}}]},
    "lr": {"label": "Step size", "options": [
        {"label": "Step size 10x smaller", "args": ["--muon-lr", "0.002", "--adam-lr", "0.0003"]},
        {"label": "Step size 10x bigger", "args": ["--muon-lr", "0.2", "--adam-lr", "0.03"]}]},
    "shape": {"label": "Shape", "options": [
        {"label": "128 wide, 5 deep", "config": {"width": 128, "layers": 5, "mlp": 248}},
        {"label": "64 wide, 16 deep", "config": {"width": 64, "layers": 16, "mlp": 144}}]},
    "data": {"label": "Data", "options": [
        {"label": "Half the data (512K)", "positions": 512_000},
        {"label": "Double the data (2M)", "positions": 2_048_000}]},
}

lock = threading.Lock()          # guards experiments.json, queue, process
_mlx = ThreadPoolExecutor(max_workers=1)   # MLX arrays are tied to the thread that made them: do all model work on one thread


def on_mlx(fn):
    @functools.wraps(fn)
    def run(*a, **k):
        return _mlx.submit(fn, *a, **k).result()
    return run
queue = []                       # experiment ids waiting to run
current = {"id": None, "proc": None}


# ---------- storage ----------

def read_json(path, default):
    if not os.path.exists(path):
        return default
    with open(path) as f:
        return json.load(f)


def write_json(path, obj):
    os.makedirs(LAB, exist_ok=True)
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=1)
    os.replace(tmp, path)


def clean(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: clean(v) for k, v in x.items()}
    if isinstance(x, list):
        return [clean(v) for v in x]
    if isinstance(x, (np.floating, np.integer)):
        return clean(x.item())
    return x


# ---------- runs ----------

def read_log(run):
    path = os.path.join(ROOT, "runs", run, "log.jsonl")
    out = {"curve": [], "positions": 0, "total": None, "val": None, "puzzles": None,
           "puzzle_curve": [], "done": False, "pos_per_s": None}
    if not os.path.exists(path):
        return out
    with open(path) as f:
        for line in f:
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            if r.get("event") == "start":
                out["total"] = r.get("positions")
                out["curve"], out["puzzle_curve"], out["done"] = [], [], False  # a restarted run
            if "move_loss" in r and "positions" in r:
                out["curve"].append([r["positions"], r["move_loss"]])
                out["positions"] = r["positions"]
                out["pos_per_s"] = r.get("pos_per_s")
            if "val" in r:
                out["val"] = r["val"]
            if "puzzles" in r:
                p = r["puzzles"]
                out["puzzles"] = p
                out["puzzle_curve"].append([r["step"], p["all"] if isinstance(p, dict) else p])
            if r.get("event") == "done":
                out["done"] = True
    return out


def puzzle_score(log):
    p = log["puzzles"]
    if p is None:
        return None
    return p["all"] if isinstance(p, dict) else p


def list_runs():
    """Every trained model on disk, lab or not."""
    out = []
    for d in sorted(glob.glob(os.path.join(ROOT, "runs", "*"))):
        name = os.path.basename(d)
        ckpt = "final" if os.path.exists(os.path.join(d, "final", "weights.safetensors")) else (
            "latest" if os.path.exists(os.path.join(d, "latest", "weights.safetensors")) else None)
        if not ckpt or name.startswith("t_"):
            continue
        log = read_log(name)
        out.append({"name": name, "ckpt": ckpt, "puzzles": puzzle_score(log), "done": log["done"],
                    "has_solved": os.path.exists(os.path.join(d, "puzzles_solved.npy"))})
    return out


def full_run_active():
    return subprocess.run(["pgrep", "-f", "train.py --name pawn1m_180m"], capture_output=True).returncode == 0


def full_run_status():
    log = read_log("pawn1m_180m")
    pipeline_log = os.path.join(ROOT, "full_run.log")
    stage = "waiting"
    if os.path.exists(pipeline_log):
        txt = open(pipeline_log).read()
        if "prep complete" in txt:
            stage = "training"
        elif "download complete" in txt:
            stage = "prep"
        else:
            stage = "download"
    if log["done"]:
        stage = "done"
    dl = os.path.join(ROOT, "data", "lichess_db_eval.jsonl.zst")
    return {"stage": stage, "active": full_run_active(),
            "download_bytes": os.path.getsize(dl) if os.path.exists(dl) else 0,
            "download_total": 22553228074, "log": log}


# ---------- experiment queue ----------

def start(exp):
    os.makedirs(os.path.join(ROOT, "runs", exp["run"]), exist_ok=True)
    logf = open(os.path.join(ROOT, "runs", exp["run"], "stdout.log"), "w")
    current["proc"] = subprocess.Popen(exp["cmd"], cwd=ROOT, stdout=logf, stderr=subprocess.STDOUT)
    current["id"] = exp["id"]


def scheduler():
    while True:
        with lock:
            if current["proc"] is not None and current["proc"].poll() is not None:
                current["id"], current["proc"] = None, None
            if current["id"] is None and queue:
                eid = queue.pop(0)
                exp = next((e for e in read_json(EXPS, []) if e["id"] == eid), None)
                if exp:
                    start(exp)
        time.sleep(1)


def enqueue(items):
    with lock:
        exps = read_json(EXPS, [])
        ids = []
        for it in items:
            knob = KNOBS[it["knob"]]
            opt = knob["options"][int(it.get("option", 0))]
            eid = max([e["id"] for e in exps], default=0) + 1
            seed = random.randint(1, 10_000)
            positions = opt.get("positions", POSITIONS)
            run = f"lab_{eid:03d}"
            cmd = ["uv", "run", "train.py", "--name", run, "--data", "data/shards_2m",
                   "--limit", str(positions), "--seed", str(seed), "--log-every", "25",
                   "--eval-every", "10000000", "--puzzles-every", "10000000",
                   "--config", json.dumps(opt.get("config", {})), *opt.get("args", [])]
            exps.append({"id": eid, "created": time.strftime("%Y-%m-%d %H:%M"), "mission": it.get("mission"),
                         "knob": it["knob"], "option": int(it.get("option", 0)), "change": opt["label"],
                         "guess": it.get("guess"), "prediction": it.get("because", ""), "notes": "",
                         "seed": seed, "positions": positions, "run": run, "cmd": cmd})
            queue.append(eid)
            ids.append(eid)
        write_json(EXPS, exps)
    return {"ids": ids}


def experiments():
    exps = read_json(EXPS, [])
    for e in exps:
        log = read_log(e["run"])
        e["log"] = log
        e["puzzles"] = puzzle_score(log)
        if log["done"]:
            e["status"] = "done"
        elif e["id"] == current["id"]:
            e["status"] = "running"
        elif e["id"] in queue:
            e["status"] = "queued"
        else:
            e["status"] = "stopped"
        e.pop("cmd", None)
    return exps


# ---------- inspection ----------

_models, _puzzles, _solved = {}, None, {}


def model_for(run):
    r = next((x for x in list_runs() if x["name"] == run), None)
    if r is None:
        raise KeyError(run)
    key = f"{run}/{r['ckpt']}"
    path = os.path.join(ROOT, "runs", run, r["ckpt"])
    mtime = os.path.getmtime(os.path.join(path, "weights.safetensors"))
    if key not in _models or _models[key][1] != mtime:
        _models[key] = (load_model(path), mtime)
    return _models[key][0]


def puzzles():
    global _puzzles
    if _puzzles is None:
        out = []
        for i, (fen, moves, rating) in enumerate(load_puzzles(os.path.join(ROOT, "data", "puzzles.csv"))):
            b = chess.Board(fen)
            b.push_uci(moves[0])
            out.append({"i": i, "fen": b.fen(), "rating": rating, "line": moves[1:],
                        "before": fen, "setup": moves[0]})
        _puzzles = out
    return _puzzles


def solved_for(run):
    path = os.path.join(ROOT, "runs", run, "puzzles_solved.npy")
    if os.path.exists(path):
        return np.load(path)
    return None


def backfill_solved():
    """Older runs predate per-puzzle results; score them once in the background."""
    for r in list_runs():
        if r["done"] and not r["has_solved"]:
            score_run(r["name"])


@on_mlx
def score_run(name):
    eng = Engine(model_for(name))
    raw = [(p["before"], [p["setup"], *p["line"]], p["rating"]) for p in puzzles()]
    np.save(os.path.join(ROOT, "runs", name, "puzzles_solved.npy"), puzzle_results(eng, raw))


def to_board_frame(mat, black):
    """Model-frame 64x64 matrix -> board-frame (the model sees Black's board flipped)."""
    if not black:
        return mat
    perm = np.arange(64) ^ 56
    return mat[np.ix_(perm, perm)]


@on_mlx
def xray(run, fen):
    board = chess.Board(fen)
    black = board.turn == chess.BLACK
    model = model_for(run)
    sq, c, ep = encode_fen(fen)
    sq_mx = mx.array(sq[None].astype(np.int32))
    meta = mx.array(np.array([[c, ep]], np.int32))
    logits, v = model(sq_mx, meta)
    rec = []
    model(sq_mx, meta, rec)
    logits = np.array(logits[0])
    win = float(mx.sigmoid(v)[0].item())
    attn = [np.array(r["attn"][0]).mean(0) for r in rec]
    gab = [None if r["gab"] is None else np.array(r["gab"][0]).mean(0) for r in rec]
    mask = legal_mask(board)
    logits[~mask] = -np.inf
    p = np.exp(logits - logits.max())
    p /= p.sum()
    top = np.argsort(-p)[:8]
    moves = []
    for idx in top:
        if p[idx] < 0.005 and moves:
            break
        m = index_to_move(board, int(idx))
        moves.append({"uci": m.uci(), "san": board.san(m), "from": m.from_square, "to": m.to_square,
                      "p": round(float(p[idx]), 4)})
    rnd = lambda a: np.round(a, 4).tolist()
    return {"fen": fen, "black": black, "moves": moves, "win": round(win, 4),
            "model_view": [int(x) for x in sq], "castle": int(c), "ep": int(ep),
            "attn": [rnd(to_board_frame(a, black)) for a in attn],
            "gab": [None if g is None else rnd(to_board_frame(g, black)) for g in gab]}


@on_mlx
def templates(run):
    m = model_for(run)
    if m.templates is None:
        return {"templates": None}
    t = np.array(m.templates)
    return {"templates": np.round(t, 3).tolist()}


@on_mlx
def mix_weights(run, fen):
    """How much each template each layer uses on this position (averaged over heads)."""
    m = model_for(run)
    if m.templates is None:
        return {"mix": None}
    sq, c, ep = encode_fen(fen)
    x = m.piece_embed(mx.array(sq[None].astype(np.int32))) + m.pos_embed.weight
    x = x + (m.castle_embed(mx.array([c])) + m.ep_embed(mx.array([ep])))[:, None, :]
    x = x.astype(mx.bfloat16)
    out = []
    for b in m.blocks:
        h = b.norm1(x)
        g = b.gab
        z = lin(g.squeeze, h).reshape(1, -1)
        z = nn.silu(lin(g.hidden, z))
        w = lin(g.mix, z).reshape(g.heads, g.t).astype(mx.float32).mean(0)
        out.append(np.round(np.array(w), 3).tolist())
        x = b(x, m.templates)
    return {"mix": out}


def puzzle_list(run, compare, band, filt, limit=60):
    ps = puzzles()
    a = solved_for(run) if run else None
    b = solved_for(compare) if compare else None
    out = []
    lo, hi = band if band else (0, 9999)
    for p in ps:
        if not (lo <= p["rating"] < hi):
            continue
        sa = None if a is None else bool(a[p["i"]])
        sb = None if b is None else bool(b[p["i"]])
        if filt == "solved" and sa is not True:
            continue
        if filt == "missed" and sa is not False:
            continue
        if filt == "only_a" and not (sa is True and sb is False):
            continue
        if filt == "only_b" and not (sa is False and sb is True):
            continue
        out.append({**p, "a": sa, "b": sb})
    total = len(out)
    random.Random(hash((run, compare, filt, lo))).shuffle(out)
    return {"total": total, "puzzles": out[:limit]}


# ---------- http ----------

def state():
    with lock:
        return clean({
            "experiments": experiments(),
            "running": current["id"],
            "queue": list(queue),
            "progress": read_json(PROGRESS, {}),
            "runs": list_runs(),
            "full": full_run_status(),
            "knobs": KNOBS,
            "default_positions": POSITIONS,
        })


# ---------- play ----------

@on_mlx
def play(moves, side, run="pawn1m_180m"):
    """Replay the game, let the model move if it's its turn, and say what it was thinking."""
    board = chess.Board()
    for u in moves:
        m = chess.Move.from_uci(u)
        if m not in board.legal_moves:
            raise KeyError(f"illegal move {u}")
        board.push(m)
    thinking = None
    model_color = chess.WHITE if side == "black" else chess.BLACK
    if not board.is_game_over(claim_draw=True) and board.turn == model_color:
        logits, win = Engine(model_for(run)).evaluate([board])
        logits, win = logits[0], float(win[0])
        p = np.exp(logits - logits.max())
        p /= p.sum()
        top = np.argsort(-p)[:5]
        thinking = {"win": win, "options": [
            {"san": board.san(index_to_move(board, int(i))), "p": float(p[i])} for i in top if p[i] > 0]}
        reply = index_to_move(board, int(top[0]))
        thinking["played"] = board.san(reply)
        board.push(reply)
    status = None
    if board.is_checkmate():
        status = "Checkmate. " + ("You win." if board.turn == model_color else "Pawn wins.")
    elif board.is_stalemate():
        status = "Stalemate. Draw."
    elif board.is_insufficient_material():
        status = "Draw: not enough material to mate."
    elif board.can_claim_draw():
        status = "Draw by repetition or the 50-move rule."
    replay, san = chess.Board(), []
    for m in board.move_stack:
        san.append(replay.san(m))
        replay.push(m)
    return {
        "moves": [m.uci() for m in board.move_stack],
        "san": san,
        "fen": board.fen(),
        "legal": [m.uci() for m in board.legal_moves] if not status else [],
        "check": board.is_check(),
        "status": status,
        "thinking": thinking,
        "runs": [{"name": r["name"], "puzzles": r["puzzles"]} for r in list_runs() if r["ckpt"] == "final"],
    }


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, code, body, ctype="application/json"):
        data = body if isinstance(body, bytes) else json.dumps(clean(body)).encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(data)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                with open(os.path.join(ROOT, "lab.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path.startswith("/static/"):
                path = os.path.normpath(os.path.join(ROOT, u.path.lstrip("/")))
                if not path.startswith(os.path.join(ROOT, "static") + os.sep) or not os.path.isfile(path):
                    return self.send(404, {"error": "not found"})
                ctype = {".svg": "image/svg+xml", ".png": "image/png", ".mp3": "audio/mpeg", ".json": "application/json"}.get(os.path.splitext(path)[1], "application/octet-stream")
                with open(path, "rb") as f:
                    return self.send(200, f.read(), ctype)
            if u.path == "/play":
                with open(os.path.join(ROOT, "play.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson/numbers":
                with open(os.path.join(ROOT, "lesson-numbers.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson/gab-basics":
                with open(os.path.join(ROOT, "lesson-gab-basics.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson/arch":
                with open(os.path.join(ROOT, "lesson-arch.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson-data/numbers.json":
                with open(os.path.join(ROOT, "lab", "numbers-lesson.json"), "rb") as f:
                    return self.send(200, f.read(), "application/json")
            if u.path == "/lesson/gab":
                with open(os.path.join(ROOT, "lesson-gab.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson-data/gab.json":
                with open(os.path.join(ROOT, "lab", "gab-lesson.json"), "rb") as f:
                    return self.send(200, f.read(), "application/json")
            if u.path == "/lesson-data/arch.json":
                with open(os.path.join(ROOT, "lab", "arch-lesson.json"), "rb") as f:
                    return self.send(200, f.read(), "application/json")
            if u.path == "/tour":
                with open(os.path.join(ROOT, "tour.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/lesson-data/tour.json":
                with open(os.path.join(ROOT, "lab", "tour-lesson.json"), "rb") as f:
                    return self.send(200, f.read(), "application/json")
            if u.path == "/lesson/gradient":
                with open(os.path.join(ROOT, "lesson-gradient.html"), "rb") as f:
                    return self.send(200, f.read(), "text/html; charset=utf-8")
            if u.path == "/api/state":
                return self.send(200, state())
            if u.path == "/api/xray":
                return self.send(200, xray(q["run"], q["fen"]))
            if u.path == "/api/templates":
                return self.send(200, templates(q["run"]))
            if u.path == "/api/mix":
                return self.send(200, mix_weights(q["run"], q["fen"]))
            if u.path == "/api/puzzles":
                band = tuple(int(x) for x in q["band"].split("-")) if q.get("band") else None
                return self.send(200, puzzle_list(q.get("run"), q.get("compare"), band, q.get("filter", "all")))
            self.send(404, {"error": "not found"})
        except KeyError as e:
            self.send(400, {"error": f"missing or unknown: {e}"})

    def do_POST(self):
        u = urlparse(self.path)
        body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
        if u.path == "/api/play":
            try:
                return self.send(200, play(body.get("moves", []), body.get("side", "white"), body.get("run", "pawn1m_180m")))
            except (KeyError, ValueError) as e:
                return self.send(400, {"error": str(e)})
        if u.path == "/api/enqueue":
            return self.send(200, enqueue(body["items"]))
        if u.path.startswith("/api/experiments/"):
            eid = int(u.path.rsplit("/", 1)[1])
            with lock:
                exps = read_json(EXPS, [])
                for e in exps:
                    if e["id"] == eid:
                        e["notes"] = body.get("notes", e.get("notes", ""))
                write_json(EXPS, exps)
            return self.send(200, {"ok": True})
        if u.path == "/api/progress":
            with lock:
                prog = read_json(PROGRESS, {})
                m = prog.setdefault(body["mission"], {})
                m.update(body["patch"])
                write_json(PROGRESS, prog)
            return self.send(200, prog)
        self.send(404, {"error": "not found"})


if __name__ == "__main__":
    threading.Thread(target=scheduler, daemon=True).start()
    threading.Thread(target=backfill_solved, daemon=True).start()
    print("Pawn lab on http://localhost:8800")
    ThreadingHTTPServer(("127.0.0.1", 8800), Handler).serve_forever()
