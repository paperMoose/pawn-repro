"""Render a silent portrait clip (1080x1350) of one Pawn vs Stockfish game from scripts/play_games.py output.

Run: uv run --with playwright==1.63.0 python scripts/make_game_clip.py --games site-clip/games_2000.json --game 12
Output: site-clip/pawn-game.mp4 (or --still T to write a single PNG at time T for checking the layout).
"""
import argparse
import base64
import json
import subprocess
from pathlib import Path

import chess
from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
FFMPEG = "/opt/homebrew/bin/ffmpeg"
W, H, FPS, SCALE = 1080, 1350, 30, 1.5
RAF2 = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


def codes(b):
    return [(("w" if pc.color else "b") + pc.symbol().upper()) if (pc := b.piece_at(s)) else "" for s in range(64)]


def build(games_path, idx):
    d = json.load(open(games_path))
    g = d["games"][idx]
    b = chess.Board()
    start, plies = codes(b), []
    for p in g["plies"]:
        m = chess.Move.from_uci(p["uci"])
        before = codes(b)
        b.push(m)
        plies.append({**p, "from": m.from_square, "to": m.to_square, "before": before, "after": codes(b)})
    mate_sq = b.king(b.turn) if b.is_checkmate() else -1
    w = sum(x["pawn_points"] == 1 for x in d["games"])
    dr = sum(x["pawn_points"] == 0.5 for x in d["games"])
    ls = sum(x["pawn_points"] == 0 for x in d["games"])
    record = f"{w} wins, {dr} draws, {ls} losses in {len(d['games'])} games"
    pieces = {f.stem: "data:image/svg+xml;base64," + base64.b64encode(f.read_bytes()).decode()
              for f in (ROOT / "static" / "pieces").glob("*.svg")}
    html = (ROOT / "scripts" / "game_clip.html").read_text()
    html = (html.replace("__DATA__", json.dumps({"start": start, "plies": plies, "mate_sq": mate_sq}))
                .replace("__PIECES__", json.dumps(pieces))
                .replace("__ELO__", str(d["elo"])).replace("__RECORD__", record))
    return html


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--games", default=str(ROOT / "site-clip" / "games_2000.json"))
    ap.add_argument("--game", type=int, default=12)
    ap.add_argument("--still", type=float, default=None)
    ap.add_argument("--out", default=str(ROOT / "site-clip" / "pawn-game.mp4"))
    a = ap.parse_args()
    html = build(a.games, a.game)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="chromium", args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        page = browser.new_page(viewport={"width": round(W / SCALE * 1.0), "height": round(H / SCALE)}, device_scale_factor=SCALE)
        page.set_content(html, wait_until="networkidle")
        total = page.evaluate("window.ready")
        if a.still is not None:
            page.evaluate(f"seek({a.still})")
            page.evaluate(RAF2)
            out = ROOT / "site-clip" / f"still_{a.still}.png"
            page.screenshot(path=str(out))
            print(out)
            return
        n = round(total * FPS)
        ff = subprocess.Popen([FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "png", "-i", "-",
                               "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
                               "-movflags", "+faststart", a.out], stdin=subprocess.PIPE)
        for f in range(n):
            page.evaluate(f"seek({f / FPS})")
            page.evaluate(RAF2)
            ff.stdin.write(page.screenshot(type="png"))
        ff.stdin.close()
        ff.wait()
        browser.close()
    print(f"wrote {a.out}: {n} frames, {n / FPS:.2f}s")


if __name__ == "__main__":
    main()
