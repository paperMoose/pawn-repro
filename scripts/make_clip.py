"""Render a portrait (1080x1350) social clip from the tour with its narration muxed in.

Needs lab.py serving http://localhost:8800. Run:
  uv run --with playwright==1.63.0 python scripts/make_clip.py [--scale 1.5] [--only what-01,gab-02]

Each segment seeks the paused tour frame by frame (30fps) and pipes screenshots to ffmpeg,
so the result is deterministic and full quality. Output: site-clip/pawn-clip.mp4
"""
import argparse
import json
import subprocess
from pathlib import Path

from playwright.sync_api import sync_playwright

ROOT = Path(__file__).resolve().parent.parent
AUDIO = ROOT / "static" / "tour-audio"
OUT = ROOT / "site-clip"
URL = "http://localhost:8800/tour"
FFMPEG = "/opt/homebrew/bin/ffmpeg"
W, H, FPS = 1080, 1350, 30
BREATH = 0.35
END_SECS = 4.0
CUT = ["what-01", "what-03", "what-04", "what-05", "embed-03",
       "listen-04", "listen-11", "gab-02", "gab-06", "found-06"]

# recording-friendly chrome: no control bar, notes, start overlay or tooltips; captions sit near the bottom.
# At 720px CSS width the page's narrow-screen rules hide the colour key and shrink captions: undo both.
# .key .bar shares the control bar's class, so pin it back inside the key.
CSS = """
:root { --bar-h: 0px !important; }
#bar, #narrNote, #start, #tip, .tip, .q, .tx, .top a { display: none !important; }
.cc { bottom: 60px !important; }
.cc span { font-size: 22px !important; }
.key { display: block !important; }
.key .bar { position: static !important; height: 8px !important; }
*, *::before, *::after { transition: none !important; }
"""

END_CARD = """<!DOCTYPE html><html><head><meta charset="utf-8">
<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500&family=Newsreader:opsz,wght@6..72,400;6..72,500&display=swap" rel="stylesheet">
<style>
html, body { margin: 0; height: 100%; }
body { background: radial-gradient(120% 90% at 50% 38%, #2b3a36 0%, #22302c 45%, #121a18 100%); color: #e9ece6;
  display: grid; place-items: center; text-align: center; }
.in { padding: 0 8%; text-wrap: balance; }
h1 { font: 500 42px/1.18 "Newsreader", Georgia, serif; letter-spacing: -0.015em; margin: 0 0 28px; }
p { font: 400 25px/1.4 "Newsreader", Georgia, serif; color: #a7b3ae; margin: 0; }
.rule { width: 64px; height: 2px; background: #c9a46a; margin: 0 auto 36px; }
</style></head><body><div class="in"><div class="rule"></div>
<h1>Pawn: a 1M-parameter chess model by Deven Joshi (@d3xvn)</h1>
<p>Rebuilt and explained on a Mac with MLX</p></div></body></html>"""

RAF2 = "() => new Promise(r => requestAnimationFrame(() => requestAnimationFrame(r)))"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--scale", type=float, default=1.5, help="deviceScaleFactor; viewport is 1080x1350 divided by it (1.5 = 720x900 CSS px, bigger text for phones)")
    ap.add_argument("--only", default="", help="comma-separated keys to render (test runs)")
    ap.add_argument("--out", default=str(OUT / "pawn-clip.mp4"))
    args = ap.parse_args()
    keys = args.only.split(",") if args.only else CUT
    OUT.mkdir(exist_ok=True)

    manifest = {l["file"]: l for l in json.loads((AUDIO / "manifest.json").read_text())["lines"]}

    with sync_playwright() as p:
        # full chromium (new headless) on Metal: ~0.2s a frame; the default headless shell falls back to SwiftShader at ~3s
        browser = p.chromium.launch(channel="chromium", args=["--use-angle=metal", "--enable-gpu", "--ignore-gpu-blocklist"])
        vw, vh = round(W / args.scale), round(H / args.scale)
        page = browser.new_page(viewport={"width": vw, "height": vh}, device_scale_factor=args.scale)
        page.goto(URL, wait_until="networkidle")
        page.wait_for_function("window.__tour && !document.getElementById('loading')", timeout=120000)
        page.add_style_tag(content=CSS)
        page.evaluate("() => { window.__tour.pause(); window.__tour.store.narr = false; dispatchEvent(new Event('resize')); }")
        page.evaluate("document.fonts.ready.then(() => 0)")
        page.evaluate(RAF2)

        lines = page.evaluate("() => window.__tour.LINES.map(l => ({t: l.t, text: l.text, file: l.audio && l.audio.file}))")
        by_file = {l["file"]: l for l in lines if l["file"]}

        segs = []
        for k in keys:
            ln = by_file[f"{k}.mp3"]
            n = round((manifest[f"{k}.mp3"]["duration"] + BREATH) * FPS)
            segs.append({"key": k, "t": ln["t"], "frames": n})
        end_frames = round(END_SECS * FPS)

        # audio: each mp3 padded to its segment length, then silence under the end card
        cmd = [FFMPEG, "-y", "-loglevel", "error", "-f", "image2pipe", "-framerate", str(FPS), "-c:v", "png", "-i", "-"]
        for s in segs:
            cmd += ["-i", str(AUDIO / f"{s['key']}.mp3")]
        parts = []
        for i, s in enumerate(segs):
            parts.append(f"[{i + 1}:a]aresample=44100,aformat=channel_layouts=stereo,apad=whole_dur={s['frames'] / FPS:.4f},atrim=0:{s['frames'] / FPS:.4f}[a{i}]")
        parts.append(f"anullsrc=r=44100:cl=stereo,atrim=0:{end_frames / FPS:.4f}[aend]")
        parts.append("".join(f"[a{i}]" for i in range(len(segs))) + f"[aend]concat=n={len(segs) + 1}:v=0:a=1[aout]")
        cmd += ["-filter_complex", ";".join(parts), "-map", "0:v", "-map", "[aout]",
                "-c:v", "libx264", "-preset", "slow", "-crf", "18", "-pix_fmt", "yuv420p", "-r", str(FPS),
                "-c:a", "aac", "-b:a", "192k", "-movflags", "+faststart", args.out]
        ff = subprocess.Popen(cmd, stdin=subprocess.PIPE)

        for s in segs:
            print(f"{s['key']}: t={s['t']:.2f} frames={s['frames']}", flush=True)
            for f in range(s["frames"]):
                page.evaluate(f"window.__tour.seek({s['t'] + f / FPS})")
                page.evaluate(RAF2)
                ff.stdin.write(page.screenshot(type="png"))

        page.set_content(END_CARD, wait_until="networkidle")
        page.evaluate("document.fonts.ready.then(() => 0)")
        card = page.screenshot(type="png")
        for _ in range(end_frames):
            ff.stdin.write(card)

        ff.stdin.close()
        ff.wait()
        browser.close()
    total = sum(s["frames"] for s in segs) + end_frames
    print(f"wrote {args.out}: {total} frames, {total / FPS:.2f}s")


if __name__ == "__main__":
    main()
