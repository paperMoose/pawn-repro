# /// script
# dependencies = ["playwright"]
# ///
"""Record the tour's narration with ElevenLabs.

The caption text is built at runtime in tour.html from the lesson data, so this script
loads the page in headless Chromium (lab.py must be running) and reads every caption
line from window.__tour. Each line becomes static/tour-audio/<chapter>-<nn>.mp3, and
static/tour-audio/manifest.json lists text, file and duration. A line is re-recorded
only when its spoken text (or the voice/model) changes.

  secret-agent exec --env ELEVENLABS_API_KEY uv run scripts/make_tour_audio.py
  uv run scripts/make_tour_audio.py --dry-run      # print the spoken text, no API calls
  ... --only 2                                     # record just the first 2 lines
"""
import argparse, glob, hashlib, json, os, re, shutil, subprocess, sys, time, urllib.error, urllib.request

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "static", "tour-audio")
VOICE_ID, VOICE_NAME = "JBFqnCBsd6RMkjVDRZzb", "George"   # premade: warm, calm storyteller
MODEL = "eleven_multilingual_v2"
FORMAT = "mp3_44100_128"
SETTINGS = {"stability": 0.55, "similarity_boost": 0.75, "style": 0.0, "use_speaker_boost": True}

# ---------------- text as it should be spoken ----------------
ONES = "zero one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen eighteen nineteen".split()
TENS = "_ _ twenty thirty forty fifty sixty seventy eighty ninety".split()


def int_words(n):
    if n < 20:
        return ONES[n]
    if n < 100:
        return TENS[n // 10] + ("-" + ONES[n % 10] if n % 10 else "")
    if n < 1000:
        return ONES[n // 100] + " hundred" + (" " + int_words(n % 100) if n % 100 else "")
    for size, name in ((10**9, "billion"), (10**6, "million"), (1000, "thousand")):
        if n >= size:
            rest = n % size
            return int_words(n // size) + " " + name + ((", " if rest >= 100 else " ") + int_words(rest) if rest else "")


def num_words(m):
    sign, whole, frac, pc = m.group(1), m.group(2).replace(",", ""), m.group(3), m.group(4)
    s = ("minus " if sign else "") + int_words(int(whole))
    if frac:
        s += " point " + " ".join(ONES[int(d)] for d in frac)
    return s + (" percent" if pc else "")


PIECE = {"K": "king", "Q": "queen", "R": "rook", "B": "bishop", "N": "knight"}
WORDS = [(r"\bREADME\b", "read-me"), (r"\bAdamW\b", "Adam W"), (r"\bMLP\b", "M L P"), (r"\bGAB\b", "gab"),
         (r"LayerNorm", "layer norm"), (r"(\d)M\b", r"\1 million")]


def speakable(t):
    t = t.replace("written Bxe7", "written as B, x, e7")
    t = re.sub(r"\b([KQRBN])x([a-h][1-8])\b", lambda m: f"{PIECE[m.group(1)]} takes {m.group(2)}", t)
    t = re.sub(r"\s*[—–]\s*", ", ", t)                         # dashes become a pause, never a word
    t = t.replace("→", " to ").replace(" + ", " plus ").replace("=", " equals ")
    t = re.sub(r"(\d)\s*×", r"\1 times", t).replace("×", " times ")
    for a, b in WORDS:
        t = re.sub(a, b, t)
    t = re.sub(r"\b([a-h])([1-8])\b", lambda m: m.group(1).upper() + " " + ONES[int(m.group(2))], t)
    t = re.sub(r"(−)?(\d{1,3}(?:,\d{3})+|\d+)(?:\.(\d+))?(%)?", num_words, t)
    t = re.sub(r"[()\[\]{}*_#/\\|<>\"]", " ", t)                 # nothing that might be read out
    t = re.sub(r"(^|[.!?]\s+)([a-z])", lambda m: m.group(1) + m.group(2).upper(), re.sub(r"\s+", " ", t).strip())
    return t


# ---------------- caption lines from the live page ----------------
def extract_lines(url):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        try:
            b = p.chromium.launch()
        except Exception:
            exe = sorted(glob.glob(os.path.expanduser("~/Library/Caches/ms-playwright/chromium-*/chrome-mac*/*.app/Contents/MacOS/*")))
            b = p.chromium.launch(executable_path=exe[-1])
        pg = b.new_page()
        pg.add_init_script("localStorage.clear()")
        pg.goto(url)
        pg.wait_for_function("window.__tour", timeout=60000)
        chs = pg.evaluate("window.__tour.CHAPTERS.map(c => ({ id: c.id, lines: c.lines.filter(l => !l.q).map(l => l.text) }))")
        b.close()
    return [{"key": f"{c['id']}-{k + 1:02d}", "chapter": c["id"], "index": k + 1, "text": t}
            for c in chs for k, t in enumerate(c["lines"])]


# ---------------- ElevenLabs ----------------
def tts(text):
    req = urllib.request.Request(
        f"https://api.elevenlabs.io/v1/text-to-speech/{VOICE_ID}?output_format={FORMAT}",
        data=json.dumps({"text": text, "model_id": MODEL, "voice_settings": SETTINGS, "seed": 7}).encode(),
        headers={"xi-api-key": os.environ["ELEVENLABS_API_KEY"], "Content-Type": "application/json", "Accept": "audio/mpeg"})
    for attempt in range(7):
        try:
            with urllib.request.urlopen(req, timeout=120) as r:
                return r.read()
        except urllib.error.HTTPError as e:
            if e.code not in (429, 500, 502, 503, 504) or attempt == 6:
                raise RuntimeError(f"ElevenLabs {e.code}: {e.read()[:300]!r}") from None
            wait = float(e.headers.get("Retry-After") or 2 ** attempt)
            print(f"  {e.code}, retrying in {wait:.0f}s", flush=True)
            time.sleep(wait)


def duration(path):
    if shutil.which("ffprobe"):
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", path], capture_output=True, text=True).stdout
        return round(float(out.strip()), 3)
    out = subprocess.run(["afinfo", path], capture_output=True, text=True).stdout
    return round(float(re.search(r"estimated duration: ([\d.]+)", out).group(1)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://localhost:8800/tour")
    ap.add_argument("--only", type=int, help="record only the first N lines")
    ap.add_argument("--dry-run", action="store_true", help="print the spoken text and exit")
    a = ap.parse_args()

    lines = extract_lines(a.url)
    for ln in lines:
        ln["tts"] = speakable(ln["text"])
        ln["hash"] = hashlib.sha256(f"{VOICE_ID}|{MODEL}|{json.dumps(SETTINGS, sort_keys=True)}|{ln['tts']}".encode()).hexdigest()[:16]
    if a.dry_run:
        for ln in lines:
            print(f"{ln['key']}: {ln['tts']}")
        print(f"{len(lines)} lines, {sum(len(l['tts']) for l in lines)} characters")
        return

    os.makedirs(OUT, exist_ok=True)
    mpath = os.path.join(OUT, "manifest.json")
    old = json.load(open(mpath)) if os.path.exists(mpath) else {"lines": []}
    cached = {l["hash"]: open(os.path.join(OUT, l["file"]), "rb").read()      # read up front: files may be renamed below
              for l in old["lines"] if os.path.exists(os.path.join(OUT, l["file"]))}
    done, made = [], 0

    def write():
        json.dump({"voice": VOICE_NAME, "voice_id": VOICE_ID, "model": MODEL, "format": FORMAT,
                   "total_seconds": round(sum(l["duration"] for l in done), 2), "lines": done},
                  open(mpath, "w"), indent=1, ensure_ascii=False)

    todo = lines[: a.only] if a.only else lines
    for i, ln in enumerate(todo):
        file = ln["key"] + ".mp3"
        path = os.path.join(OUT, file)
        data = cached.get(ln["hash"])
        if data is None:
            print(f"[{i + 1}/{len(todo)}] {ln['key']}: {ln['tts'][:70]}", flush=True)
            data = tts(ln["tts"])
            made += 1
        with open(path + ".tmp", "wb") as f:
            f.write(data)
        os.replace(path + ".tmp", path)
        done.append({**ln, "file": file, "duration": duration(path)})
        write()
    keep = {l["file"] for l in done} | {"manifest.json"}
    if not a.only:
        for f in os.listdir(OUT):
            if f not in keep:
                os.remove(os.path.join(OUT, f))
    print(f"{len(done)} lines, {made} recorded now, {sum(l['duration'] for l in done):.1f}s of audio -> {mpath}")


if __name__ == "__main__":
    sys.exit(main())
