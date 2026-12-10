"""Build a static copy of the tour and lessons for GitHub Pages.

    uv run scripts/build_site.py            # writes site/
    uv run scripts/build_site.py --out DIR

Source pages are left untouched; absolute lab.py URLs are rewritten to
relative ones in the output only, so the site works under a project subpath
such as https://papermoose.github.io/pawn-repro/.

Needs the exported lesson data in lab/*.json and the narration in
static/tour-audio/ (both gitignored, produced by scripts/export_*.py and
scripts/make_tour_audio.py).
"""
import argparse
import html
import json
import os
import re
import shutil

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REPO = "https://github.com/paperMoose/pawn-repro"

# source page -> output path (same routes lab.py serves)
PAGES = {
    "tour.html": "tour.html",
    "lesson-arch.html": "lessons/arch.html",
    "lesson-gradient.html": "lessons/gradient.html",
    "lesson-numbers.html": "lessons/numbers.html",
    "lesson-gab-basics.html": "lessons/gab-basics.html",
    "lesson-gab.html": "lessons/gab.html",
}
# /lesson-data/<name>.json -> lab/<file> (mirrors lab.py do_GET)
DATA = {
    "arch.json": "arch-lesson.json",
    "gab.json": "gab-lesson.json",
    "numbers.json": "numbers-lesson.json",
    "tour.json": "tour-lesson.json",
}


def rewrite(src, out_path):
    p = "../" * out_path.count("/")
    home = p or "./"
    s = src
    s = re.sub(r'(["`])/lesson-data/', rf"\1{p}lesson-data/", s)
    s = re.sub(r'(["`])/static/', rf"\1{p}static/", s)
    s = re.sub(r'href="/lesson/([a-z-]+)"', lambda m: f'href="{p}lessons/{m.group(1)}.html"', s)
    s = s.replace('href="/tour"', f'href="{p}tour.html"')
    # lab-only links: the dashboard and its missions become the site's index
    s = s.replace('<p><a href="/#/m/lr">Back to mission 3: Step size</a></p>', f'<p><a href="{home}">Back to all lessons</a></p>')
    s = re.sub(r'href="/(#[^"]*)?"', f'href="{home}"', s)
    s = s.replace(">Back to Pawn lab<", ">All lessons<").replace('<a href="' + home + '">Pawn lab</a>', f'<a href="{home}">All lessons</a>')
    s = s.replace("Pawn lab lesson", "Pawn lesson")
    if 'rel="icon"' not in s:  # otherwise browsers ask for /favicon.ico, a 404 on Pages
        s = s.replace("<title>", '<link rel="icon" href="data:,">\n<title>', 1)
    left = re.findall(r'(?:href|src)="/[^/]|["`]/(?:api|lesson|static|play|tour)\b', s)
    assert not left, f"{out_path}: absolute URLs left: {left}"
    return s


def board_svg(fen, moves):
    """The tour's position as an inline SVG, with Pawn's top move drawn on it."""
    sq = 48
    rows = fen.split()[0].split("/")
    out = [f'<svg class="board" viewBox="0 0 {8 * sq} {8 * sq}" role="img" aria-label="Chess position from the video, white to move. Pawn picks bishop takes e7.">']
    for r in range(8):
        for f in range(8):
            fill = "#b9c4b2" if (r + f) % 2 == 0 else "#6f8a7c"
            out.append(f'<rect x="{f * sq}" y="{r * sq}" width="{sq}" height="{sq}" fill="{fill}"/>')
    top = moves[0]["uci"]
    for name in (top[:2], top[2:4]):
        f, r = ord(name[0]) - 97, 8 - int(name[1])
        out.append(f'<rect x="{f * sq}" y="{r * sq}" width="{sq}" height="{sq}" fill="#eea23c" opacity=".55"/>')
    for r, row in enumerate(rows):
        f = 0
        for ch in row:
            if ch.isdigit():
                f += int(ch)
                continue
            code = ("w" if ch.isupper() else "b") + ch.upper()
            out.append(f'<image href="static/pieces/{code}.svg" x="{f * sq}" y="{r * sq}" width="{sq}" height="{sq}"/>')
            f += 1
    (f0, r0), (f1, r1) = [(ord(s[0]) - 97, 8 - int(s[1])) for s in (top[:2], top[2:4])]
    c = lambda v: v * sq + sq / 2
    x0, y0, x1, y1 = c(f0), c(r0), c(f1), c(r1)
    dx, dy = x1 - x0, y1 - y0
    n = (dx * dx + dy * dy) ** 0.5
    ux, uy = dx / n, dy / n
    tx, ty = x1 - ux * 14, y1 - uy * 14  # arrow shaft stops short of the head
    hx, hy = -uy, ux
    out.append(f'<line x1="{x0}" y1="{y0}" x2="{tx:.1f}" y2="{ty:.1f}" stroke="#c76f0a" stroke-width="7" stroke-linecap="round" opacity=".9"/>')
    out.append(f'<polygon points="{x1 - ux * 2:.1f},{y1 - uy * 2:.1f} {tx + hx * 11:.1f},{ty + hy * 11:.1f} {tx - hx * 11:.1f},{ty - hy * 11:.1f}" fill="#c76f0a" opacity=".9"/>')
    out.append("</svg>")
    return "\n".join(out)


def index_html(arch):
    moves = arch["legal"]
    bars = "\n".join(
        f'<li><span class="mv">{html.escape(m["san"])}</span><span class="track"><i style="width:{100 * m["p"]:.1f}%"></i></span><span class="pc">{100 * m["p"]:.0f}%</span></li>'
        for m in moves[:3]
    )
    with open(os.path.join(ROOT, "scripts", "site_index.html")) as f:
        t = f.read()
    return (t.replace("{{BOARD}}", board_svg(arch["fen"], moves))
             .replace("{{BARS}}", bars)
             .replace("{{N_LEGAL}}", str(len(moves)))
             .replace("{{REPO}}", REPO))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=os.path.join(ROOT, "site"))
    ap.add_argument("--no-audio", action="store_true", help="leave out the recorded narration and hide the Voice button")
    args = ap.parse_args()
    out = os.path.abspath(args.out)
    if os.path.exists(out):
        shutil.rmtree(out)
    os.makedirs(os.path.join(out, "lessons"))

    for src, dst in PAGES.items():
        with open(os.path.join(ROOT, src)) as f:
            page = rewrite(f.read(), dst)
        if args.no_audio and src == "tour.html":
            page = page.replace("</head>", "<style>#bVoice, #narrNote { display: none !important; }</style></head>", 1)
        with open(os.path.join(out, dst), "w") as f:
            f.write(page)

    os.makedirs(os.path.join(out, "lesson-data"))
    for name, src in DATA.items():
        shutil.copy(os.path.join(ROOT, "lab", src), os.path.join(out, "lesson-data", name))

    shutil.copytree(os.path.join(ROOT, "static", "pieces"), os.path.join(out, "static", "pieces"))
    if not args.no_audio:
        audio = os.path.join(ROOT, "static", "tour-audio")
        os.makedirs(os.path.join(out, "static", "tour-audio"))
        manifest = json.load(open(os.path.join(audio, "manifest.json")))
        for name in ["manifest.json"] + [l["file"] for l in manifest["lines"] if l.get("file")]:
            shutil.copy(os.path.join(audio, name), os.path.join(out, "static", "tour-audio", name))

    with open(os.path.join(ROOT, "lab", "arch-lesson.json")) as f:
        arch = json.load(f)
    with open(os.path.join(out, "index.html"), "w") as f:
        page = index_html(arch)
        if args.no_audio:
            page = page.replace("(18 min)", "(16 min)").replace('      <li>Narration voice by <a href="https://elevenlabs.io">ElevenLabs</a></li>\n', "")
        f.write(page)
    open(os.path.join(out, ".nojekyll"), "w").close()

    total = sum(os.path.getsize(os.path.join(d, n)) for d, _, ns in os.walk(out) for n in ns)
    print(f"built {out}: {total / 1e6:.1f} MB")


if __name__ == "__main__":
    main()
