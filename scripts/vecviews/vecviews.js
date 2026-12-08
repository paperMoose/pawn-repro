/* Flat views of the per-square lists of 96 numbers, shared by lesson-arch.html and tour.html.
   Everything is drawn on one 2D canvas from the real arch.json data:
     strips  one or a few lists as bar strips (up = positive, down = negative)
     table   the 64 x 96 table the model holds, one row per square
     sim     the board, every square coloured by how alike its list is to one chosen square
     pca     the 64 lists squashed to 2D, one dot per square, animated across rounds
     change  how much one square's list changed in each round                                  */

const FILES = "abcdefgh";
export const sqName = s => FILES[s % 8] + (Math.floor(s / 8) + 1);
const POS = [242, 164, 58], NEG = [63, 155, 230], ZERO = [50, 61, 58];
export function colour(v, s) {
  const t = Math.min(1, Math.abs(v) / s), e = Math.pow(t, 0.7), c = v >= 0 ? POS : NEG;
  return `rgb(${(ZERO[0] + (c[0] - ZERO[0]) * e) | 0},${(ZERO[1] + (c[1] - ZERO[1]) * e) | 0},${(ZERO[2] + (c[2] - ZERO[2]) * e) | 0})`;
}
export function pscale(a, q = 0.98) {
  const all = []; const walk = x => { if (typeof x === "number") all.push(Math.abs(x)); else for (const y of x) walk(y); }; walk(a);
  all.sort((p, r) => p - r); return Math.max(1e-6, all[Math.floor(q * (all.length - 1))]);
}
const fmt = (v, d = 2) => (v < 0 ? "−" : "") + Math.abs(v).toFixed(d);
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i++) s += a[i] * b[i]; return s; };
const cosRaw = (a, b) => dot(a, b) / Math.sqrt(dot(a, a) * dot(b, b));
const PIECE = { P: "pawn", N: "knight", B: "bishop", R: "rook", Q: "queen", K: "king" };
const SANS = '"IBM Plex Sans", -apple-system, system-ui, sans-serif', SERIF = '"Newsreader", Georgia, serif';

/* ---------------- the numbers ---------------- */
export function prepare(D) {
  const tok = D.tokens;
  const code = s => tok[s] ? (tok[s] <= 6 ? "w" : "b") + "PNBRQK"[(tok[s] - 1) % 6] : null;
  const words = s => { const c = code(s); return c ? `${c[0] === "w" ? "white" : "black"} ${PIECE[c[1]]} on ${sqName(s)}` : `empty square ${sqName(s)}`; };
  const short = s => { const c = code(s); return c ? `${PIECE[c[1]]} on ${sqName(s)}` : `empty ${sqName(s)}`; };
  const rounds = [D.embed.sum, ...D.layers.map(L => L.resid)];
  // compare after subtracting the board's average list: one of the 96 numbers is huge and
  // nearly the same on every square, and would otherwise make every pair look alike
  const unit = rounds.map(X => {
    const m = new Array(96).fill(0); for (const r of X) for (let k = 0; k < 96; k++) m[k] += r[k] / 64;
    return X.map(r => { const c = r.map((v, k) => v - m[k]), n = Math.sqrt(dot(c, c)); return c.map(v => v / n); });
  });
  const simCache = {};
  const sim = r => simCache[r] ||= unit[r].map(a => unit[r].map(b => dot(a, b)));
  // PCA per round on those unit lists, each round turned to line up with the one before
  const pca = [];
  for (let r = 0; r < rounds.length; r++) {
    const N = unit[r], mu = new Array(96).fill(0); for (const v of N) for (let k = 0; k < 96; k++) mu[k] += v[k] / 64;
    const Z = N.map(v => v.map((x, k) => x - mu[k])), G = Z.map(a => Z.map(b => dot(a, b)));
    const vecs = [];
    for (let c = 0; c < 2; c++) {
      let v = Array.from({ length: 64 }, (_, i) => Math.sin(i * 12.9898 + c * 78.233) + 0.01);
      for (let it = 0; it < 500; it++) {
        let w = G.map(row => dot(row, v));
        for (const u of vecs) { const p = dot(w, u.v); w = w.map((x, i) => x - p * u.v[i]); }
        const n = Math.sqrt(dot(w, w)); v = w.map(x => x / n);
      }
      vecs.push({ v, lam: dot(G.map(row => dot(row, v)), v) });
    }
    let Y = Array.from({ length: 64 }, (_, i) => [vecs[0].v[i] * Math.sqrt(vecs[0].lam), vecs[1].v[i] * Math.sqrt(vecs[1].lam)]);
    if (r > 0) {   // best rotation or mirror onto the previous round, so the animation doesn't spin
      const A = pca[r - 1].raw; let best = null;
      for (const flip of [1, -1]) for (let a = 0; a < 720; a++) {
        const th = a * Math.PI / 360, c = Math.cos(th), s = Math.sin(th);
        let e = 0; for (let i = 0; i < 64; i++) { const x = Y[i][0], y = Y[i][1] * flip, X = c * x - s * y, YY = s * x + c * y; e += (X - A[i][0]) ** 2 + (YY - A[i][1]) ** 2; }
        if (!best || e < best.e) best = { e, c, s, flip };
      }
      Y = Y.map(([x, y]) => { y *= best.flip; return [best.c * x - best.s * y, best.s * x + best.c * y]; });
    }
    const tot = Z.reduce((a, z) => a + dot(z, z), 0);
    const m = Math.max(...Y.map(p => Math.max(Math.abs(p[0]), Math.abs(p[1]))));
    pca.push({ raw: Y, xy: Y.map(p => [p[0] / m, p[1] / m]), kept: (vecs[0].lam + vecs[1].lam) / tot });
  }
  const change = sq => rounds.slice(1).map((X, l) => 1 - cosRaw(rounds[l][sq], X[sq]));
  return { D, tok, code, words, short, rounds, sim, pca, change };
}

/* ---------------- piece pictures ---------------- */
const IMG = {};
let onImg = () => {};
function img(code) {
  if (!IMG[code]) { const im = new Image(); im.src = `/static/pieces/${code}.svg`; im.onload = () => onImg(); IMG[code] = im; }
  return IMG[code].complete && IMG[code].naturalWidth ? IMG[code] : null;
}

/* ---------------- the canvas ---------------- */
export class Flat {
  constructor(el, V) {
    this.el = el; this.V = V; this.spec = null; this.u = 1; this.hot = []; this.hover = null;
    this.cv = document.createElement("canvas"); this.cv.style.cssText = "position:absolute;inset:0;width:100%;height:100%;display:block";
    el.appendChild(this.cv); this.ctx = this.cv.getContext("2d");
    onImg = () => this.draw();
    "wP wN wB wR wQ wK bP bN bB bR bQ bK".split(" ").forEach(img);
    new ResizeObserver(() => this.draw()).observe(el);
  }
  set(spec, u = 1) { this.spec = spec; this.u = u; this.draw(); }
  draw() {
    const el = this.el, W = el.clientWidth, H = el.clientHeight, dpr = Math.min(2, devicePixelRatio || 1);
    if (this.cv.width !== Math.round(W * dpr) || this.cv.height !== Math.round(H * dpr)) { this.cv.width = Math.round(W * dpr); this.cv.height = Math.round(H * dpr); }
    const g = this.ctx; g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, W, H); this.hot = [];
    if (!this.spec || W < 50 || H < 50) return;
    ({ strips: drawStrips, table: drawTable, sim: drawSim, pca: drawPca, change: drawChange })[this.spec.type].call(this, g, W, H, this.spec);
  }
  /* hit areas: {x, y, w, h, sq?, tip} or {cx, cy, r, sq, tip} */
  at(x, y) {
    let best = null;
    for (const h of this.hot) {
      if (h.r != null) { const d = Math.hypot(x - h.cx, y - h.cy); if (d <= h.r && (!best || d < best.d)) best = { ...h, d }; }
      else if (x >= h.x && x < h.x + h.w && y >= h.y && y < h.y + h.h) best = h;
    }
    return best;
  }
}

function text(g, s, x, y, { size = 13, weight = 400, colr = "#e9ece6", align = "left", base = "alphabetic", font = SANS } = {}) {
  g.font = `${weight} ${size}px ${font}`; g.fillStyle = colr; g.textAlign = align; g.textBaseline = base; g.fillText(s, x, y);
}

/* a small board: pieces, optional square colours, a highlighted square. Squares are clickable. */
function miniBoard(F, g, x0, y0, size, { fill = null, sel = null, hl = null, label = true, values = null, tip = null } = {}) {
  const V = F.V, c = size / 8;
  for (let s = 0; s < 64; s++) {
    const f = s % 8, r = Math.floor(s / 8), x = x0 + f * c, y = y0 + (7 - r) * c, light = (f + r) % 2 === 1;
    g.fillStyle = fill ? fill(s) : light ? "#cdb489" : "#7a5434"; g.fillRect(x, y, c, c);
    if (fill) { g.strokeStyle = "rgba(10,14,13,.55)"; g.lineWidth = 1; g.strokeRect(x + 0.5, y + 0.5, c - 1, c - 1); }
    const code = V.code(s), im = code && img(code);
    if (im) g.drawImage(im, x + c * 0.1, y + c * (values ? 0.04 : 0.1), c * 0.8, c * 0.8);
    if (values && c > 34) text(g, values(s), x + c - 4, y + c - 4, { size: Math.min(12, c * 0.22), weight: 500, align: "right", colr: "rgba(255,255,255,.92)" });
    F.hot.push({ x, y, w: c, h: c, sq: s, tip: tip ? tip(s) : V.words(s) });
  }
  const box = (s, colr, w) => { const f = s % 8, r = Math.floor(s / 8); g.strokeStyle = colr; g.lineWidth = w; g.strokeRect(x0 + f * c + w / 2, y0 + (7 - r) * c + w / 2, c - w, c - w); };
  if (hl != null) box(hl, "#9fd3ff", 3);
  if (sel != null) box(sel, "#fff6df", 4);
  if (label) for (let i = 0; i < 8; i++) {
    text(g, FILES[i], x0 + (i + 0.5) * c, y0 + size + 14, { size: 11.5, align: "center", colr: "#a7b3ae" });
    text(g, String(i + 1), x0 - 8, y0 + (7.5 - i) * c, { size: 11.5, align: "center", base: "middle", colr: "#a7b3ae" });
  }
}

/* ---- strips: groups side by side, each a column of labelled rows ---- */
function drawStrips(g, W, H, sp) {
  // centre the whole thing vertically when it is shorter than the space
  const need = Math.max(...sp.groups.map(G => (G.title ? 34 : 0) + G.rows.length * Math.min(sp.rowH || 96, (H - (G.title ? 34 : 0) - 4) / G.rows.length)));
  const oy = Math.max(0, Math.floor((H - need) * 0.4)), n0 = this.hot.length;
  g.save(); g.translate(0, oy); drawStripsAt.call(this, g, W, H - oy, sp); g.restore();
  for (let i = n0; i < this.hot.length; i++) this.hot[i].y += oy;
}
function drawStripsAt(g, W, H, sp) {
  let x0 = 0;
  if (sp.board) {   // pick-a-square board on the left
    const bs = Math.min(200, H * 0.45, W * 0.22);
    text(g, sp.board.title || "click a square", 14, 18, { size: 12.5, colr: "#a7b3ae" });
    miniBoard(this, g, 16, 28, bs, { sel: sp.board.sel });
    x0 = bs + 52;
  }
  const groups = sp.groups, gap = 44, gw = (W - x0 - gap * (groups.length - 1)) / groups.length;
  const maxLen = sp.maxLen || Math.max(...groups.flatMap(G => G.rows.map(r => r.vals.length)));
  groups.forEach((G, gi) => {
    const gx = x0 + gi * (gw + gap), n = G.rows.length;
    const ind = G.rows.some(r => r.op) ? 22 : 0;
    let y = 0;
    if (G.title) { text(g, G.title, gx, 20, { size: 17, weight: 500, font: SERIF }); y = 34; }
    const rowH = Math.min(sp.rowH || 96, (H - y - 4) / n), barH = Math.max(18, rowH - 30), cw = (gw - (G.rows.some(r => r.op) ? 22 : 0)) / maxLen;
    G.rows.forEach((R, ri) => {
      const top = y + ri * rowH, mid = top + 22 + barH / 2, s = R.s || pscale(R.vals), len = R.vals.length;
      const lx = gx + ind;
      if (R.op) text(g, R.op, gx + 4, mid, { size: 22, weight: 500, base: "middle", colr: "#e8d9b5" });
      text(g, R.label, lx, top + 15, { size: 13, weight: 500, colr: R.hl ? "#f5c45e" : "#e9ece6" });
      if (R.note) { g.font = `500 13px ${SANS}`; const w = g.measureText(R.label).width; text(g, R.note, lx + w + 10, top + 15, { size: 12.5, colr: "#a7b3ae" }); }
      const span = Math.min(len * cw, gw - ind), c = span / len;
      g.fillStyle = "rgba(233,236,230,.05)"; g.fillRect(lx, top + 22, span, barH);
      g.fillStyle = "rgba(233,236,230,.25)"; g.fillRect(lx, mid - 0.5, span, 1);
      for (let k = 0; k < len; k++) {
        const v = R.vals[k], t = Math.min(1, Math.abs(v) / s), h = Math.max(1, t * barH / 2), x = lx + k * c;
        g.fillStyle = colour(v, s); g.fillRect(x + c * 0.12, v >= 0 ? mid - h : mid, Math.max(1, c * 0.76), h);
        this.hot.push({ x, y: top + 22, w: c, h: barH, tip: `${R.label}: number ${k + 1} of ${len} is <b>${fmt(v, Math.abs(v) < 100 ? 2 : 0)}</b>` });
      }
      if (R.mark) for (const k of R.mark) { g.strokeStyle = "#fff6df"; g.lineWidth = 1.5; g.strokeRect(lx + k * c + 0.5, top + 22.5, c - 1, barH - 1); }
    });
  });
}

/* ---- table: 64 rows x 96 columns, with a board that lights up the hovered row ---- */
function drawTable(g, W, H, sp) {
  const V = this.V, M = sp.M, s = pscale(M), labW = 54, top = 34, bs = Math.min(230, W * 0.24);
  const tw = Math.min(96 * 7.5, W - labW - bs - 60), cw = tw / 96, rh = Math.min(10, (H - top - 6) / 64), th = rh * 64;
  const x0 = labW, hov = this.hover && this.hover.row != null ? this.hover.row : null, sel = sp.sel != null ? sp.sel : hov;
  text(g, "96 columns: number 1 to 96 of each list", x0, 14, { size: 12.5, colr: "#a7b3ae" });
  text(g, `64 rows, one per square`, x0, 28, { size: 12.5, colr: "#a7b3ae" });
  for (let r = 0; r < 64; r++) {
    const y = top + r * rh;
    for (let k = 0; k < 96; k++) { g.fillStyle = colour(M[r][k], s); g.fillRect(x0 + k * cw, y, Math.ceil(cw), Math.ceil(rh)); }
    if (rh >= 7) {
      const code = V.code(r), im = code && img(code);
      text(g, sqName(r), labW - 6, y + rh / 2 + 0.5, { size: Math.min(10.5, rh), align: "right", base: "middle", colr: r === sel ? "#fff6df" : "#85908c" });
      if (im) g.drawImage(im, labW - 6 - 30, y - 1, rh + 2, rh + 2);
    }
    this.hot.push({ x: 0, y, w: x0 + tw, h: rh, row: r, sq: r, tip: `row ${r + 1}: ${V.words(r)}` });
  }
  if (sel != null) { g.strokeStyle = "#fff6df"; g.lineWidth = 1.5; g.strokeRect(x0 - 0.5, top + sel * rh - 0.5, tw + 1, rh + 1); }
  const bx = x0 + tw + 40, by = top + 4;
  text(g, sel != null ? V.words(sel) : "hover a row", bx, by - 10, { size: 12.5, colr: "#e9ece6" });
  miniBoard(this, g, bx, by, bs, { hl: sel });
  // the board's hit areas should not steal hover from the rows: keep them, they report the same square
  for (const h of this.hot) if (h.row == null && h.sq != null) h.row = h.sq;
  const ky = by + bs + 40;
  text(g, "colour of a cell", bx, ky, { size: 12, colr: "#a7b3ae" });
  const grd = g.createLinearGradient(bx, 0, bx + bs, 0); grd.addColorStop(0, colour(-1, 1)); grd.addColorStop(0.5, colour(0, 1)); grd.addColorStop(1, colour(1, 1));
  g.fillStyle = grd; g.fillRect(bx, ky + 7, bs, 8);
  text(g, "negative", bx, ky + 30, { size: 11.5, colr: "#a7b3ae" }); text(g, "near 0", bx + bs / 2, ky + 30, { size: 11.5, colr: "#a7b3ae", align: "center" }); text(g, "positive", bx + bs, ky + 30, { size: 11.5, colr: "#a7b3ae", align: "right" });
}

/* ---- sim: the board coloured by how alike each square's list is to the chosen one ---- */
export const roundName = r => r === 0 ? "the input, before any round" : `after round ${r}`;
function drawSim(g, W, H, sp) {
  const V = this.V, C = V.sim(sp.round)[sp.sq], size = Math.min(H - 52, W - 300), x0 = Math.max(24, (W - size - 260) / 2), y0 = 36;
  text(g, `How alike each square is to the ${V.short(sp.sq)}`, x0, 15, { size: 17, weight: 500, font: SERIF });
  text(g, roundName(sp.round), x0, 31, { size: 12.5, colr: "#a7b3ae" });
  miniBoard(this, g, x0, y0, size, { fill: s => s === sp.sq ? "#e8d9b5" : colour(C[s], 1), sel: sp.sq, values: s => s === sp.sq ? "" : C[s].toFixed(2),
    tip: s => s === sp.sq ? `${V.words(s)}: the square you picked` : `${V.words(s)}: alike score <b>${fmt(C[s])}</b>` });
  // legend and the closest matches
  const lx = x0 + size + 36; let y = y0 + 6;
  text(g, "alike score", lx, y + 8, { size: 12.5, colr: "#a7b3ae" });
  const grd = g.createLinearGradient(lx, 0, lx + 200, 0); grd.addColorStop(0, colour(-1, 1)); grd.addColorStop(0.5, colour(0, 1)); grd.addColorStop(1, colour(1, 1));
  g.fillStyle = grd; g.fillRect(lx, y + 16, 200, 9);
  text(g, "−1 opposite", lx, y + 40, { size: 11.5, colr: "#a7b3ae" }); text(g, "0", lx + 100, y + 40, { size: 11.5, colr: "#a7b3ae", align: "center" }); text(g, "+1 alike", lx + 200, y + 40, { size: 11.5, colr: "#a7b3ae", align: "right" });
  y += 78;
  text(g, "most alike", lx, y, { size: 12.5, colr: "#a7b3ae" });
  const order = [...Array(64).keys()].filter(s => s !== sp.sq).sort((a, b) => C[b] - C[a]);
  order.slice(0, sp.top || 5).forEach((s, i) => {
    text(g, V.short(s), lx, y + 22 + i * 21, { size: 13.5 });
    text(g, C[s].toFixed(2), lx + 200, y + 22 + i * 21, { size: 13.5, weight: 600, align: "right" });
  });
  if (sp.extra) sp.extra.forEach((line, i) => text(g, line, lx, y + 40 + (sp.top || 5) * 21 + i * 19, { size: 12.5, colr: "#e8d9b5" }));
}

/* ---- pca: 64 dots, one per square ---- */
function drawPca(g, W, H, sp) {
  const V = this.V, R = Math.max(0, Math.min(8, sp.r)), a = Math.floor(R), b = Math.min(8, a + 1), u = R - a, e = u * u * (3 - 2 * u);
  const P = V.pca, size = Math.min(H - 70, W - 290), x0 = Math.max(24, (W - size - 250) / 2), y0 = 46, cx = x0 + size / 2, cy = y0 + size / 2, k = size / 2 * 0.88;
  // round track
  for (let r = 0; r <= 8; r++) {
    const tx = x0 + r * (size / 8.6), on = Math.abs(R - r) < 0.5;
    text(g, r === 0 ? "input" : String(r), tx, 16, { size: 13, weight: on ? 600 : 400, colr: on ? "#f5c45e" : "#74827c" });
  }
  text(g, R < 0.5 ? "The input, before any round" : `After round ${Math.round(R)}`, x0, 38, { size: 17, weight: 500, font: SERIF });
  g.strokeStyle = "rgba(233,236,230,.12)"; g.lineWidth = 1; g.strokeRect(x0 + 0.5, y0 + 0.5, size - 1, size - 1);
  const pos = s => { const p = P[a].xy[s], q = P[b].xy[s]; return [cx + (p[0] + (q[0] - p[0]) * e) * k, cy - (p[1] + (q[1] - p[1]) * e) * k]; };
  const hl = new Set(sp.hl || []);
  const order = [...Array(64).keys()].sort((p, q) => (V.code(p) ? 1 : 0) - (V.code(q) ? 1 : 0) || (hl.has(p) ? 1 : 0) - (hl.has(q) ? 1 : 0));
  for (const s of order) {
    const [x, y] = pos(s), code = V.code(s);
    if (!code) {
      g.beginPath(); g.arc(x, y, 5, 0, 2 * Math.PI);
      g.fillStyle = s < 32 ? "#d9cfb6" : "#5f6f6a"; g.fill(); g.strokeStyle = "rgba(10,14,13,.6)"; g.lineWidth = 1; g.stroke();
      this.hot.push({ cx: x, cy: y, r: 9, sq: s, tip: `${V.words(s)} (${s < 32 ? "White's half" : "Black's half"})` });
    } else {
      const im = img(code), r = 15;
      g.beginPath(); g.arc(x, y, r, 0, 2 * Math.PI); g.fillStyle = code[0] === "w" ? "rgba(240,230,208,.22)" : "rgba(20,14,10,.55)"; g.fill();
      g.strokeStyle = code[0] === "w" ? "rgba(240,230,208,.7)" : "rgba(160,140,120,.6)"; g.lineWidth = 1.2; g.stroke();
      if (im) g.drawImage(im, x - r * 0.85, y - r * 0.85, r * 1.7, r * 1.7);
      this.hot.push({ cx: x, cy: y, r: 16, sq: s, tip: V.words(s) });
    }
    if (hl.has(s)) {
      g.beginPath(); g.arc(x, y, 20, 0, 2 * Math.PI); g.strokeStyle = "#f5c45e"; g.lineWidth = 2.5; g.stroke();
      text(g, sqName(s), x + 23, y + 5, { size: 14, weight: 600, colr: "#f5c45e" });
    }
  }
  // legend
  const lx = x0 + size + 30; let y = y0 + 10;
  const item = (draw, label) => { draw(lx + 10, y); text(g, label, lx + 30, y + 4.5, { size: 13 }); y += 28; };
  item((x, yy) => { const im = img("wN"); g.beginPath(); g.arc(x, yy, 11, 0, 7); g.fillStyle = "rgba(240,230,208,.22)"; g.fill(); if (im) g.drawImage(im, x - 9, yy - 9, 18, 18); }, "White piece");
  item((x, yy) => { const im = img("bN"); g.beginPath(); g.arc(x, yy, 11, 0, 7); g.fillStyle = "rgba(20,14,10,.55)"; g.fill(); if (im) g.drawImage(im, x - 9, yy - 9, 18, 18); }, "Black piece");
  item((x, yy) => { g.beginPath(); g.arc(x, yy, 5, 0, 7); g.fillStyle = "#d9cfb6"; g.fill(); }, "empty, White's half");
  item((x, yy) => { g.beginPath(); g.arc(x, yy, 5, 0, 7); g.fillStyle = "#5f6f6a"; g.fill(); }, "empty, Black's half");
  y += 8;
  ["Close dots = similar lists.", "96 numbers squashed into 2,", "so distances are only rough."].forEach((l, i) => text(g, l, lx, y + i * 18, { size: 12.5, colr: "#a7b3ae" }));
  if (sp.note) text(g, sp.note, lx, y + 74, { size: 13, colr: "#e8d9b5" });
}

/* ---- change: how much one square's list moved each round ---- */
function drawChange(g, W, H, sp) {
  const V = this.V, ch = V.change(sp.sq), cw = Math.min(70, (W - 120) / 8), pw = cw * 8, x0 = Math.max(60, (W - pw) / 2), top = 70, ph = Math.min(300, H - top - 70), base = top + ph;
  text(g, `How much the list for the ${V.short(sp.sq)} changed in each round`, x0 - 40, 20, { size: 17, weight: 500, font: SERIF });
  text(g, "0 = no change, 1 = pointing a completely new way (1 minus the alike score to the round before)", x0 - 40, 40, { size: 12.5, colr: "#a7b3ae" });
  for (const t of [0, 0.5, 1]) { const y = base - t * ph; g.fillStyle = "rgba(233,236,230,.14)"; g.fillRect(x0, y, pw, 1); text(g, t.toFixed(1), x0 - 10, y + 4, { size: 11.5, colr: "#74827c", align: "right" }); }
  const big = ch.map(v => v > 0.3);
  ch.forEach((v, i) => {
    const h = Math.max(2, Math.min(1, v) * ph), x = x0 + i * cw + cw * 0.18;
    g.fillStyle = big[i] ? "#f2a43a" : "#7d8a86"; g.fillRect(x, base - h, cw * 0.64, h);
    text(g, v.toFixed(2), x + cw * 0.32, base - h - 7, { size: 13, weight: 600, align: "center", colr: big[i] ? "#f5c45e" : "#c9d1cc" });
    text(g, `round ${i + 1}`, x + cw * 0.32, base + 18, { size: 12, align: "center", colr: "#a7b3ae" });
    this.hot.push({ x: x0 + i * cw, y: top, w: cw, h: ph + 20, tip: `round ${i + 1}: alike score to the round before <b>${(1 - v).toFixed(2)}</b>` });
  });
}
