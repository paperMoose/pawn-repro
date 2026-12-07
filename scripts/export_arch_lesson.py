"""Export every intermediate tensor of one real forward pass for the architecture lesson.

  PYTHONPATH=. uv run scripts/export_arch_lesson.py   ->  lab/arch-lesson.json

The forward pass is re-done step by step below, in the same dtypes as pawn/model.py
(blocks in bfloat16, embeddings and heads in float32), and checked against model().
"""

import json
import os

import chess
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx.utils import tree_flatten

from pawn import model as M
from pawn.board import encode_fen, index_to_move, legal_mask

RUN = "runs/pawn1m_180m/final"
FEN = "r1bq1rk1/pp1nbppp/2p1p3/3n2B1/2BP4/2N1PN2/PP3PPP/2RQK2R w K - 1 10"
DETAIL = (2,)  # layers (0-based) that get full q/k/v/score detail: round 3
OUT = "lab/arch-lesson.json"

f32 = lambda a: np.array(a.astype(mx.float32))


def rnd(a, d=3):
    a = np.round(np.asarray(a, dtype=np.float64), d)
    a[a == 0] = 0.0  # no "-0.0"
    return a.tolist()


def main():
    model = M.load(RUN)
    c = model.config
    board = chess.Board(FEN)
    sq, castle, ep = encode_fen(FEN)
    sq_mx = mx.array(sq[None].astype(np.int32))
    meta = mx.array(np.array([[castle, ep]], np.int32))
    ref_logits, ref_v = model(sq_mx, meta)
    ref_logits, ref_v = np.array(ref_logits[0]), float(ref_v[0].item())

    # ---- stage 1: name tags ----
    e_piece = model.piece_embed(sq_mx)[0]
    e_square = model.pos_embed.weight
    e_castle = model.castle_embed.weight[castle]
    e_ep = model.ep_embed.weight[ep]
    x = (e_piece + e_square + (e_castle + e_ep)[None, :])[None]
    embed_sum = np.array(x[0])
    x = x.astype(M.BF16)

    # ---- stage 2: eight rounds ----
    layers = []
    hd = c.width // c.heads
    for li, b in enumerate(model.blocks):
        L = {}
        h = b.norm1(x)
        q, k, v = mx.split(M.lin(b.qkv, h).reshape(1, 64, 3, b.h, b.hd), 3, axis=2)
        q, k, v = (t.squeeze(2).transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = b.q_norm(q), b.k_norm(k)
        bias = b.gab(h, model.templates)
        raw = (q @ k.transpose(0, 1, 3, 2)) * hd**-0.5
        s = raw + bias
        w = mx.softmax(s.astype(mx.float32), axis=-1)
        a = w.astype(q.dtype) @ v
        a_cat = a.transpose(0, 2, 1, 3).reshape(1, 64, -1)
        attn_out = M.lin(b.out, a_cat)
        x = x + attn_out
        resid_attn = x
        h2 = b.norm2(x)
        hidden = nn.silu(M.lin(b.gate, h2)) * M.lin(b.up, h2)
        mlp_out = M.lin(b.down, hidden)
        x = x + mlp_out
        L["attn"] = rnd(f32(w[0]), 3)
        L["attn_out"] = rnd(f32(attn_out[0]))
        L["resid_attn"] = rnd(f32(resid_attn[0]))
        L["mlp_out"] = rnd(f32(mlp_out[0]))
        L["resid"] = rnd(f32(x[0]))
        L["gab_std"] = rnd(f32(bias[0]).std(axis=(1, 2)), 3)  # per head; 0 means this round's hint is off
        if li in DETAIL:
            L["normed"] = rnd(f32(h[0]))
            L["q"], L["k"], L["v"] = (rnd(f32(t[0])) for t in (q, k, v))
            L["raw_scores"] = rnd(f32(raw[0]), 2)
            L["gab"] = rnd(f32(bias[0]), 2)
            L["scores"] = rnd(f32(s[0]), 2)
            L["heads_out"] = rnd(f32(a_cat[0]))
            L["mlp_hidden"] = rnd(f32(hidden[0]))
            L["mlp_normed"] = rnd(f32(h2[0]))
        layers.append(L)

    # ---- stage 3 and 4: heads ----
    xn = model.norm(x.astype(mx.float32))
    fr, to = model.move_from(xn), model.move_to(xn)
    logits = (fr @ to.transpose(0, 2, 1)).reshape(-1, 4096) * (c.move_rank**-0.5)
    pooled = xn.mean(axis=1)
    v_hidden = nn.silu(model.value1(pooled))
    v_logit = model.value2(v_hidden).squeeze(-1)
    logits = np.array(logits[0])
    v_logit = float(v_logit[0].item())

    diff = float(np.abs(logits - ref_logits).max())
    assert diff < 0.5, f"step-by-step logits differ from model() by {diff}"
    assert abs(v_logit - ref_v) < 0.05, (v_logit, ref_v)
    assert logits.argmax() == ref_logits.argmax()
    print(f"matches model(): max logit diff {diff:.4f}, value diff {abs(v_logit - ref_v):.4f}")

    mask = legal_mask(board)
    ml = np.where(mask, logits, -np.inf)
    p = np.exp(ml - ml[mask].max())
    p[~mask] = 0
    p /= p.sum()
    legal = []
    for idx in np.flatnonzero(mask):
        m = index_to_move(board, int(idx))
        legal.append({"i": int(idx), "uci": m.uci(), "san": board.san(m), "p": round(float(p[idx]), 4),
                      "logit": round(float(logits[idx]), 2)})
    legal.sort(key=lambda r: -r["p"])

    # parameter counts, grouped
    groups = {}
    for name, val in tree_flatten(model.parameters()):
        if "norm" in name:
            g = "norms"
        elif ".gab." in name:
            g = "gab_reader"
        elif name == "templates":
            g = "gab_maps"
        elif ".qkv." in name or ".out." in name:
            g = "attention"
        elif any(t in name for t in (".gate.", ".up.", ".down.")):
            g = "mlp"
        elif "embed" in name:
            g = "embed"
        elif "move_" in name:
            g = "move_head"
        elif "value" in name:
            g = "value_head"
        else:
            raise ValueError(name)
        groups[g] = groups.get(g, 0) + int(val.size)

    def cos(a, b):
        a, b = np.asarray(a).ravel(), np.asarray(b).ravel()
        return float(a @ b / (np.linalg.norm(a) * np.linalg.norm(b)))

    out = {
        "fen": FEN, "run": RUN, "config": {k: getattr(c, k) for k in ("width", "layers", "heads", "mlp", "templates", "move_rank")},
        "detail_layers": list(DETAIL),
        "tokens": [int(t) for t in sq], "castle": int(castle), "ep": int(ep),
        "embed": {"piece": rnd(np.array(e_piece)), "square": rnd(np.array(e_square)),
                  "castle": rnd(np.array(e_castle)), "ep": rnd(np.array(e_ep)), "sum": rnd(embed_sum)},
        "layers": layers,
        "final_norm": rnd(np.array(xn[0])),
        "from": rnd(np.array(fr[0])), "to": rnd(np.array(to[0])),
        "logits": rnd(logits, 2), "legal_mask": [int(i) for i in np.flatnonzero(mask)],
        "legal": legal,
        "value": {"pooled": rnd(np.array(pooled[0])), "hidden": rnd(np.array(v_hidden[0])),
                  "logit": round(v_logit, 4), "win": round(float(1 / (1 + np.exp(-v_logit))), 4)},
        "params": groups, "params_total": sum(groups.values()),
        "check": {"max_logit_diff_vs_model": round(diff, 5)},
    }
    # g5's tag vs its starting tag, after each round
    g5 = chess.G5
    start = embed_sum[g5]
    out["g5_similarity"] = [round(cos(start, np.array(L["resid"])[g5]), 4) for L in layers]
    tags = [embed_sum[g5]] + [np.array(L["resid"])[g5] for L in layers]
    out["g5_step_similarity"] = [round(cos(a, b), 4) for a, b in zip(tags, tags[1:])]
    out["g5_length"] = [round(float(np.linalg.norm(t)), 1) for t in tags]
    os.makedirs("lab", exist_ok=True)
    with open(OUT, "w") as f:
        json.dump(out, f, separators=(",", ":"))
    print(f"wrote {OUT}: {os.path.getsize(OUT) / 1e6:.2f} MB, {len(legal)} legal moves, "
          f"top {legal[0]['san']} {legal[0]['p']:.3f}, win {out['value']['win']:.3f}, params {out['params_total']}")
    print("g5 cos to start:", out["g5_similarity"])
    print("g5 cos to previous round:", out["g5_step_similarity"])
    print("g5 tag length:", out["g5_length"])
    print("params:", groups)


if __name__ == "__main__":
    main()
