"""Encoder-only transformer over 64 squares with Geometric Attention Bias.

Blocks run in bfloat16 (weights cast on the fly, fp32 master copies).
Embeddings and heads stay in float32: move logits grow past 100, where
bfloat16 only has integer resolution.
"""

import json
import os
from dataclasses import asdict, dataclass

import mlx.core as mx
import mlx.nn as nn
from mlx.utils import tree_flatten

BF16 = mx.bfloat16


@dataclass
class Config:
    width: int = 96
    layers: int = 8
    heads: int = 4
    mlp: int = 208
    gab: bool = True
    templates: int = 16
    gab_squeeze: int = 4  # per-square channels kept when compressing the board
    gab_hidden: int = 32
    gab_static: bool = False  # True: a fixed learned template mix per layer and head, no board reader
    gab_norm: bool = False  # True: LayerNorm after the board reader's hidden layer and after the mix (as in the original Pawn)
    move_rank: int = 32


def lin(layer, x):
    return x @ layer.weight.astype(x.dtype).T


class RMSNorm(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.weight = mx.ones((dim,))

    def __call__(self, x):
        return mx.fast.rms_norm(x, self.weight.astype(x.dtype), 1e-6)


class GAB(nn.Module):
    """Compress the board to a small vector, use it to mix shared bias templates per head."""

    def __init__(self, c: Config):
        super().__init__()
        self.heads, self.t, self.static = c.heads, c.templates, c.gab_static
        if c.gab_static:
            self.static_mix = mx.random.normal((c.heads, c.templates)) * 0.1
            return
        self.squeeze = nn.Linear(c.width, c.gab_squeeze, bias=False)
        self.hidden = nn.Linear(64 * c.gab_squeeze, c.gab_hidden, bias=False)
        self.mix = nn.Linear(c.gab_hidden, c.heads * c.templates, bias=False)
        self.mix.weight = self.mix.weight * 0.1
        if c.gab_norm:
            self.norm1 = nn.LayerNorm(c.gab_hidden)
            self.norm2 = nn.LayerNorm(c.templates)

    def __call__(self, x, templates):
        B = x.shape[0]
        if self.static:
            w = mx.broadcast_to(self.static_mix.astype(x.dtype), (B, self.heads, self.t))
            t = templates.astype(x.dtype).reshape(self.t, 64 * 64)
            return (w @ t).reshape(B, self.heads, 64, 64)
        z = lin(self.squeeze, x).reshape(B, -1)
        z = nn.silu(lin(self.hidden, z))
        if "norm1" in self:
            z = self.norm1(z).astype(x.dtype)
        w = lin(self.mix, z).reshape(B, self.heads, self.t)
        if "norm2" in self:
            w = self.norm2(w).astype(x.dtype)
        t = templates.astype(x.dtype).reshape(self.t, 64 * 64)
        return (w @ t).reshape(B, self.heads, 64, 64)


class Block(nn.Module):
    def __init__(self, c: Config):
        super().__init__()
        d, self.h = c.width, c.heads
        self.hd = d // c.heads
        self.norm1 = RMSNorm(d)
        self.qkv = nn.Linear(d, 3 * d, bias=False)
        self.q_norm = RMSNorm(self.hd)
        self.k_norm = RMSNorm(self.hd)
        self.out = nn.Linear(d, d, bias=False)
        self.out.weight = mx.zeros_like(self.out.weight)
        self.norm2 = RMSNorm(d)
        self.gate = nn.Linear(d, c.mlp, bias=False)
        self.up = nn.Linear(d, c.mlp, bias=False)
        self.down = nn.Linear(c.mlp, d, bias=False)
        self.down.weight = mx.zeros_like(self.down.weight)
        self.gab = GAB(c) if c.gab else None

    def __call__(self, x, templates, record=None):
        B = x.shape[0]
        h = self.norm1(x)
        q, k, v = mx.split(lin(self.qkv, h).reshape(B, 64, 3, self.h, self.hd), 3, axis=2)
        q, k, v = (t.squeeze(2).transpose(0, 2, 1, 3) for t in (q, k, v))
        q, k = self.q_norm(q), self.k_norm(k)
        bias = self.gab(h, templates) if self.gab is not None else None
        if record is None:
            a = mx.fast.scaled_dot_product_attention(q, k, v, scale=self.hd**-0.5, mask=bias)
        else:  # inspection path: same math, but keep the attention weights
            s = (q @ k.transpose(0, 1, 3, 2)) * self.hd**-0.5
            if bias is not None:
                s = s + bias
            w = mx.softmax(s.astype(mx.float32), axis=-1)
            a = w.astype(q.dtype) @ v
            record.append({"attn": w, "gab": None if bias is None else bias.astype(mx.float32)})
        x = x + lin(self.out, a.transpose(0, 2, 1, 3).reshape(B, 64, -1))
        h = self.norm2(x)
        return x + lin(self.down, nn.silu(lin(self.gate, h)) * lin(self.up, h))


class Pawn(nn.Module):
    def __init__(self, c: Config = Config()):
        super().__init__()
        self.config = c
        d = c.width
        self.piece_embed = nn.Embedding(13, d)
        self.pos_embed = nn.Embedding(64, d)
        self.castle_embed = nn.Embedding(16, d)
        self.ep_embed = nn.Embedding(9, d)
        for e in (self.piece_embed, self.pos_embed, self.castle_embed, self.ep_embed):
            e.weight = e.weight * 0.02
        self.templates = mx.random.normal((c.templates, 64, 64)) * 0.02 if c.gab else None
        self.blocks = [Block(c) for _ in range(c.layers)]
        self.norm = RMSNorm(d)
        self.move_from = nn.Linear(d, c.move_rank, bias=False)
        self.move_to = nn.Linear(d, c.move_rank, bias=False)
        self.value1 = nn.Linear(d, 32)
        self.value2 = nn.Linear(32, 1)

    def __call__(self, sq, meta, record=None):
        """sq: (B,64) int, meta: (B,2) int -> move logits (B,4096), value logit (B,)."""
        x = self.piece_embed(sq) + self.pos_embed.weight
        x = x + (self.castle_embed(meta[:, 0]) + self.ep_embed(meta[:, 1]))[:, None, :]
        x = x.astype(BF16)
        for b in self.blocks:
            x = b(x, self.templates, record)
        x = self.norm(x.astype(mx.float32))
        f, t = self.move_from(x), self.move_to(x)
        logits = (f @ t.transpose(0, 2, 1)).reshape(-1, 4096) * (self.config.move_rank**-0.5)
        v = self.value2(nn.silu(self.value1(x.mean(axis=1)))).squeeze(-1)
        return logits, v


def num_params(model):
    return sum(v.size for _, v in tree_flatten(model.parameters()))


def save(model, path):
    os.makedirs(path, exist_ok=True)
    model.save_weights(os.path.join(path, "weights.safetensors"))
    with open(os.path.join(path, "config.json"), "w") as f:
        json.dump(asdict(model.config), f)


def load(path):
    with open(os.path.join(path, "config.json")) as f:
        model = Pawn(Config(**json.load(f)))
    model.load_weights(os.path.join(path, "weights.safetensors"))
    return model
