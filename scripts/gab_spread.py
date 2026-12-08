"""How much each layer's GAB bias changes between boards. Usage: PYTHONPATH=. uv run scripts/gab_spread.py runs/<name>/final [...]"""
import sys, numpy as np, mlx.core as mx
from pawn import model as M
out = []; orig = M.GAB.__call__
def spy(self, x, t):
    b = orig(self, x, t); out.append(np.array(b.astype(mx.float32))); return b
M.GAB.__call__ = spy
val = np.load("data/shards/val.npz"); idx = np.arange(2048)
sq, meta = mx.array(val["sq"][idx].astype(np.int32)), mx.array(val["meta"][idx].astype(np.int32))
for p in sys.argv[1:]:
    out.clear(); m = M.load(p); mx.eval(m(sq, meta))
    r = [np.sqrt(((b - b.mean(0))**2).mean()) / np.sqrt((b.mean(0)**2).mean()) for b in out]
    print(p, " ".join(f"{x*100:.1f}%" for x in r))
