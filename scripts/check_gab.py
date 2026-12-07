"""Is each layer's GAB alive? Usage: uv run scripts/check_gab.py runs/<name>/<ckpt> [...]"""
import sys
import mlx.core as mx
import numpy as np
from pawn import model as M

stats = []
orig = M.GAB.__call__


def spy(self, x, templates):
    z = M.lin(self.squeeze, x).reshape(x.shape[0], -1)
    pre = M.lin(self.hidden, z)
    w = M.lin(self.mix, M.nn.silu(pre))
    stats.append((np.array(pre.astype(mx.float32)), np.array(w.astype(mx.float32))))
    return orig(self, x, templates)


M.GAB.__call__ = spy
val = np.load("data/shards/val.npz")
idx = np.arange(4096)
sq, meta = mx.array(val["sq"][idx].astype(np.int32)), mx.array(val["meta"][idx].astype(np.int32))

for path in sys.argv[1:]:
    stats.clear()
    model = M.load(path)
    model(sq, meta)
    mx.eval(model.parameters())
    print(f"\n{path}")
    print("layer  mean pre-act  units ever on (of 32)  how much the bias changes with the board")
    for i, (pre, w) in enumerate(stats):
        alive = int((pre > -3).any(axis=0).sum())
        print(f"  {i + 1}    {pre.mean():9.1f}      {alive:5d}                 {w.std(axis=0).mean():.4f}")
