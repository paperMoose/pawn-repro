"""A small lookahead on top of Pawn: use the move head to pick candidates, the value head to judge them.

depth 1: try our top-k moves, ask the value head who's winning after each, play the best.
depth 2: also let the opponent answer with their top-k replies and assume they pick the one worst for us.
"""

import chess
import numpy as np

from pawn.board import index_to_move
from pawn.engine import Engine


def terminal(b):
    """Win chance for the side to move if the game is over, else None."""
    if b.is_checkmate():
        return 0.0
    if b.is_stalemate() or b.is_insufficient_material():
        return 0.5
    return None


class SearchEngine(Engine):
    def __init__(self, model, k=5, depth=1, batch=4096):
        super().__init__(model)
        self.k, self.depth, self.batch = k, depth, batch

    def _eval(self, boards):
        """evaluate() in chunks, so big searches don't build one huge batch."""
        if not boards:
            return np.zeros((0, 4096)), np.zeros(0)
        out = [self.evaluate(boards[i : i + self.batch]) for i in range(0, len(boards), self.batch)]
        return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])

    def _top(self, board, logits):
        order = np.argsort(-logits)[: self.k]
        return [index_to_move(board, int(i)) for i in order if np.isfinite(logits[i])]

    def best_moves(self, boards):
        logits, _ = self._eval(boards)
        cands = [self._top(b, l) for b, l in zip(boards, logits)]
        children = []
        for b, ms in zip(boards, cands):
            for m in ms:
                c = b.copy(stack=False)
                c.push(m)
                children.append(c)
        scores = self._score_children(children)  # win chance for us after each candidate
        out, j = [], 0
        for ms in cands:
            s = scores[j : j + len(ms)]
            out.append(ms[int(np.argmax(s))])
            j += len(ms)
        return out

    def _score_children(self, children):
        """Our win chance after each candidate move. The opponent is to move in each child."""
        term = [terminal(c) for c in children]
        live = [i for i, t in enumerate(term) if t is None]
        scores = np.array([1.0 - t if t is not None else 0.0 for t in term])
        if not live:
            return scores
        logits, v = self._eval([children[i] for i in live])
        if self.depth == 1:
            scores[live] = 1.0 - v
            return scores
        # depth 2: opponent tries its top-k replies; we judge each resulting position (our move again)
        grand, owner = [], []
        for n, i in enumerate(live):
            for m in self._top(children[i], logits[n]):
                g = children[i].copy(stack=False)
                g.push(m)
                grand.append(g)
                owner.append(i)
        gterm = [terminal(g) for g in grand]
        glive = [n for n, t in enumerate(gterm) if t is None]
        gv = np.array([t if t is not None else 0.0 for t in gterm])
        if glive:
            _, vv = self._eval([grand[n] for n in glive])
            gv[glive] = vv
        worst = {}
        for i, val in zip(owner, gv):
            worst[i] = min(worst.get(i, 1.0), val)
        for i in live:
            scores[i] = worst[i]
        return scores
