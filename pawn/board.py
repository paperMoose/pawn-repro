"""Board encoding and move indexing.

Everything is seen from the side to move. When Black is to move the board is
mirrored vertically (square ^ 56) and piece colours are swapped, so the model
always plays "up the board" as White.

Squares: a1=0 ... h8=63. Piece ids: 0 empty, 1-6 our P N B R Q K, 7-12 theirs.
Move index: from * 64 + to, in the mirrored frame. Promotions share the slot of
the plain from/to pair and are always played as queen.
"""

import math

import chess
import numpy as np

PIECES = "PNBRQK"
NUM_MOVES = 4096


def square(name: str) -> int:
    return (ord(name[1]) - 49) * 8 + (ord(name[0]) - 97)


def encode_fen(fen: str):
    """FEN -> (squares[64] uint8, castling 0-15, en passant 0-8)."""
    parts = fen.split()
    placement, side, castling, ep = parts[0], parts[1], parts[2], parts[3]
    black = side == "b"
    sq = np.zeros(64, dtype=np.uint8)
    rank, file = 7, 0
    for c in placement:
        if c == "/":
            rank -= 1
            file = 0
        elif c.isdigit():
            file += int(c)
        else:
            white = c.isupper()
            piece = PIECES.index(c.upper()) + 1
            ours = white != black
            s = rank * 8 + file
            if black:
                s ^= 56
            sq[s] = piece if ours else piece + 6
            file += 1
    us, them = ("kq", "KQ") if black else ("KQ", "kq")
    c_idx = (
        (us[0] in castling) * 1
        + (us[1] in castling) * 2
        + (them[0] in castling) * 4
        + (them[1] in castling) * 8
    )
    ep_idx = 0 if ep == "-" else ord(ep[0]) - 96
    return sq, c_idx, ep_idx


def move_index(uci: str, black: bool) -> int:
    f, t = square(uci[0:2]), square(uci[2:4])
    if black:
        f ^= 56
        t ^= 56
    return f * 64 + t


def index_to_move(board: chess.Board, idx: int) -> chess.Move:
    f, t = divmod(idx, 64)
    if board.turn == chess.BLACK:
        f ^= 56
        t ^= 56
    promo = None
    p = board.piece_at(f)
    if p and p.piece_type == chess.PAWN and chess.square_rank(t) in (0, 7):
        promo = chess.QUEEN
    return chess.Move(f, t, promotion=promo)


def legal_mask(board: chess.Board) -> np.ndarray:
    mask = np.zeros(NUM_MOVES, dtype=bool)
    black = board.turn == chess.BLACK
    for m in board.legal_moves:
        mask[move_index(m.uci(), black)] = True
    return mask


def win_prob(cp=None, mate=None) -> float:
    """Lichess centipawn -> win probability, from the perspective the score is given in."""
    if mate is not None:
        return 1.0 if mate > 0 else 0.0
    return 1.0 / (1.0 + math.exp(-0.00368208 * cp))
