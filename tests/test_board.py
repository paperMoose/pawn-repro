import random

import chess

from pawn.board import encode_fen, index_to_move, legal_mask, move_index


def random_boards(n, seed=0):
    rng = random.Random(seed)
    out = []
    while len(out) < n:
        b = chess.Board()
        for _ in range(rng.randint(0, 120)):
            moves = list(b.legal_moves)
            if not moves:
                break
            b.push(rng.choice(moves))
        if not b.is_game_over():
            out.append(b)
    return out


def test_start_position_symmetric():
    w, wc, we = encode_fen(chess.STARTING_FEN)
    b = chess.Board()
    b.push_san("Nf3")
    b.push_san("Nf6")
    b.push_san("Ng1")
    b.push_san("Ng8")
    b.turn = chess.BLACK  # same position, black to move
    bl, bc, be = encode_fen(b.fen())
    assert (w == bl).all() and wc == bc == 15 and we == be == 0
    assert w[4] == 6 and w[60] == 12 and w[8] == 1 and w[48] == 7


def test_move_roundtrip_and_uniqueness():
    for b in random_boards(2000):
        black = b.turn == chess.BLACK
        seen = {}
        for m in b.legal_moves:
            idx = move_index(m.uci(), black)
            back = index_to_move(b, idx)
            if m.promotion in (None, chess.QUEEN):
                assert back == m, (b.fen(), m, back)
                assert idx not in seen
                seen[idx] = m
        assert legal_mask(b).sum() == len(seen)


def test_castling_and_ep_from_mover_view():
    sq, c, ep = encode_fen("r3k2r/8/8/3pP3/8/8/8/R3K2R w Kq d6 0 1")
    assert c == 1 + 8 and ep == 4
    sq, c, ep = encode_fen("r3k2r/8/8/8/3Pp3/8/8/R3K2R b Kq d3 0 1")
    assert c == 2 + 4 and ep == 4
    assert sq[4] == 6  # our (black) king on e1 after mirroring
