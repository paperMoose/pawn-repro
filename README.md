# pawn-repro

A clean-room reimplementation of [Pawn](https://github.com/d3xvn/pawn), a 0.94M-parameter chess transformer that picks a move from a single look at the board, with no search. It was built from the original README alone, trained on an M3 Max with MLX, and then compared against the original's published weights.

| | Training positions | DeepMind puzzles solved |
|---|---|---|
| Original Pawn | 180M | 74.6% |
| This reimplementation | 180M | 74.3% |

With 10,000 puzzles, chance alone moves a score by about ±0.4 points, so the reproduction matches.

## What I found

The reimplementation matched the headline number while one of its parts had quietly stopped working.

Pawn uses **Geometric Attention Bias (GAB)**: 16 learned 64×64 maps of chess geometry (diagonals, files, knight jumps, and so on), plus a small "board reader" in each layer that blends the maps differently for each position. In this reimplementation the board reader **died during training**. Its hidden units were pushed so far negative that they stopped passing any signal, and every position ended up with the same blend. The score didn't show it.

The original doesn't do this. Its board reader has LayerNorms that the README doesn't mention. Switching this version's board reader from the Muon optimizer to AdamW keeps it alive, so the working explanation is that, without those LayerNorms, Muon drives the units into a dead zone they can't recover from. A run that adds just the LayerNorms is testing that.

The other result: **the board-dependent part of GAB is worth very little.** Locking the blend to its average costs 0.02 points in my collapsed model and 0.33 points in the original (borderline significant). The fixed maps do almost all of GAB's work.

Full numbers, methods and caveats are in **[FINDINGS.md](FINDINGS.md)**.

## Layout

| Path | What |
|---|---|
| `pawn/` | Board encoding, model, batched engine and puzzle scoring |
| `prep.py` | Lichess evaluation dump → training shards (soft move targets from Stockfish's top-5 lines) |
| `train.py` | Training: Muon for block matrices, AdamW for the rest, warm-up / constant / linear decay |
| `scripts/` | GAB health check, freeze ablation, checks on the original weights, lesson data export |
| `exp_*.sh` | The experiments in FINDINGS.md, as run |
| `lab.py`, `lab.html` | A local lab for running and comparing experiments, an X-ray of attention on real puzzles, and a Play page |
| `lesson-*.html` | Interactive lessons: gradient descent, how GAB's numbers are learned, what GAB does |

## Running it

Requires Apple silicon and [uv](https://docs.astral.sh/uv/).

```bash
uv sync
# 1. Data: the Lichess evaluation dump (~22.6 GB) and DeepMind's puzzle set
curl -L -o data/lichess_db_eval.jsonl.zst https://database.lichess.org/lichess_db_eval.jsonl.zst
#    data/puzzles.csv: the puzzles file from google-deepmind/searchless_chess
# 2. Prepare 180M positions (puzzle positions are excluded from training)
zstd -dc data/lichess_db_eval.jsonl.zst | uv run prep.py --limit 180000000 --out data/shards
# 3. Train (about 5.7 hours on an M3 Max)
uv run train.py --name pawn1m_180m --data data/shards
# 4. Look around: experiments, X-ray, play, lessons
uv run lab.py   # http://localhost:8800
```

## Credits

- [Pawn](https://github.com/d3xvn/pawn) by Deven Joshi: the design being reproduced.
- GAB comes from [Chessformer](https://arxiv.org/abs/2605.19091).
- Training data: the [Lichess evaluation database](https://database.lichess.org/#evals). Puzzles: [DeepMind's searchless_chess](https://github.com/google-deepmind/searchless_chess).
- Chess pieces: the "cburnett" set by Colin M.L. Burnett (GPLv2+), see `static/pieces/README.md`.
