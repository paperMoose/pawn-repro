# Findings

Clean-room reimplementation of [d3xvn/pawn](https://github.com/d3xvn/pawn), built from its README only, trained in MLX on an M3 Max.

## 1. The reproduction matches

| Run | Training positions | Puzzles solved | Author's number |
|---|---|---|---|
| `abl_2m` | 2M | 52.1% | 52.3% |
| `pawn1m_180m` | 180M | 74.3% | 74.6% |

Puzzles are the 10,000-puzzle DeepMind set: replay the setup move, then the model has to find the whole solution line (any checkmate counts). With 10,000 puzzles, chance alone moves a score by about ±0.4 points, so both gaps are noise.

The full run took 5.7 hours at about 8,700 positions/sec. Solved rate by puzzle rating:

| Rating | 400–799 | 800–1199 | 1200–1599 | 1600–1999 | 2000–2399 | 2400–2799 |
|---|---|---|---|---|---|---|
| Solved | 98% | 94% | 84% | 65% | 36% | 13% |

Puzzle score during training: 66.2% at 26M positions, 68.9% at 51M, 70.5% at 77M, 70.8% at 102M, 71.4% at 128M, 72.2% at 154M, 74.0% at 179M, 74.3% final. The last jump comes from the final learning-rate cooldown.

## 2. GAB stops reading the board

GAB (Geometric Attention Bias) has two parts:

- **16 shared templates.** Each one is a 64×64 map saying how much each square should attend to each other square. They are learned, and they turn out to be real chess geometry. Matching each template against simple relations gives diagonals, same file, same rank, knight jumps, and next-door squares. One template correlates with knight jumps at 0.55 in the 2M model.
- **A board reader.** In every layer, a small network (squeeze → 32 hidden units → mix) looks at the current board and picks how much of each template to use, separately for each of the 4 heads.

In our runs, the board reader dies while the templates stay:

| Model | Layer 1 | Layers 2–8: hidden units that ever switch on (of 32) | How much the mix changes from board to board |
|---|---|---|---|
| 2M | 0 units | 6–28 | 0.26–0.84 |
| 180M | 0 units | 1 each | 0.003–0.011 |

The method is `scripts/check_gab.py`. It runs 4,096 validation positions. A unit counts as on if its input ever goes above −3; below that, SiLU outputs almost zero and passes back almost no gradient. Variation is the standard deviation of the mix weights across positions, averaged over heads and templates.

Layer 1 is dead in both models, with pre-activations of −200 to −430. Across the saved 180M checkpoints (`runs/pawn1m_180m/history`), most of the collapse had already happened by 30M positions. Layer 8 held on longest and died during the final learning-rate decay, after about 150M positions.

## 3. Experiment 1: freezing the board reader costs nothing at 180M

`scripts/freeze_gab.py` scores three versions of the same weights:

- **normal**: as trained.
- **frozen**: each layer and head uses its average mix (over 16K positions) for every board. The geometry is kept and the board-reading is removed.
- **off**: no GAB bias at all.

| Model | Version | Puzzles | Move loss | Top-1 | Puzzles gained / lost vs normal |
|---|---|---|---|---|---|
| 2M | normal | 52.07% | 1.9296 | 43.97% | |
| 2M | frozen | 51.35% | 1.9425 | 43.61% | 176 / 248 |
| 2M | off | 4.01% | 7.4241 | 1.95% | 111 / 4917 |
| 180M | normal | 74.32% | 1.6680 | 52.60% | |
| 180M | frozen | 74.30% | 1.6681 | 52.58% | 33 / 35 |
| 180M | off | 1.74% | 9.8886 | 2.93% | 20 / 7278 |

Reading it:

- **At 180M, board-reading contributes nothing measurable.** Freezing it flips 68 of 10,000 puzzles, split 33/35 (McNemar χ² = 0.06), and loss moves in the fourth decimal.
- **At 2M it still mattered a little.** Freezing costs 0.7 points (248 lost vs 176 gained, McNemar χ² = 12.2, p ≈ 0.0005).
- **The fixed geometry carries a lot of weight.** Removing GAB after training wrecks the model. This is not the same as training without GAB (that was the original ablation). The model was built around the bias, so taking it away puts it far outside anything it saw in training.

So, in this reimplementation, the full-scale model ends up using GAB as a fixed set of learned geometry maps. The board-dependent part trains itself away.

## 4. Experiment 2: does Muon kill it? Yes, and it doesn't matter

**Hypothesis.** GAB's weights are 2D matrices inside `blocks.*`, so they get Muon updates along with the rest of the layer. Muon's step size doesn't shrink when the gradient is small. Once a unit's input drifts negative it gets almost no gradient back and can't recover.

**Test.** Same recipe, but `--gab-opt adam` moves GAB's `squeeze`, `hidden`, and `mix` weights to AdamW. Everything else stays the same. Runs: 2M × 2 seeds per arm (`abl_2m` is Muon seed 0), then a 20M pair. Script: `exp_gab_opt.sh`.

### 2M results

Board-reader health per layer (`check_gab.py`). Each cell shows units ever on (of 32) / mean pre-activation:

| Run | L1 | L2 | L3 | L4 | L5 | L6 | L7 | L8 | Units on, total | Puzzles |
|---|---|---|---|---|---|---|---|---|---|---|
| Muon, seed 0 (`abl_2m`) | 0 / −204 | 20 / −5.5 | 8 / −8.4 | 6 / −12.5 | 28 / −5.1 | 12 / −9.1 | 13 / −8.9 | 17 / −10.0 | 104 | 52.07% |
| Muon, seed 1 | 2 / −22 | 19 / −4.9 | 17 / −6.4 | 12 / −9.7 | 7 / −11.7 | 9 / −11.5 | 20 / −8.0 | 5 / −12.2 | 91 | 51.14% |
| AdamW, seed 0 | 29 / −4.4 | 28 / −3.1 | 32 / −1.3 | 25 / −2.7 | 29 / −2.0 | 31 / −2.1 | 26 / −4.8 | 32 / −3.5 | 232 | 51.81% |
| AdamW, seed 1 | 32 / −5.7 | 20 / −3.2 | 25 / −2.9 | 24 / −2.9 | 32 / −1.9 | 25 / −3.9 | 30 / −1.8 | 32 / −2.4 | 240 | 53.03% |

- **On AdamW the board reader stays alive.** Both seeds keep 20–32 units per layer, layer 1 included, and pre-activations sit near zero instead of drifting to −5 to −200. Under Muon, layer 1 died in one seed and nearly died in the other.
- **The puzzle score doesn't settle anything yet.** AdamW averages 52.4% and Muon 51.6%. The gap of 0.8 points is smaller than the gap between two seeds of the same arm (up to 1.2 points).
- So at 2M, Muon looks like the cause of the dying. Whether a live board reader actually helps the score has to come from the longer runs, since the 180M collapse happened somewhere between 2M and 30M positions.

### 20M results

One seed per arm, 20M positions each.

| Run | Units on per layer (L1–L8) | Units on, total | Recipe variation (L2–8) | Puzzles | Move loss |
|---|---|---|---|---|---|
| Muon | 0, 1, 1, 5, 3, 2, 1, 1 | 14 | 0.04–0.12 | 67.98% | 1.7554 |
| AdamW | 32, 16, 27, 20, 30, 23, 27, 29 | 204 | 0.13–0.29 | 67.90% | 1.7546 |

Freeze ablation on both (`runs/exp_freeze_gab_20m.json`):

| Run | Normal | Recipe locked | Puzzles gained / lost |
|---|---|---|---|
| Muon | 67.98% | 67.95% | 94 / 97 |
| AdamW | 67.90% | 67.00% | 158 / 248 (McNemar χ² ≈ 20) |

Reading it:

- **Muon kills the board reader.** By 20M the Muon run looks like the 180M model: layer 1 dead, about one unit left per layer. On AdamW it stays alive. This matches both 2M seeds.
- **A live board reader gets used.** Locking the AdamW model's recipe costs 0.9 points. That model depends on its board reader in a way the Muon model doesn't.
- **But it doesn't make the model better.** Both arms land at the same score (67.98% vs 67.90%) and the same loss. The Muon model makes up for the dead reader elsewhere.

### Conclusion

In this reimplementation, Muon kills GAB's board reader early in training (mostly before 20M positions). The loss costs nothing, because a model with a working reader scores the same. What GAB needs is the learned templates and a fixed blend per layer and head. The board reader is about 85K weights (9% of the model) that can probably be replaced by 2K fixed recipe weights.

Next test: train a "static GAB" with learned templates and a learned, board-independent recipe per layer and head, then compare it to the full model at 20M.

## Caveats

- This is a reimplementation from the README, not the author's code. Initialization, the SiLU in the board reader, and the exact optimizer split are my reading of the description. The collapse may not happen in the original.
- The 2M → 180M comparison is two different runs. The 180M checkpoints only start at 30M positions, so the early part of the collapse wasn't observed directly.
- "Off" is a post-hoc removal, not a retrained ablation.

## 5. The original Pawn doesn't collapse

After the reproduction was done, I read the original code (github.com/d3xvn/pawn) and ran the same checks on its published weights with `scripts/check_original_gab.py`. That script uses the original model code and the same puzzle protocol as the original scorer.

The original's board reader differs from mine in details the README doesn't mention. It averages channels instead of compressing them with learned weights, uses GELU with biases, and has a **LayerNorm after the hidden layer and after the mix**. Mine had no normalisation.

How much the GAB bias changes between boards (relative to the average-board bias), per layer:

| Model | L1 | L2–8 |
|---|---|---|
| Original, 180M (published weights) | 12% | 5–12% |
| Mine, 180M, Muon | 0% | 0.4–1.4% |
| Mine, 20M, Muon | 0% | 3–8% |
| Mine, 20M, AdamW | (large, small base) | 5–14% |

In the original, 31–32 of 32 hidden units stay on in every layer.

Freeze ablation on the original (`runs/original_gab_check.json`):

| Version | Puzzles | Gained / lost vs normal |
|---|---|---|
| Normal | 74.64% | |
| Recipe locked to average | 74.31% | 137 / 170 (McNemar χ² ≈ 3.6, p ≈ 0.06) |
| GAB removed | 2.43% | 30 / 7251 |

### Revised conclusion

- **The collapse is a property of my reimplementation, not of Pawn.** The original keeps its board reader alive under the same optimizer.
- **Best explanation, under test: the LayerNorms.** They re-centre the board reader's numbers on every position, which should stop Muon from pushing units into the dead zone. Run `sweep_gab_norm` adds just those two LayerNorms to my version, still on Muon.
- **The board reader is worth very little in either implementation.** Locking the original's recipe costs 0.33 points (borderline), and in my AdamW run it cost 0.9 points with no gain in overall score. The fixed maps do almost all of GAB's work.
- **This is the lesson about reproductions:** a description that leaves out one normalisation layer produced a model that hit the headline number while one of its components silently died.

## 6. Scaling: bigger models on the same 20M positions

Same data, schedule and seed. Only width, layers and MLP size change (`exp_scaling.sh`).

| Model | Parameters | Val move loss | Puzzles | Training time |
|---|---|---|---|---|
| scale_0.4m | 406K | 1.839 | 61.2% | 0.35h |
| gabopt_20m_muon_s0 | 946K | 1.755 | 68.0% | 0.63h |
| scale_2.0m | 1.96M | 1.712 | 72.0% | 1.21h |
| scale_3.5m | 3.49M | 1.681 | 74.0% | 2.21h |

- Bigger keeps helping, with diminishing returns: each doubling of size cuts val loss by about 0.07, then 0.04, then 0.04.
- The 3.5M model trained on 20M positions (74.0%, 2.2h) matches the 1M model trained on 180M positions (74.3%, 5.7h). At this budget, spending compute on model size beats spending it on more data.
- One seed per size. Puzzle scores carry about ±1 point of noise, so lean on the val loss column.

### The 3.5M model on 100M positions

| Model | Parameters | Positions | Val move loss | Puzzles |
|---|---|---|---|---|
| pawn1m_180m | 946K | 180M | 1.668 | 74.3% |
| scale_3.5m | 3.49M | 20M | 1.681 | 74.0% |
| pawn3.5m_100m | 3.49M | 100M | 1.658 | 75.2% |

- Five times the data bought the 3.5M model 0.023 of val loss and about one puzzle point. Its puzzle score climbed 65.9%, 68.0%, 72.7%, 75.2% at the 25K/50K/75K/98K step checks, so most of the gain arrived as the learning rate decayed at the end.
- It is the best model in this repo and edges the original's 74.6%, but the margin is inside one-seed noise. The honest summary is "matches the original, with a model 3.7 times bigger".
- By puzzle rating it solves 98% under 800, 84% at 1200-1599, 38% at 2000-2399 and 13% at 2400+.
- Training took 13.9h because it shared the GPU with another job; alone it would have been about 11h.

## 7. Does GAB matter? The 20M sweep

Every run: 20M positions, same data, schedule and seed as the 946K baseline. One change each (`exp_overnight.sh`, `exp_nogab.sh`).

| Run | What changed | Parameters | Val move loss | Puzzles |
|---|---|---|---|---|
| gabopt_20m_muon_s0 | baseline | 946K | 1.755 | 68.0% |
| sweep_lr_half | half learning rate | 946K | 1.755 | 68.2% |
| sweep_lr_double | double learning rate | 946K | 2.056 | 43.1% |
| sweep_templates_8 | 8 templates | 905K | 1.758 | 67.7% |
| sweep_templates_32 | 32 templates | 1.03M | 2.165 | 36.6% |
| sweep_gab_static | one fixed recipe per head, no board reader | 861K | 1.749 | 69.1% |
| sweep_gab_norm | board reader with the original's two LayerNorms | 947K | 1.745 | 68.9% |
| sweep_nogab | no GAB at all | 795K | 1.796 | 63.7% |

How much the GAB bias changes between boards (`scripts/gab_spread.py`, spread across 2,048 val boards divided by the average bias; a different scale from section 5's table):

| Run | L1 | L2–8 |
|---|---|---|
| baseline | dead (bias is exactly zero) | 5–16% |
| sweep_gab_norm | 15% | 13–22% |

- **GAB matters.** Removing it costs 0.041 val loss and 4.3 puzzle points. That's more than its 150K parameters explain: the scaling runs in section 6 put a 795K model with GAB around 1.77, and the no-GAB model lands at 1.796.
- **The LayerNorms keep the board reader alive.** With them, every layer's bias moves with the board, including layer 1, which is dead in the baseline. This confirms the explanation in section 5.
- **A live board reader doesn't score better than none.** The fixed-recipe run has no board reader at all and ties the LayerNorm run (1.749 vs 1.745, 69.1% vs 68.9%). Both edge the baseline by about one point, inside one-seed noise. What GAB adds here is learned board geometry, the templates themselves. Tuning that geometry to each position adds nothing measurable at this size and budget.
- **Two runs broke during training.** Double learning rate and 32 templates were both still near 2.5 training loss at step 8,000, where the baseline was at 1.79. They didn't recover by the end. That's training instability, not evidence that 32 templates are worse; it would need a lower learning rate or a second seed to say more.
- Half the learning rate ties the baseline, so the default is not too hot.

## 8. A small lookahead on top of Pawn

`pawn/search.py`, scored with `scripts/eval_search.py`. No new training and no Stockfish: the move head picks the candidates and the value head judges the positions.

- **Depth 1:** try Pawn's top k moves, ask the value head who's winning after each, play the best.
- **Depth 2:** also let the opponent answer each with its top k replies, and assume it picks the reply worst for us.

All 10,000 puzzles, same protocol as everywhere else (results in `runs/search_<model>.json`):

| Model | Search | Puzzles | 1600-1999 | 2000-2399 | 2400+ | Time |
|---|---|---|---|---|---|---|
| 1M, 180M positions | none | 74.3% | 65% | 36% | 13% | 2s |
| | depth 1, k=5 | 79.8% | 74% | 49% | 17% | 12s |
| | depth 2, k=3 | 81.5% | 76% | 53% | 24% | 26s |
| | depth 2, k=8 | 82.8% | 78% | 56% | 25% | 125s |
| 3.5M, 100M positions | none | 75.2% | 67% | 38% | 13% | 3s |
| | depth 1, k=5 | 80.3% | 73% | 50% | 19% | 18s |
| | depth 2, k=8 | 83.6% | 79% | 59% | 24% | 237s |

- **Looking one move ahead is worth more than everything else in this file.** Depth 1 adds 5.5 points to the 1M model. Making the model 3.7 times bigger added 1.
- **The gains are on the hard puzzles,** where the answer needs a few moves of calculation. Under 1200 there was little left to gain.
- **Wider barely helps at depth 1** (k=5 and k=10 tie): the right move is almost always in the top 5. Going deeper is what pays.
- **The value head is good enough to search with.** It was trained as a side task, and it still picks out the better of Pawn's candidates often enough to add 8.5 points.
- The 1M model with depth-2 search (82.8%) gets close to DeepMind's 9M searchless model (85.5%). That comparison is no longer like for like: Pawn is now searching.

## 9. One attention head instead of four

Branch `exp-one-head`, `exp_heads.sh`. Same 20M positions, schedule and seed as the baseline; only `heads` changes from 4 to 1, so the single listener gets all 96 numbers instead of four listeners getting 24 each.

| Run | Heads | Parameters | Val move loss | Puzzles |
|---|---|---|---|---|
| gabopt_20m_muon_s0 | 4 | 946K | 1.755 | 68.0% |
| sweep_heads_1 | 1 | 935K | 1.832 | 61.7% |

- One head costs 0.077 val loss and 6.3 puzzle points, more than removing GAB entirely (4.3 points). The parameter count barely changes (only GAB's per-head recipe shrinks), so this is about how the same numbers are organised: four listeners that can each follow a different thread beat one listener with a bigger list.
- The losses are on harder puzzles: 1600-1999 drops from 55% to 44%, and 2000-2399 from 29% to 22%.
- It took 3.4h instead of about 0.6h. Part of that is other work on the machine; part may be that one 96-wide head is slower on MLX's fused attention. Not checked.
