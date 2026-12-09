#!/bin/bash
# One listener per round instead of four. Same 20M positions, schedule and seed as the baseline (gabopt_20m_muon_s0).
cd "$(dirname "$0")"
uv run train.py --data data/shards --name sweep_heads_1 --limit 20000000 --eval-every 100000 --puzzles-every 1000000 --config '{"heads": 1}' > runs/sweep_heads_1.out 2>&1
echo HEADS DONE
