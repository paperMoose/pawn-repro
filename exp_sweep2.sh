#!/bin/bash
# Does the original's LayerNorm keep the board reader alive under Muon? Same recipe as gabopt_20m_muon_s0 plus gab_norm.
set -e
while pgrep -f exp_sweep.sh >/dev/null || pgrep -f exp_scaling.sh >/dev/null; do sleep 60; done
uv run train.py --data data/shards --limit 20000000 --name sweep_gab_norm --config '{"gab_norm": true}' --eval-every 100000 --puzzles-every 1000000 > runs/sweep_gab_norm.out 2>&1
echo ALL DONE
