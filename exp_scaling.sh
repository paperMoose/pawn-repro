#!/bin/bash
# Scaling curve: puzzle score vs model size, all on the same 20M positions, same recipe.
# The 0.95M point is gabopt_20m_muon_s0 (identical recipe).
set -e
run() { uv run train.py --data data/shards --limit 20000000 --name "$1" --config "$2" --eval-every 100000 --puzzles-every 1000000 > "runs/$1.out" 2>&1; }
run scale_0.4m '{"width": 64, "layers": 6, "mlp": 144}'
run scale_2.0m '{"width": 128, "layers": 10, "mlp": 288}'
run scale_3.5m '{"width": 160, "layers": 12, "mlp": 352}'
echo ALL DONE
