#!/bin/bash
# Experiment 2: does Muon kill GAB? Same recipe, GAB weights on Muon vs AdamW.
set -e
run() { uv run train.py --data "$1" --limit "$2" --name "$3" --seed "$4" --gab-opt "$5" --eval-every 100000 --puzzles-every 1000000 > "runs/$3.out" 2>&1; }
run data/shards_2m 0 gabopt_2m_muon_s1 1 muon
run data/shards_2m 0 gabopt_2m_adam_s0 0 adam
run data/shards_2m 0 gabopt_2m_adam_s1 1 adam
run data/shards 20000000 gabopt_20m_muon_s0 0 muon
run data/shards 20000000 gabopt_20m_adam_s0 0 adam
echo ALL DONE
