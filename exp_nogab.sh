#!/bin/bash
# After the overnight queue: train with no GAB at all (1M, 20M positions), compare with gabopt_20m_muon_s0.
until grep -q "ALL DONE" exp_overnight.log 2>/dev/null; do sleep 60; done
uv run train.py --data data/shards --limit 20000000 --name sweep_nogab --config '{"gab": false}' --eval-every 100000 --puzzles-every 1000000 > runs/sweep_nogab.out 2>&1
echo ALL DONE
