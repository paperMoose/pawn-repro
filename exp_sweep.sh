#!/bin/bash
# One knob at a time, 20M positions each, compared with gabopt_20m_muon_s0 (seed 0, 67.98%).
set -e
while pgrep -f exp_scaling.sh >/dev/null; do sleep 60; done
run() { local name=$1; shift; uv run train.py --data data/shards --limit 20000000 --name "$name" --eval-every 100000 --puzzles-every 1000000 "$@" > "runs/$name.out" 2>&1; }
run sweep_lr_half --muon-lr 0.01 --adam-lr 0.0015
run sweep_lr_double --muon-lr 0.04 --adam-lr 0.006
run sweep_templates_8 --config '{"templates": 8}'
run sweep_templates_32 --config '{"templates": 32}'
run sweep_gab_static --config '{"gab_static": true}'
echo ALL DONE
