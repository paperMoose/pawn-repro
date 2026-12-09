#!/bin/bash
# Overnight: 3.5M model on 100M positions (~12h), then the rest of the sweep and the LayerNorm test.
while pgrep -f "train.py" >/dev/null; do sleep 30; done
run() { local name=$1; shift; uv run train.py --data data/shards --name "$name" "$@" > "runs/$name.out" 2>&1; }
run pawn3.5m_100m --limit 100000000 --config '{"width": 160, "layers": 12, "mlp": 352}' --eval-every 10000 --puzzles-every 25000
echo OVERNIGHT DONE
s() { run "$1" --limit 20000000 --eval-every 100000 --puzzles-every 1000000 "${@:2}"; }
s sweep_lr_double --muon-lr 0.04 --adam-lr 0.006
s sweep_templates_8 --config '{"templates": 8}'
s sweep_templates_32 --config '{"templates": 32}'
s sweep_gab_static --config '{"gab_static": true}'
s sweep_gab_norm --config '{"gab_norm": true}'
echo ALL DONE
