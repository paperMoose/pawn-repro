#!/bin/bash
# Wait for the eval dump, prep 180M positions, train the full model.
set -euo pipefail
cd "$(dirname "$0")"
EXPECTED=22553228074
until [ "$(stat -f %z data/lichess_db_eval.jsonl.zst)" -ge "$EXPECTED" ] && ! pgrep -f "curl.*lichess_db_eval" >/dev/null; do sleep 60; done
echo "download complete $(date)"
zstd -t data/lichess_db_eval.jsonl.zst
zstd -dc data/lichess_db_eval.jsonl.zst | uv run prep.py --limit 180000000 --out data/shards
echo "prep complete $(date)"
uv run train.py --name pawn1m_180m --data data/shards --eval-every 10000 --puzzles-every 25000
