#!/bin/bash
# Second-instance replay on ports 8041/8040 with the controller on 8080, so it
# can run beside another dual-engine experiment on a different card.
set -u
LIMIT="$1"
TAG="$2"
CONC="${3:-12}"
source /opt/a5-sdk/set_env.sh >/dev/null 2>&1 || true
B=/mnt/sfs_turbo/z00947673/zzy_opt
S=/mnt/sfs_turbo/z00947673/zzy_spike
OUT=$B/$TAG
rm -rf "$OUT"
mkdir -p "$OUT"
export TMPDIR=$B/tmp
/opt/a5-python/bin/python "$S/_replay_hint_imgfix.py" \
  --traces /mnt/sfs_turbo/z00947673/traces/e5b_dual49 \
  --llm http://127.0.0.1:8041 --vlm http://127.0.0.1:8040 \
  --hint http://127.0.0.1:8080/hint \
  --concurrency "$CONC" --jitter 20 --limit "$LIMIT" \
  --temperature 1.0 --top-k 20 --top-p 0.95 \
  --out "$OUT" > "$B/$TAG.log" 2>&1
echo DONE > "$B/$TAG.status"
