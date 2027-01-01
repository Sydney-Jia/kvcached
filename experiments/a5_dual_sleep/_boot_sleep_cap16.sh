#!/bin/bash
# Same as c5 (hold5) but with a 3 s hold (L8 dynamic 7-slot cap,
# wake_need 45 GB, wake window 12 s, VALUE_EVICT off) with only the VLM hold
# shortened 10 s -> 5 s. Runs on its own card with ports 8041/8040/8080.
set -u
export KVCACHED_CARD=${KVCACHED_CARD:-6}
TAG="${SLEEP_TAG:-dual_sleep_cap16}"
B=/mnt/sfs_turbo/z00947673/zzy_opt
S=/mnt/sfs_turbo/z00947673/zzy_spike
PY=/opt/a5-python/bin/python
wait_http() { for i in $(seq 1 240); do if curl -sf http://127.0.0.1:"$1"/v1/models >/dev/null; then return 0; fi; sleep 5; done; return 1; }
: > "$B/$TAG.log"
: > "$B/${TAG}_llm.log"
: > "$B/${TAG}_vlm.log"
setsid nohup bash "$S/_llm_dual_sleep_l8p2cap16.sh" >> "$B/${TAG}_llm.log" 2>&1 < /dev/null &
wait_http 8041 || { echo "llm-fail $(date -u)" >> "$B/$TAG.log"; bash "$S/_stop_port.sh" 8041 >> "$B/$TAG.log" 2>&1; exit 1; }
echo "llm-ready $(date -u)" >> "$B/$TAG.log"
setsid nohup bash "$S/_vlm_dual_sleep_p2.sh" >> "$B/${TAG}_vlm.log" 2>&1 < /dev/null &
wait_http 8040 || { echo "vlm-fail $(date -u)" >> "$B/$TAG.log"; bash "$S/_stop_port.sh" 8040 >> "$B/$TAG.log" 2>&1; bash "$S/_stop_port.sh" 8041 >> "$B/$TAG.log" 2>&1; exit 1; }
echo "vlm-ready $(date -u)" >> "$B/$TAG.log"
key=$(grep -o 'physical_device": "[^"]*' "$B/${TAG}_llm.log" | head -1 | sed 's/.*: "//')
echo "key=$key" >> "$B/$TAG.log"
# Only this instance's controller: another dual-engine experiment may be
# running on a different card with its own controller.
pkill -f 'weight_residency_controller[.]py.*:8080' || true
sleep 1
: > "$B/${TAG}_ctl.log"
setsid nohup $PY "$S/weight_residency_controller.py" \
  --engine llm=http://127.0.0.1:8041 \
  --engine vlm=http://127.0.0.1:8040 \
  --sleepable vlm --pressure-from llm \
  --grace-s 2 --hold-s 3 --kv-threshold 0.10 --tick-s 1 \
  --shrink-role llm --device-key "$key" \
  --shrink-target-bytes 12884901888 --shrink-timeout-s 25 \
  --wake-need-bytes 45000000000 --wake-defer-s 5 \
  --wake-window-s 12 \
  --listen 127.0.0.1:8080 >> "$B/${TAG}_ctl.log" 2>&1 < /dev/null &
sleep 2
echo "ctl-ready $(date -u)" >> "$B/$TAG.log"
# The wake file is keyed by sha1(device key)[:12]; pick only this card's file.
DIGEST=$(printf %s "$key" | sha1sum | cut -c1-12)
echo "digest=$DIGEST" >> "$B/$TAG.log"
( for i in $(seq 1 1800); do
    f=/dev/shm/kvcached-native-wake-${DIGEST}.json
    if [ -f "$f" ]; then echo "$(date +%s) 1 $(cat "$f" 2>/dev/null)"; else echo "$(date +%s) 0"; fi
    sleep 2
  done ) > "$B/${TAG}_gate.log" 2>&1 &
GATE_PID=$!
bash "$S/_run_dual_hint_fix_p2.sh" 36 "$TAG" 12
echo "replay-done $(date -u)" >> "$B/$TAG.log"
kill $GATE_PID 2>/dev/null
pkill -9 -f 'weight_residency_controller[.]py.*:8080' 2>/dev/null
bash "$S/_stop_port.sh" 8041 >> "$B/$TAG.log" 2>&1
bash "$S/_stop_port.sh" 8040 >> "$B/$TAG.log" 2>&1
echo "stopped $(date -u)" >> "$B/$TAG.log"
