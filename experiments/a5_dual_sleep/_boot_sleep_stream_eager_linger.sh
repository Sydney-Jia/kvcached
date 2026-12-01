#!/bin/bash
# M1 mechanism test with an eager VLM (no AOT fullgraph for prefill).
set -u
export KVCACHED_CARD=${KVCACHED_CARD:-0}
TAG="${SLEEP_TAG:-dual_sleep_stream_e6}"
B=/mnt/sfs_turbo/z00947673/zzy_opt
S=/mnt/sfs_turbo/z00947673/zzy_spike
PY=/opt/a5-python/bin/python
wait_http() { for i in $(seq 1 240); do if curl -sf http://127.0.0.1:"$1"/v1/models >/dev/null; then return 0; fi; sleep 5; done; return 1; }
: > "$B/$TAG.log"
: > "$B/${TAG}_llm.log"
: > "$B/${TAG}_vlm.log"
setsid nohup bash "$S/_llm_dual_sleep_l8.sh" >> "$B/${TAG}_llm.log" 2>&1 < /dev/null &
wait_http 8031 || { echo "llm-fail $(date -u)" >> "$B/$TAG.log"; bash "$S/_stop_port.sh" 8031 >> "$B/$TAG.log" 2>&1; exit 1; }
echo "llm-ready $(date -u)" >> "$B/$TAG.log"
setsid nohup bash "$S/_vlm_dual_sleep_stream_eager.sh" >> "$B/${TAG}_vlm.log" 2>&1 < /dev/null &
wait_http 8030 || { echo "vlm-fail $(date -u)" >> "$B/$TAG.log"; bash "$S/_stop_port.sh" 8030 >> "$B/$TAG.log" 2>&1; bash "$S/_stop_port.sh" 8031 >> "$B/$TAG.log" 2>&1; exit 1; }
echo "vlm-ready $(date -u)" >> "$B/$TAG.log"
key=$(grep -o 'physical_device": "[^"]*' "$B/${TAG}_llm.log" | head -1 | sed 's/.*: "//')
echo "key=$key" >> "$B/$TAG.log"
export KVCACHED_WAKE_END_LINGER_S=10
pkill -f 'weight_residency_controller[.]py.*:8070' || true
sleep 1
: > "$B/${TAG}_ctl.log"
setsid nohup $PY "$S/weight_residency_controller.py" \
  --engine llm=http://127.0.0.1:8031 \
  --engine vlm=http://127.0.0.1:8030 \
  --sleepable vlm --pressure-from llm \
  --grace-s 2 --hold-s 10 --kv-threshold 0.10 --tick-s 1 \
  --shrink-role llm --device-key "$key" \
  --shrink-target-bytes 12884901888 --shrink-timeout-s 25 \
  --wake-need-bytes 45000000000 --wake-defer-s 5 \
  --wake-window-s 12 \
  --listen 127.0.0.1:8070 >> "$B/${TAG}_ctl.log" 2>&1 < /dev/null &
sleep 2
echo "ctl-ready $(date -u)" >> "$B/$TAG.log"
bash "$S/_run_dual_hint_fix.sh" 36 "$TAG" 12
echo "replay-done $(date -u)" >> "$B/$TAG.log"
pkill -9 -f 'weight_residency_controller[.]py.*:8070' 2>/dev/null
bash "$S/_stop_port.sh" 8031 >> "$B/$TAG.log" 2>&1
bash "$S/_stop_port.sh" 8030 >> "$B/$TAG.log" 2>&1
echo "stopped $(date -u)" >> "$B/$TAG.log"
