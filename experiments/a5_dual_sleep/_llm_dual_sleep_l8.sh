#!/bin/bash
set -e
source /mnt/sfs_turbo/z00947673/zzy_opt/_env6_p1a1.sh
export KVCACHED_NATIVE_ROLE=llm
export KVCACHED_NATIVE_TORCH_FLOOR_BYTES=6442450944
# Dynamic admission with the measured per-request KV (~1.9 GiB measured, use
# 2 GiB): (98.5 - 37.8 - 39 - 2) / 2 = 8 slots, peak ~16 GiB, inside the
# ~19.2 GiB shared budget the LLM keeps while the VLM is awake.
export KVCACHED_NATIVE_DYNAMIC_SEQS=1
export KVCACHED_NATIVE_WAKE_RESERVE_BYTES=41875931136
export KVCACHED_NATIVE_SEQ_KV_BYTES=2147483648
export KVCACHED_NATIVE_BUDGET_MARGIN_BYTES=2147483648
export TMPDIR=/mnt/sfs_turbo/z00947673/zzy_opt/tmp_dual_sleep_l8
mkdir -p "$TMPDIR"
exec /opt/a5-python/bin/vllm serve /models/Qwen3.8-27B-w8a8-mxfp8 \
  --served-model-name qwen3.8 --host 127.0.0.1 --port 8031 \
  --tensor-parallel-size 1 --data-parallel-size 1 --quantization ascend --dtype auto \
  --max-model-len 49152 --max-num-seqs 8 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.49 --kv-cache-memory-bytes 34359738368 --enable-prefix-caching \
  --distributed-executor-backend kvcached.integration.vllm.native_executor.NativeCapacityUniProcExecutor \
  --limit-mm-per-prompt '{"image": 32, "video": 4}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --compilation-config '{"cudagraph_mode": "FULL_DECODE_ONLY"}' \
  --additional-config '{"enable_cpu_binding": false, "weight_nz_mode": 0}' \
  --worker-cls kvcached.integration.vllm.ascend_generic_worker.NativeElasticWorker \
  --scheduler-cls kvcached.integration.vllm.native_scheduler.NativeResidencyScheduler \
  --no-async-scheduling
