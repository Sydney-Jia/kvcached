#!/bin/bash
set -e
source /mnt/sfs_turbo/z00947673/zzy_opt/_env6_p1a1.sh
export KVCACHED_NATIVE_ROLE=vlm
export KVCACHED_NATIVE_KEEP_PREFIX_ON_SLEEP=1
# M1 mechanism test: nothing resident; weights stream in chunks on wake.
# --enforce-eager keeps prefill out of the AOT fullgraph, so the per-layer
# wait hooks actually run on every step instead of being baked out at capture.
export KVCACHED_VLM_PERSIST_WEIGHTS=0
export KVCACHED_VLM_STREAM_WAKE=1
export KVCACHED_VLM_STREAM_CHUNK_LAYERS=${KVCACHED_VLM_STREAM_CHUNK_LAYERS:-4}
export TMPDIR=/mnt/sfs_turbo/z00947673/zzy_opt/tmp_dual_sleep_stream_e
mkdir -p "$TMPDIR"
exec /opt/a5-python/bin/vllm serve /models/Qwen3.8-27B-w8a8-mxfp8 \
  --served-model-name qwen3.8 --host 127.0.0.1 --port 8030 \
  --tensor-parallel-size 1 --data-parallel-size 1 --quantization ascend --dtype auto \
  --max-model-len 18432 --max-num-seqs 16 --max-num-batched-tokens 16384 \
  --gpu-memory-utilization 0.44 --kv-cache-memory-bytes 2040109465 --enable-prefix-caching \
  --enable-sleep-mode --enforce-eager \
  --distributed-executor-backend kvcached.integration.vllm.native_executor.NativeCapacityUniProcExecutor \
  --limit-mm-per-prompt '{"image": 32, "video": 4}' \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --additional-config '{"enable_cpu_binding": false, "weight_nz_mode": 0}' \
  --worker-cls kvcached.integration.vllm.ascend_generic_worker.NativeElasticWorker \
  --scheduler-cls kvcached.integration.vllm.native_scheduler.NativeResidencyScheduler \
  --no-async-scheduling
