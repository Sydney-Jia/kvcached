# A5 双引擎（LLM+VLM 同卡）实验 Runbook（2026-12-01）

> 分支：`feature/a5-dual-sleep-20261201`
> 配套分析文档：`D:\data\swarm	race-replay\docs5-jointserve-four-layers-20261201.md`（四层优化与收益）
> 实验明细：`D:\data\swarm	race-replay\docs5-kvcached-results-20261125.md` §10/§11；结果表 `NGC项目进展跟踪-sheet3-实验结果.csv` 第 28–40 行

## 1. 环境

| 项 | 值 |
|---|---|
| 宿主 | 10.83.185.100（共享机器，8×Ascend 950DT，单卡 98 GiB） |
| 容器 | `zzy-a5-native`（`docker exec -u 0`） |
| Python / vLLM | `/opt/a5-python`，vllm 0.31.0.dev0，vllm-ascend 0.31.0.dev0 |
| 模型 | `/models/Qwen3.8-27B-w8a8-mxfp8`（35 GB，二进制在镜像层） |
| 共享目录 | `/mnt/sfs_turbo/z00947673/{zzy_opt,zzy_spike}`（运行树/脚本/日志） |

**选卡前必须看 host 侧 HBM**（容器内 `npu-smi -t proc-mem` 有命名空间隔离，看不到别人）：

```bash
npu-smi info | grep -A2 '^| <卡号> ' | tail -1   # 用 < 10 GB 的卡
```

## 2. 代码改动清单

### 2.1 kvcached（本仓库，本分支）
| 文件 | 改动 | 层 |
|---|---|---|
| `csrc/allocator.cpp`、`csrc/ftensor.cpp`、`csrc/inc/ftensor.hpp`、`csrc/inc/retire_stats.hpp`(新) | P1 去零页回填：未映射页台账、跳过 `init_with_zero_`、retire 统计 | 1 |
| `csrc/inc/allocator.hpp`、`csrc/inc/ascend_vmm.hpp`、`csrc/torch_bindings.cpp`、`kvcached/vmm_ops.py` | VMM 统计/绑定 | 1 |
| `kvcached/integration/vllm/native_storage.py` | A1 异构页（按块几何 `lcm`、模型级 192 MiB 目标） | 1 |
| `kvcached/integration/vllm/native_gate.py` | 唤醒窗/收缩握手/peer-release/`budget_state()` | 2/4 |
| `kvcached/integration/vllm/native_scheduler.py` | 动态准入、活跃 KV 水位阀门、越线抢占、floor 增量判断 | 3/4 |
| `kvcached/integration/vllm/ascend_generic_worker.py` | 增量式 torch floor、M1 权重 tag/异步唤醒/hook/剩余 tag 补唤醒 | 1/4 |
| `kvcached/integration/vllm/native_value.py` | 复用度排序淘汰（判负，保留） | 试验 |
| `kvcached/integration/vllm/vlm_stream_wake.py`(新) | M1 分块异步 H2D + forward hook | M1 |
| `tools/weight_residency_controller.py` | 自适应 hold、wake-window linger、参数化 | 2/3/4 |

### 2.2 vLLM（site-packages，不在 git 里，用补丁脚本复现）
`experiments/a5_dual_sleep/_patch_vllm_offload.py` 直接修改：

- `vllm/v1/simple_kv_offload/manager.py`
- `vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py`

新增 `store_prompt_only` 选项（默认关闭）；首次应用会备份 `*.orig-20261128`。

### 2.3 vllm-ascend
**未修改**。仅使用其扩展点：`--worker-cls`、`--scheduler-cls`、`--enable-sleep-mode`、`CaMemAllocator` 的 `sleep/wake_up`、`NPUWorker`。

## 3. 启动步骤

### 3.1 环境文件 `_env6_p1a1.sh`（P1+A1 基础）
```bash
source /opt/a5-sdk/set_env.sh
export PYTHONPATH=/mnt/sfs_turbo/z00947673/zzy_opt/run_src7_p1   # 本分支代码树
export ASCEND_RT_VISIBLE_DEVICES=${KVCACHED_CARD}
export KVCACHED_ZERO_BACKFILL=0                 # P1
export KVCACHED_STORAGE_PAGE_POLICY=1           # A1
export KVCACHED_STORAGE_PAGE_TARGET_MB=192
export KVCACHED_STORAGE_PAGE_CAP_MB=32
export KVCACHED_NATIVE_HANDOFF_DIR=/dev/shm
export KVCACHED_NATIVE_LAZY_STORAGE=1
export KVCACHED_NATIVE_ALLOW_SLEEP=1
export KVCACHED_NATIVE_GATE=1
export KVCACHED_NATIVE_ENSURE_WAIT_S=120
export KVCACHED_NATIVE_HANDOFF_TTL_S=180
```

### 3.2 LLM（7 槽动态准入）
见 `experiments/a5_dual_sleep/_llm_dual_sleep_l8.sh`；关键：
```bash
--max-num-seqs 8 --max-num-batched-tokens 16384
--kv-cache-memory-bytes 34359738368 --enable-prefix-caching
--worker-cls kvcached.integration.vllm.ascend_generic_worker.NativeElasticWorker
--scheduler-cls kvcached.integration.vllm.native_scheduler.NativeResidencyScheduler
```
环境：`KVCACHED_NATIVE_DYNAMIC_SEQS=1`、`_WAKE_RESERVE_BYTES=39GiB`、`_SEQ_KV_BYTES=2GiB`、`_BUDGET_MARGIN_BYTES=2GiB`、`_TORCH_FLOOR_BYTES=2~6GiB`。

**第四层开关**（`_llm_dual_sleep_l8p2cap16.sh`）：`KVCACHED_NATIVE_ADMIT_VALVE=1`、`_RATIO=0.85`、`_CAP=16`、`KVCACHED_NATIVE_PREEMPT_OVERWATER=1`、`_RATIO=0.95`。
> 注意：这些 `export` 必须写在 `exec vllm serve` **之前**（踩过坑，写在后面完全不生效）。

### 3.3 VLM（睡眠 + 可选流式唤醒）
`_vlm_dual_sleep_p2.sh`（常规）或 `_vlm_dual_sleep_stream_eager.sh`（M1，`--enforce-eager` + `KVCACHED_VLM_STREAM_WAKE=1`）。
关键：`--enable-sleep-mode --gpu-memory-utilization 0.44 --kv-cache-memory-bytes 2040109465`。

### 3.4 控制器
```bash
python weight_residency_controller.py   --engine llm=http://127.0.0.1:8041 --engine vlm=http://127.0.0.1:8040   --sleepable vlm --pressure-from llm   --grace-s 2 --hold-s 3 --kv-threshold 0.10 --tick-s 1   --shrink-role llm --device-key "$key"   --shrink-target-bytes 12884901888 --shrink-timeout-s 25   --wake-need-bytes 45000000000 --wake-defer-s 5 --wake-window-s 12   --listen 127.0.0.1:8080
```
可选：`KVCACHED_ADAPTIVE_HOLD=1`（自适应 hold）、`KVCACHED_WAKE_END_LINGER_S=10`（M1）。

### 3.5 负载
```bash
python _replay_hint_imgfix.py --traces /mnt/sfs_turbo/z00947673/traces/e5b_dual49   --llm http://127.0.0.1:8041 --vlm http://127.0.0.1:8040 --hint http://127.0.0.1:8080/hint   --concurrency 12 --jitter 20 --limit 36 --temperature 1.0 --top-k 20 --top-p 0.95 --out "$OUT"
```
或短冒烟：`_smoke_adapt.py`（16 路短问答 + 密集媒体）。

## 4. 日志与验收
| 行 | 含义 |
|---|---|
| `KVCACHED_SCHED_INIT {configured,valve,cap}` | 启动时确认阀门 env 生效 |
| `KVCACHED_VALVE {wide,configured,limit}` | 宽上限生效值 |
| `KVCACHED_DYNAMIC_SEQS {limit,...}` | 动态准入 |
| `KVCACHED_PREEMPT {active_bytes,ceiling_bytes,...}` | 越线抢占 |
| `KVCACHED_STREAM_PLAN {chunks,...}` | M1 计划建立 |
| `KVCACHED_NATIVE_PEER_RELEASE {reclaimed_bytes}` | 对端实际退页量 |
| ctl `sleep/wake/wake-deferred/wake-timeout` | 睡眠协议 |
| `torch headroom floor` | floor 等待/退出 |

## 5. 参数速查
| 目标 | 参数 |
|---|---|
| 睡着吞吐 | `max-num-seqs`/`DYNAMIC_SEQS`、`SEQ_KV_BYTES` |
| 压缩醒着窗口 | `--hold-s`（最优 3；2 会抖动） |
| 唤醒安全余量 | `--wake-need-bytes`（45e9；常驻权重时按常驻量下调） |
| 防长上下文越界 | `ADMIT_VALVE`、`ADMIT_CAP`、`PREEMPT_OVERWATER` |
| torch workspace | `TORCH_FLOOR_BYTES`（2 GiB，含 512 MiB 绝对底线；`TORCH_FLOOR_MIN_BYTES`） |
| 自适应 hold | `ADAPTIVE_HOLD`、`HOLD_MIN/MAX/DENSE/SPARSE_S` |

## 6. 结果摘要（36-trace / 502 请求）
- 基线 w10l8 2057.1 s；hold5 1975.3；hold3 1839.2（单次）；hold2 1939.8（回退）。
- 常驻 8 层 2206.2（负）；VALUE_EVICT 3966.7（负）。
- 3 槽稳定 2873.4；7 槽偶发崩（floor 增长越界）。
- **第四层全开（阀门+CAP16+抢占）vp1：2025.1 s、502/0**，抢占触发 4 次；对端 release 56 次（36 次为 0，非零 0.11–1.64 GiB、中位 0.44 GiB，累计 13.78 GiB）。
- M1：异步 wake 0.56–0.59 s、6 次 sleep/wake 无 507899；端到端仍受 LLM 容量墙影响。

## 7. 坑（按代价排序）
1. **`export` 写在 `exec` 之后 = 静默不生效**（c3v/cap16 两轮因此白跑）。
2. 共享机器：先看 host HBM；容器内 proc 列表看不到邻居。旧进程残留会占卡（boot 脚本只杀端口，必要时应核对并清 EngineCore）。
3. `wake_need` 与常驻权重耦合：常驻 X GB，就要把 wake_need 降 X，否则大量 `wake-deferred`。
4. floor 必须用增量（`required − mapped`），且零增量不等待；否则 29 GiB 空闲也会误判。
5. M1：wake 返回早 → 控制器立即关窗，LLM 会长回去；需要 linger 或空间预留；`memcpy_async` 第二参数是 size 不是地址，必须查返回码。
6. 脚本字符串替换会误伤（`dual_sleep_stream_e` → `_vlm_..._e6ager.sh`），改名后用 `grep` 复核。
7. 视频请求偶发 `_merge_multimodal_embeddings` shape mismatch（VLM fatal），属已知模型侧 flake。
