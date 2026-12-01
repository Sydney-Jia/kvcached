# Qwen3.8/3.6 双引擎实验用到的 vLLM 核心包补丁

本目录记录实验期间对 **vLLM 核心包**（`/opt/a5-python/lib/python3.11/site-packages/vllm`，版本 `0.31.0.dev0+gc4df37df`）的两处修改。
**vllm-ascend 未被修改**；只使用了它的扩展点（`--worker-cls`、`--scheduler-cls`、`--enable-sleep-mode`、`CaMemAllocator`）。

## 修改的文件

| 文件（容器内绝对路径） | 本目录快照 |
|---|---|
| `/opt/a5-python/lib/python3.11/site-packages/vllm/v1/simple_kv_offload/manager.py` | `vllm_patched/manager.py` |
| `/opt/a5-python/lib/python3.11/site-packages/vllm/distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py` | `vllm_patched/simple_cpu_offload_connector.py` |

## 改了什么（`store_prompt_only`）

给 `SimpleCPUOffloadConnector` 的 KV offload 增加一个**默认关闭**的选项：只把 **prompt 侧**的 KV 块存到 host，跳过生成侧（decode 输出）的块。

三处改动：

1. **manager 构造参数**
   ```python
   lazy_offload: bool = False,
   store_prompt_only: bool = False,   # 新增
   disk_capacity_bytes: int = 0,
   ```
2. **eager 模式下的开关**
   ```python
   self._lazy_mode = lazy_offload
   # Opt-in: eager mode stores prompt-side blocks only.
   self._store_prompt_only = bool(store_prompt_only) and not lazy_offload
   ```
3. **存入时截断到 prompt 块**
   ```python
   ready = min(len(group_gpu_ids), aligned_tokens // group_size)
   if self._store_prompt_only:
       # Keep the block that straddles the prompt/output boundary.
       prompt_blocks = (request.num_prompt_tokens + group_size - 1) // group_size
       ready = min(ready, prompt_blocks)
   ```
4. **connector 透传**
   ```python
   store_prompt_only = bool(extra_config.get("store_prompt_only", False))
   ...
   lazy_offload=lazy_offload,
   store_prompt_only=store_prompt_only,
   ```

**动机**：`SimpleCPUOffloadConnector` 会把请求的 KV 逐块写到 host。prompt 前缀在多轮/多请求间复用率高，而 decode 输出块是一次性的，写 host 的收益低、代价高（H2D/D2H 带宽 + host 空间）。`store_prompt_only=true` 时只保留 prompt 侧块（含跨 prompt/output 边界的那一块），输出块留在设备上随请求释放。

**用法**（默认 false，不影响现有行为）：
```bash
--kv-transfer-config '{"kv_connector":"SimpleCPUOffloadConnector",
  "kv_connector_extra_config":{"store_prompt_only":true, ...}}'
```

## 应用与回滚

- 应用：`python _patch_vllm_offload.py`（本目录与 `experiments/a5_dual_sleep/` 各有一份；脚本幂等，检测到已打补丁会跳过）。
- 回滚：把 `*.orig-20261128` 备份拷回原路径（已核实备份与打补丁后的文件**不同**，是真正的原件）：
  ```bash
  cd /opt/a5-python/lib/python3.11/site-packages/vllm
  cp v1/simple_kv_offload/manager.py.orig-20261128 v1/simple_kv_offload/manager.py
  cp distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py.orig-20261128      distributed/kv_transfer/kv_connector/v1/simple_cpu_offload_connector.py
  ```
- 升级 vLLM 后补丁会丢失，需要重新运行脚本（锚点不匹配会报错，不会静默改错）。

## 关联

- 双引擎实验 runbook：本目录 `a5_dual_engine_runbook_20261201.md`
- 四层优化与收益分析：`D:\data\swarm	race-replay\docs5-jointserve-four-layers-20261201.md`
