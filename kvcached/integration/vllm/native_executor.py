# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Explicit single-DP native capacity executor; no global vLLM autopatch."""

from weakref import WeakValueDictionary

from vllm.v1.executor.multiproc_executor import MultiprocExecutor
from vllm.v1.executor.uniproc_executor import UniProcExecutor


_executors = WeakValueDictionary()

_BUDGET_UNHANDLED = object()


def executor_for(config):
    executor = _executors.get(id(config))
    if executor is None or executor.vllm_config is not config:
        raise ValueError("Capacity mode requires NativeCapacityExecutor in the same engine")
    return executor


def _validate_serialized_single_dp(vllm_config):
    import os

    parallel = vllm_config.parallel_config
    allow_async = (
        os.getenv("KVCACHED_NATIVE_ALLOW_ASYNC_SCHEDULING", "0") == "1"
        and os.getenv("KVCACHED_NATIVE_CAPACITY") != "1"
    )
    async_ok = allow_async or not vllm_config.scheduler_config.async_scheduling
    batches_ok = (
        vllm_config.max_concurrent_batches >= 1
        if allow_async
        else vllm_config.max_concurrent_batches == 1
    )
    if (
        parallel.data_parallel_size != 1
        or parallel.pipeline_parallel_size != 1
        or parallel.prefill_context_parallel_size != 1
        or parallel.decode_context_parallel_size != 1
        or not async_ok
        or not batches_ok
    ):
        raise ValueError(
            "Native capacity admission currently requires synchronous single-DP TP execution"
        )


def _budget_rpc(admission, method, args, kwargs, non_block, unique_reply_rank, extra):
    """Serve the budget-control method shared by both executors."""
    if method != "kvcached_native_budget":
        return _BUDGET_UNHANDLED
    if admission is None:
        raise RuntimeError("Native budget scheduler is not attached")
    if args or non_block or unique_reply_rank is not None or extra:
        raise ValueError(
            "Budget control requires synchronous keyword arguments and all ranks"
        )
    options = dict(kwargs or {})
    action = options.pop("action", "status")
    if action == "status" and not options:
        return [admission.status()]
    if action == "reconcile" and not options:
        return [admission.reconcile()]
    if action == "set":
        return [admission.set_budget(**options)]
    raise ValueError(f"Unknown native budget action {action!r}")


def _apply_hybrid_vmm_block_alignment(vllm_config):
    """Apply generic kv_geometry.recommend_page_geometry() to cache_config once hybrid padding is populated."""
    cc = getattr(vllm_config, "cache_config", None)
    if cc is None:
        return
    bs = int(getattr(cc, "block_size", 0) or 0)
    padded = getattr(cc, "mamba_page_size_padded", None)
    if bs <= 0 or not padded or int(padded) % bs != 0:
        return
    bpt = int(padded) // bs
    from kvcached.kv_geometry import PAGE_GRANULARITY, recommend_page_geometry

    if int(padded) % PAGE_GRANULARITY == 0:
        return
    rec = recommend_page_geometry(bs, bpt)
    if rec is None:
        return
    page_mb, new_bs = rec
    if new_bs <= bs:
        return
    new_padded = new_bs * bpt
    if (
        getattr(cc, "mamba_cache_mode", None) == "align"
        or getattr(cc, "mamba_block_size", None) == bs
    ):
        cc.mamba_block_size = new_bs
    cc.mamba_page_size_padded = new_padded
    cc.block_size = new_bs
    print(
        f"KVCACHED_NATIVE_BLOCK_ALIGNED old_block_size={bs} new_block_size={new_bs} "
        f"old_page_bytes={padded} new_page_bytes={new_padded} vmm_page_mb={page_mb}",
        flush=True,
    )


def _align_hybrid_block_size_for_vmm(vllm_config):
    """Align hybrid KV block_size to tile 2 MiB VMM granularity (1.0x amplification).

    Hooks current_platform.update_block_size_for_backend (which runs after
    load_model() computes hybrid mamba padding) and also runs immediately in
    case block_size was already finalized.
    """
    import os

    if os.getenv("KVCACHED_NATIVE_ALIGN_BLOCK_SIZE", "0") != "1":
        return
    _apply_hybrid_vmm_block_alignment(vllm_config)
    try:
        from vllm.platforms import current_platform

        cls = type(current_platform)
        if not getattr(cls, "_kvcached_vmm_block_align_wrapped", False):
            orig = cls.update_block_size_for_backend

            @classmethod
            def _wrapped_update_block_size(c, cfg, *a, _orig=orig, **kw):
                res = _orig.__func__(c, cfg, *a, **kw)
                _apply_hybrid_vmm_block_alignment(cfg)
                return res

            cls.update_block_size_for_backend = _wrapped_update_block_size
            cls._kvcached_vmm_block_align_wrapped = True
    except Exception as err:
        print(f"KVCACHED_NATIVE_BLOCK_ALIGN_HOOK_ERR {err!r}", flush=True)


class NativeCapacityExecutor(MultiprocExecutor):
    in_process = False

    def __init__(self, vllm_config, *args, **kwargs):
        _validate_serialized_single_dp(vllm_config)
        _align_hybrid_block_size_for_vmm(vllm_config)
        self.native_admission = None
        super().__init__(vllm_config, *args, **kwargs)
        _executors[id(vllm_config)] = self

    def collective_rpc(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        unique_reply_rank=None,
        **extra,
    ):
        handled = _budget_rpc(self.native_admission, method, args, kwargs,
                              non_block, unique_reply_rank, extra)
        if handled is not _BUDGET_UNHANDLED:
            return handled
        return super().collective_rpc(
            method,
            timeout,
            args,
            kwargs,
            non_block=non_block,
            unique_reply_rank=unique_reply_rank,
            **extra,
        )


class NativeCapacityUniProcExecutor(UniProcExecutor):
    """Same admission protocol with the worker in-process (single rank).

    The zero-trust contract is unchanged: the scheduler still prepares every
    candidate and only then lets the allocator take slots. With one rank the
    worker lives in the engine process, so ``collective_rpc`` is a local call
    and the per-step IPC of ``MultiprocExecutor`` disappears.
    """

    world_size = 1
    in_process = True

    def __init__(self, vllm_config, *args, **kwargs):
        _validate_serialized_single_dp(vllm_config)
        _align_hybrid_block_size_for_vmm(vllm_config)
        if vllm_config.parallel_config.world_size != 1:
            raise ValueError(
                "NativeCapacityUniProcExecutor requires tensor-parallel size 1"
            )
        self.native_admission = None
        super().__init__(vllm_config, *args, **kwargs)
        _executors[id(vllm_config)] = self

    def collective_rpc(
        self,
        method,
        timeout=None,
        args=(),
        kwargs=None,
        non_block=False,
        single_value=False,
        unique_reply_rank=None,
        **extra,
    ):
        handled = _budget_rpc(self.native_admission, method, args, kwargs,
                              non_block, unique_reply_rank, extra)
        if handled is not _BUDGET_UNHANDLED:
            return handled
        if unique_reply_rank is not None or extra:
            raise ValueError(
                "In-process capacity executor serves all ranks in one call"
            )
        return super().collective_rpc(
            method,
            timeout=timeout,
            args=args,
            kwargs=kwargs,
            non_block=non_block,
            single_value=single_value,
        )
