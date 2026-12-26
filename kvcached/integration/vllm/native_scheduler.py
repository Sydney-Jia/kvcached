# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native vLLM scheduler with an explicit, versioned residency side channel."""

import os
import time

from vllm.v1.core.kv_cache_utils import get_group_id
from vllm.v1.core.sched.scheduler import Scheduler

from kvcached.integration.vllm import native_gate
from kvcached.integration.vllm.native_residency import snapshot_ownership


class NativeResidencyScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kvcached_epoch = 0
        self._native_admission = None
        # Only this opt-in, serialized Ascend path may drive the gate.
        self._gate_enabled = (os.getenv('KVCACHED_NATIVE_GATE') == '1'
                              and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1')
        self._drain_on_finish = os.getenv('KVCACHED_NATIVE_DRAIN_ON_FINISH') == '1'
        self._finished_gate_epoch = None
        self._wake_reserve = 0
        if self._gate_enabled:
            self._wake_reserve = int(os.getenv('KVCACHED_NATIVE_WAKE_RESERVE_BYTES', '0'))
            if self._wake_reserve < 0:
                raise ValueError('KVCACHED_NATIVE_WAKE_RESERVE_BYTES must be nonnegative')
        self._gate_rpc = None
        try:
            # Busy-mode probe period in scheduling epochs. It must not depend
            # on the previous sample, or pressure that rises mid-decode is
            # never re-examined until the next empty step.
            self._gate_probe_epochs = max(1, int(os.getenv(
                'KVCACHED_NATIVE_GATE_PROBE_EPOCHS', '16')))
        except ValueError:
            self._gate_probe_epochs = 16
        if self._gate_enabled:
            from kvcached.integration.vllm.native_executor import executor_for
            try:
                executor = executor_for(self.vllm_config)
            except ValueError:
                executor = None
            if executor is not None and not getattr(executor, 'in_process', False):
                self._gate_rpc = executor.collective_rpc
            elif executor is None and self.vllm_config.parallel_config.world_size > 1:
                # Without a native executor the scheduler cannot reach the
                # worker arenas, and the gate would silently stop retiring.
                raise ValueError(
                    "KVCACHED_NATIVE_GATE with TP>1 requires the native capacity executor")
        if os.getenv('KVCACHED_NATIVE_CAPACITY') == '1':
            from kvcached.native_capacity import NativeBudget
            from kvcached.integration.vllm.native_admission import NativeAdmission
            from kvcached.integration.vllm.native_executor import executor_for

            executor = executor_for(self.vllm_config)
            limit = os.getenv('KVCACHED_NATIVE_LIMIT_BYTES')
            prefix = os.getenv('KVCACHED_NATIVE_PREFIX_BLOCKS')
            budget = NativeBudget(0, None if limit is None else int(limit),
                                  None if prefix is None else int(prefix))
            self._native_admission = NativeAdmission(
                self.kv_cache_manager, get_group_id, executor.collective_rpc,
                range(executor.world_size), budget,
                in_process=getattr(executor, 'in_process', False))
            executor.native_admission = self._native_admission
            self._native_admission.reconcile()

    def schedule(self, *args, **kwargs):
        admission = self._native_admission
        denied_before = admission.denied_allocations if admission is not None else 0
        if admission is not None:
            admission.begin_step(self._kvcached_epoch + 1)
        try:
            output = super().schedule(*args, **kwargs)
        finally:
            if admission is not None:
                admission.end_schedule()
        if admission is not None:
            # Predicted map-only work for the next step runs on the admission's
            # prefetch thread while this step executes; it never blocks here.
            admission.pipeline_prepare()
        idle = not output.total_num_scheduled_tokens
        if self._gate_enabled and not idle:
            # Keep the existing busy heartbeat free of device fences.
            if self._gate_rpc is not None:
                if self._kvcached_epoch % self._gate_probe_epochs == 0:
                    if self._gate_pressure_after('status'):
                        self._release_cold_prefix()
            elif native_gate.local_worker().native_elastic and native_gate.pressure(0.9):
                self._release_cold_prefix()

        # The final cleanup batch may be the last execution before the engine
        # sleeps. Retire against this batch, including its copy/zero endpoints.
        snapshot = self._ownership(output)
        if self._gate_enabled and idle:
            drain = self._drain_on_finish and bool(output.finished_req_ids) and not self.requests
            # The peer may already have consumed the recovered memory by
            # the time the frontend requests its cleanup step.
            pending = (bool(output.finished_req_ids) and not self.requests
                       and self._finished_gate_epoch != self._kvcached_epoch)
            reserve = self._wake_reserve if pending else 0
            pressured = self._gate_pressure_after(
                'idle', snapshot=snapshot, drain=drain, reserve_bytes=reserve)
            if pressured and self._release_cold_prefix():
                # Eviction changes ownership. Complete one bounded second pass
                # within this same epoch rather than waiting for another request.
                snapshot = self._ownership(output)
                self._gate_pressure_after('idle', snapshot=snapshot)
        self._kvcached_epoch += 1
        output.kvcached_ownership = snapshot
        if (admission is not None and not output.total_num_scheduled_tokens
                and admission.denied_allocations > denied_before):
            # The engine still processes cancellation/control between steps.
            # Avoid a hot RPC loop while a peer occupies the remaining memory.
            time.sleep(0.01)
        return output

    def _ownership(self, output):
        return snapshot_ownership(
            self.kv_cache_manager.coordinator, output,
            epoch=self._kvcached_epoch + 1, decode_group=get_group_id)

    def _gate_pressure_after(self, action, **options):
        """Never interpret a failed, missing or stale rank as low pressure."""
        kwargs = dict(action=action, epoch=self._kvcached_epoch, **options)
        if self._gate_rpc is None:
            rows = [native_gate.local_worker().kvcached_native_gate(**kwargs)]
        else:
            rows = self._gate_rpc('kvcached_native_gate', kwargs=kwargs)
        expected = set(range(self.vllm_config.parallel_config.world_size))
        if not isinstance(rows, (list, tuple)) or len(rows) != len(expected):
            raise RuntimeError("Incomplete native gate response")
        for row in rows:
            if (not isinstance(row, dict) or type(row.get('rank')) is not int
                    or row['rank'] not in expected or row.get('ok') is not True
                    or row.get('action') != action or type(row.get('epoch')) is not int
                    or row['epoch'] != self._kvcached_epoch
                    or row.get('poisoned') is not False or type(row.get('pressure')) is not bool):
                raise RuntimeError(f"Invalid native gate response: {row!r}")
            expected.remove(row['rank'])
        return any(row['pressure'] for row in rows)

    @staticmethod
    def _iter_free_queue_blocks(queue):
        head = getattr(queue, 'fake_free_list_head', None)
        tail = getattr(queue, 'fake_free_list_tail', None)
        if head is None or tail is None:
            yield from queue.get_all_free_blocks()
            return
        node = head.next_free_block
        while node is not None and node is not tail:
            yield node
            node = node.next_free_block

    def _release_cold_prefix(self):
        """Evict the oldest idle prefix blocks while the ledger is tight.

        Finish selecting before modifying the queue. This is also called
        during busy pressure probes, where no physical retirement is allowed.
        """
        try:
            limit = int(os.getenv('KVCACHED_NATIVE_IDLE_PREFIX_EVICT', '8'))
        except ValueError:
            return 0
        if limit <= 0:
            return 0
        pool = self.kv_cache_manager.coordinator.block_pool
        aliases = pool.cached_block_hashes_by_block
        selected = set()
        for node in self._iter_free_queue_blocks(pool.free_block_queue):
            if (not node.is_null and node.ref_cnt == 0
                    and node.block_id not in pool._reuse_watchers
                    and (node.block_hash is not None
                         or aliases.get(node.block_id))):
                selected.add(node.block_id)
                if len(selected) >= limit:
                    break
        if not selected:
            return 0
        pool.evict_blocks(selected)
        return len(selected)

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        if self._native_admission is not None:
            # Includes the last request: idle engines must return cold capacity
            # without needing another inference request to trigger maintenance.
            self._native_admission.reconcile()
        elif (self._gate_enabled and (self._wake_reserve or self._drain_on_finish)
              and not self.requests and self.finished_req_ids
              and not getattr(self, 'deferred_frees', None)):
            # Offline engines can stop stepping here. The synchronous runner
            # completed this batch. No future zero/copy destinations have been
            # scheduled yet. Preserve pending IDs and the next execution epoch.
            from types import SimpleNamespace
            idle = SimpleNamespace(new_block_ids_to_zero=(), kv_cache_block_copies=())
            self._gate_pressure_after(
                'idle', snapshot=self._ownership(idle), drain=self._drain_on_finish,
                reserve_bytes=self._wake_reserve)
            self._finished_gate_epoch = self._kvcached_epoch
        return result

    def finish_requests(self, *args, **kwargs):
        result = super().finish_requests(*args, **kwargs)
        admission = getattr(self, '_native_admission', None)
        if admission is not None:
            admission.reconcile()
        return result
