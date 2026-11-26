# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Native vLLM scheduler with an explicit, versioned residency side channel."""

import json
import os
import time

from vllm.v1.core.kv_cache_utils import get_group_id
from vllm.v1.core.sched.scheduler import Scheduler

from kvcached.integration.vllm import native_gate, native_value
from kvcached.integration.vllm.native_residency import snapshot_ownership


class NativeResidencyScheduler(Scheduler):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._kvcached_epoch = 0
        self._native_admission = None
        # Optional budget-derived running limit: vLLM fixes max_num_seqs at
        # boot, which is a poor proxy for KV usage (six 49k-token requests need
        # 21 GiB). The limit below is recomputed from live free memory so the
        # room a sleeping peer needs for its wake is never committed.
        self._configured_max_num_seqs = getattr(
            self, 'max_num_running_reqs', None)
        self._dynamic_seqs = os.getenv('KVCACHED_NATIVE_DYNAMIC_SEQS') == '1'
        if self._dynamic_seqs:
            try:
                self._wake_reserve_bytes = int(os.getenv(
                    'KVCACHED_NATIVE_WAKE_RESERVE_BYTES', str(39 << 30)))
                self._seq_kv_bytes = max(1, int(os.getenv(
                    'KVCACHED_NATIVE_SEQ_KV_BYTES', str(1536 << 20))))
                self._budget_margin_bytes = int(os.getenv(
                    'KVCACHED_NATIVE_BUDGET_MARGIN_BYTES', str(2 << 30)))
            except ValueError:
                self._dynamic_seqs = False
            self._dynamic_seq_logged = None
        # Gate retirement runs in the worker processes. When those are the same
        # process (in-process TP1 executor) the scheduler calls the arena
        # directly; otherwise it asks every rank once per idle/pressure point.
        self._gate_rpc = None
        self._gate_pressure = False
        # Optional value-density eviction: cached blocks are ordered by how
        # long ago they were last useful instead of by queue position.
        self._prefix_value = (native_value.PrefixReuseTracker()
                              if native_value.enabled() else None)
        if self._prefix_value is not None:
            pool = self.kv_cache_manager.coordinator.block_pool
            original = pool.get_cached_block
            tracker = self._prefix_value

            def tracked_cached_block(block_hash, kv_cache_group_ids,
                                     _original=original, _tracker=tracker):
                blocks = _original(block_hash, kv_cache_group_ids)
                native_value.note_hits(_tracker, blocks)
                return blocks

            pool.get_cached_block = tracked_cached_block
        try:
            # Busy-mode probe period in scheduling epochs. It must not depend
            # on the previous sample, or pressure that rises mid-decode is
            # never re-examined until the next empty step.
            self._gate_probe_epochs = max(1, int(os.getenv(
                'KVCACHED_NATIVE_GATE_PROBE_EPOCHS', '16')))
        except ValueError:
            self._gate_probe_epochs = 16
        if (os.getenv('KVCACHED_NATIVE_GATE') == '1'
                and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1'):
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

    def _apply_dynamic_seq_limit(self):
        """Admit by KV budget instead of a fixed sequence count.

        free + mapped is the memory left after retiring every resident KV
        page; the wake reserve and a margin come out of it, and the remainder
        is how much *active* KV the engine may hold. Anything beyond that waits
        in the scheduler's queue without holding KV, so a sleeping peer can
        always map its weights.
        """
        if not native_gate.installed():
            return
        try:
            import torch
            free, total = (int(value)
                           for value in torch.npu.mem_get_info())
        except Exception:  # noqa: BLE001
            return
        mapped = int(native_gate.mapped_bytes())
        non_kv = native_gate.non_kv_bytes()
        if non_kv:
            # Whole-device ceiling: weights/workspaces plus the room a peer
            # needs to restore its weights, independent of who is resident now
            # (a wake can arrive at any media event).
            budget = (total - int(non_kv) - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        else:
            # Startup fallback before the worker publishes its footprint:
            # free + mapped assumes the peer's weights are the reserve.
            budget = (free + mapped - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        limit = max(1, int(budget // self._seq_kv_bytes))
        limit = min(limit, self._configured_max_num_seqs)
        if limit != self.max_num_running_reqs:
            self.max_num_running_reqs = limit
            if self._dynamic_seq_logged != limit:
                self._dynamic_seq_logged = limit
                print('KVCACHED_DYNAMIC_SEQS ' + json.dumps(dict(
                    limit=limit, budget_bytes=budget, free_bytes=free,
                    mapped_bytes=mapped, non_kv_bytes=non_kv,
                    reserve=self._wake_reserve_bytes)), flush=True)

    def schedule(self, *args, **kwargs):
        if getattr(self, '_dynamic_seqs', False):
            self._apply_dynamic_seq_limit()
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
        if admission is None:
            idle = not output.total_num_scheduled_tokens
            if self._gate_rpc is not None:
                # Multi-process ranks. An empty step retires unowned pages,
                # which fences; a busy step only samples pressure, because a
                # fence mid-decode is the cost the gate exists to avoid.
                if idle:
                    self._gate_idle()
                    if self._gate_pressure:
                        # Evict only after a rank actually reports pressure;
                        # retirement above may already have brought it down.
                        self._release_cold_prefix()
                elif self._kvcached_epoch % self._gate_probe_epochs == 0:
                    self._gate_status()
                    if self._gate_pressure:
                        self._release_cold_prefix()
            elif native_gate.installed():
                # The controller may ask this engine to release down to a byte
                # target before waking the sleeping peer: evict enough cold
                # prefixes and retire their pages at this step.
                shrink = native_gate.shrink_request()
                peer = shrink is not None or native_gate.peer_release_pending()
                limit = (self._shrink_blocks(shrink)
                         if shrink is not None
                         else (self._handoff_evict() if peer else None))
                if idle:
                    if shrink is not None:
                        self._apply_shrink(shrink, limit)
                    else:
                        # Gated elastic mode maps only what a step requires, so
                        # retirement waits for an empty scheduling point where
                        # its fence costs nothing. Never evict on the
                        # assumption of pressure: retiring unowned pages may be
                        # enough, and each cold prefix eviction costs a
                        # recompute later.
                        if native_gate.pressure() or peer:
                            native_gate.reclaim_idle()
                        if native_gate.pressure() or peer:
                            # Cold prefixes still own their pages here.
                            self._release_cold_prefix(limit=limit)
                elif shrink is not None:
                    # A busy engine still has to answer the handoff: the peer
                    # is about to wake and needs the pages. The scheduler runs
                    # between steps, so the transition's fence only waits for
                    # the previous step, and the eviction keeps running work
                    # intact.
                    self._apply_shrink(shrink, limit)
                elif peer or native_gate.pressure(0.9):
                    # Near the wall with no idle point: evicting cold prefixes
                    # is fence-free, and the worker's rejection path reclaims.
                    self._release_cold_prefix(limit=limit)
        self._kvcached_epoch += 1
        # The pinned multiprocess executor pickles SchedulerOutput, including
        # this side channel. Workers reject a missing/stale side channel rather
        # than continuing with incomplete ownership after transport changes.
        offloaded = native_gate.offloaded_block_ids()
        hash_snapshot = {}
        if offloaded:
            pool = self.kv_cache_manager.coordinator.block_pool
            for block_id in offloaded:
                if 0 <= block_id < len(pool.blocks):
                    block_hash = getattr(pool.blocks[block_id], 'block_hash',
                                         None)
                    if block_hash is not None:
                        hash_snapshot[block_id] = block_hash
        output.kvcached_ownership = snapshot_ownership(
            self.kv_cache_manager.coordinator, output,
            epoch=self._kvcached_epoch, decode_group=get_group_id,
            hashes=hash_snapshot, skip_prefix=set(offloaded))
        if (admission is not None and not output.total_num_scheduled_tokens
                and admission.denied_allocations > denied_before):
            # The engine still processes cancellation/control between steps.
            # Avoid a hot RPC loop while a peer occupies the remaining memory.
            time.sleep(0.01)
        return output

    def _gate_rows(self, action):
        """One collective gate call; an unreachable rank is reported, not fatal."""
        try:
            rows = self._gate_rpc('kvcached_native_gate',
                                  kwargs={'action': action})
        except Exception as error:
            print('KVCACHED_NATIVE_GATE_FAILED ' + repr(error)[:160], flush=True)
            return []
        return [row for row in (rows or []) if isinstance(row, dict)]

    def _gate_status(self):
        """Sample per-rank pressure only; never fences and never retires."""
        self._gate_pressure = any(
            row.get('pressure') for row in self._gate_rows('status'))

    def _gate_idle(self):
        """Ask every rank to retire unowned pages if its ledger is tight."""
        rows = self._gate_rows('idle')
        self._gate_pressure = any(row.get('pressure') for row in rows)
        return sum(int(row.get('reclaimed') or 0) for row in rows)

    def _handoff_evict(self):
        try:
            return max(1, int(os.getenv('KVCACHED_NATIVE_HANDOFF_EVICT', '64')))
        except ValueError:
            return 64

    def _apply_shrink(self, shrink, limit):
        """Evict cold prefixes, retire their pages and answer the controller.

        Called both at an empty step and between busy steps: the peer must get
        a truthful mapped-bytes answer before the controller wakes it.
        """
        moved = 0
        try:
            target = int(shrink.get('bytes') or 0)
        except (TypeError, ValueError):
            target = 0
        if os.getenv('KVCACHED_NATIVE_HANDOFF_OFFLOAD') == '1':
            # Preserve the evicted prefixes on host instead of recomputing
            # them after the peer sleeps again. One selection may not reach
            # the target (aliases, watchers, host budget), so keep going in
            # bounded rounds.
            for _ in range(8):
                if target > 0 and native_gate.mapped_bytes() <= target:
                    break
                chunk = self._offload_cold_prefixes(limit)
                if chunk <= 0:
                    break
                moved += chunk
        evicted = []
        reclaimed = 0
        if target > 0 and native_gate.mapped_bytes() > target:
            # Retire every page the engine does not own any more (evicted or
            # garbage pages still mapped from earlier steps), without pulling
            # the host-backed prefixes back.
            reclaimed = native_gate.reclaim_excluding(
                list(native_gate.offloaded_block_ids()))
        if target > 0 and native_gate.mapped_bytes() > target:
            # The host store could not take the rest: guarantee the wake room
            # the way the old path did.
            evicted = self._evict_cold_prefixes(limit)
            reclaimed += native_gate.reclaim_excluding(evicted)
        mapped = native_gate.mapped_bytes()
        native_gate.ack_shrink(shrink['generation'], mapped)
        print('KVCACHED_NATIVE_SHRINK ' + json.dumps(dict(
            role=native_gate.role(), blocks=len(evicted),
            offload_bytes=moved, reclaimed_bytes=reclaimed,
            mapped_bytes=mapped, generation=shrink['generation'])), flush=True)

    def _shrink_blocks(self, shrink):
        """Cold blocks to evict so mapped bytes fall to the requested target.

        A request without a target keeps the old "all evictable" behaviour.
        The per-block estimate divides the currently mapped bytes by the pool's
        block count; blocks whose pages are not mapped make it a lower bound,
        so the caller re-reads mapped bytes after the transition and reports
        the actual result.
        """
        try:
            target = int(shrink.get('bytes') or 0)
        except (TypeError, ValueError):
            target = 0
        mapped = native_gate.mapped_bytes()
        if target <= 0 or mapped <= target:
            return (1 << 20)
        try:
            pool = self.kv_cache_manager.coordinator.block_pool
            total = max(1, int(getattr(pool, 'num_gpu_blocks', 0) or 0))
        except Exception:  # noqa: BLE001
            return (1 << 20)
        per_block = max(1, mapped // total)
        return max(1, (mapped - target) // per_block + 1)

    def _select_cold_nodes(self, limit=None):
        """Free prefix nodes that may leave the pool; nothing is evicted here.

        Only called at an empty scheduling point. Active blocks, reuse watchers
        and hash aliases are never touched.
        """
        if limit is None:
            try:
                limit = int(os.getenv('KVCACHED_NATIVE_IDLE_PREFIX_EVICT', '8'))
            except ValueError:
                return []
        if limit <= 0:
            return []
        pool = self.kv_cache_manager.coordinator.block_pool
        aliases = pool.cached_block_hashes_by_block
        queue = pool.free_block_queue
        head = getattr(queue, 'fake_free_list_head', None)
        tail = getattr(queue, 'fake_free_list_tail', None)
        if head is None or tail is None:
            nodes = queue.get_all_free_blocks()
        else:
            nodes = []
            node = head.next_free_block
            while node is not None and node is not tail:
                nodes.append(node)
                node = node.next_free_block
        tracker = self._prefix_value
        now = time.monotonic()
        candidates = []
        selected = set()
        by_id = {}
        offloaded = set(native_gate.offloaded_block_ids())
        for node in nodes:
            if (not node.is_null and node.ref_cnt == 0
                    and node.block_id not in offloaded
                    and node.block_id not in pool._reuse_watchers
                    and (node.block_hash is not None
                         or aliases.get(node.block_id))):
                by_id[node.block_id] = node
                if tracker is None:
                    selected.add(node.block_id)
                    if len(selected) >= limit:
                        break
                else:
                    # First sighting starts the idle clock; later hits reset it.
                    tracker.observe(node.block_id, now)
                    candidates.append((tracker.score(node.block_id, now),
                                       node.block_id))
        if tracker is not None:
            selected = set(native_value.select_evictions(
                candidates, limit, native_value.floor_blocks(), len(aliases)))
        return [by_id[block_id] for block_id in selected if block_id in by_id]

    def _evict_cold_prefixes(self, limit=None):
        """Evict idle prefix blocks; return the block ids that left the pool."""
        nodes = self._select_cold_nodes(limit)
        if not nodes:
            return []
        block_ids = {node.block_id for node in nodes}
        # A block that leaves the cache must not keep a host copy: its pages
        # can be reassigned to a different prefix.
        native_gate.drop_offloaded(block_ids)
        pool = self.kv_cache_manager.coordinator.block_pool
        pool.evict_blocks(block_ids)
        if self._prefix_value is not None:
            self._prefix_value.forget(block_ids)
        return list(block_ids)

    def _offload_cold_prefixes(self, limit=None):
        """Move cold prefix pages to host; the blocks stay registered."""
        nodes = self._select_cold_nodes(limit)
        hashes = {}
        for node in nodes:
            block_hash = getattr(node, 'block_hash', None)
            if block_hash is not None:
                hashes[node.block_id] = block_hash
        if not hashes:
            return 0
        return native_gate.offload_blocks(hashes)

    def _release_cold_prefix(self, limit=None):
        return len(self._evict_cold_prefixes(limit))

    def update_from_output(self, *args, **kwargs):
        result = super().update_from_output(*args, **kwargs)
        if self._native_admission is not None:
            # Includes the last request: idle engines must return cold capacity
            # without needing another inference request to trigger maintenance.
            self._native_admission.reconcile()
        return result

    def finish_requests(self, *args, **kwargs):
        result = super().finish_requests(*args, **kwargs)
        admission = getattr(self, '_native_admission', None)
        if admission is not None:
            admission.reconcile()
        return result
