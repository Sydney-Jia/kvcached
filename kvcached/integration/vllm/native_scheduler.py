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
        self._gate_peer_release = False
        self._gate_total_bytes = 0
        self._gate_non_kv_bytes = 0
        self._gate_mapped_bytes = 0
        self._gate_free_bytes = None
        self._gate_telemetry_probed = False
        # Optional value-density eviction: cached blocks are ordered by how
        # long ago they were last useful instead of by queue position.
        self._prefix_value = (native_value.PrefixReuseTracker()
                              if native_value.enabled() else None)
        # A host-backed prefix comes back as one atomic mapping. When the device
        # cannot fit that burst (the peer is awake), recomputing the prefix is
        # slower but never fatal, so the lookup below refuses the hit instead
        # of handing the worker a step it cannot back.
        self._restore_gate = (os.getenv('KVCACHED_NATIVE_RESTORE_GATE', '1')
                              != '0'
                              and os.getenv('KVCACHED_NATIVE_CAPACITY') != '1')
        try:
            self._restore_reserve = max(0, int(os.getenv(
                'KVCACHED_NATIVE_RESTORE_RESERVE_BYTES', str(1 << 30))))
            self._relief_free_bytes = max(0, int(os.getenv(
                'KVCACHED_NATIVE_RELIEF_FREE_BYTES', str(6 << 30))))
            self._relief_blocks = max(1, int(os.getenv(
                'KVCACHED_NATIVE_RELIEF_BLOCKS', '32')))
            self._relief_interval_s = max(0.0, float(os.getenv(
                'KVCACHED_NATIVE_RELIEF_INTERVAL_S', '2')))
        except ValueError:
            self._restore_gate = False
        self._restore_credit = None
        self._restore_skipped = 0
        self._restore_skipped_bytes = 0
        self._restore_rejected_total = 0
        self._restore_rejected_bytes_total = 0
        self._restore_deferred_total = 0
        self._step_restore_rejected = False
        self._restore_failed = 0
        self._restore_deferred = 0
        self._relief_last = 0.0
        if self._prefix_value is not None or self._restore_gate:
            pool = self.kv_cache_manager.coordinator.block_pool
            original = pool.get_cached_block
            tracker = self._prefix_value

            def tracked_cached_block(block_hash, kv_cache_group_ids,
                                     _original=original, _tracker=tracker):
                blocks = _original(block_hash, kv_cache_group_ids)
                if self._restore_gate and blocks:
                    blocks = self._admit_restore(blocks, block_hash=block_hash)
                if _tracker is not None and blocks:
                    native_value.note_hits(_tracker, blocks)
                return blocks

            pool.get_cached_block = tracked_cached_block
        if self._restore_gate and hasattr(self.kv_cache_manager, 'allocate_slots'):
            orig_allocate = self.kv_cache_manager.allocate_slots

            def _guarded_allocate_slots(request, *args, _orig=orig_allocate, **kwargs):
                new_blocks = _orig(request, *args, **kwargs)
                if (new_blocks is None
                        or not getattr(self, '_step_restore_rejected', False)
                        or not native_gate.installed()):
                    return new_blocks
                block_ids = self._extract_block_ids(new_blocks)
                if block_ids and not native_gate.ensure_blocks(block_ids):
                    if getattr(request, 'num_computed_tokens', 0) == 0:
                        self.kv_cache_manager.free(request)
                    self._restore_deferred += 1
                    self._restore_deferred_total += 1
                    return None
                return new_blocks

            self.kv_cache_manager.allocate_slots = _guarded_allocate_slots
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

    def _active_kv_bytes(self):
        """KV bytes held by running requests; cached prefixes do not count."""
        try:
            pool = self.kv_cache_manager.coordinator.block_pool
            total = int(getattr(pool, 'num_gpu_blocks', 0) or 0)
            free = int(pool.get_num_free_blocks())
            size = int(getattr(self.cache_config,
                               'kv_cache_memory_bytes', 0) or 0)
        except Exception:  # noqa: BLE001
            return None
        if total <= 0 or size <= 0:
            return None
        return max(0, total - free) * size // total

    def _device_budget_inputs(self):
        """Return (total, non_kv, mapped, free) from local gate or TP RPC cache."""
        if native_gate.installed():
            try:
                import torch
                free, total = (int(v) for v in torch.npu.mem_get_info())
            except Exception:  # noqa: BLE001
                return None
            return (total, int(native_gate.non_kv_bytes()),
                    int(native_gate.mapped_bytes()), free)
        if self._gate_rpc is None:
            return None
        if getattr(self, '_gate_total_bytes', 0) <= 0 and not getattr(
                self, '_gate_telemetry_probed', False):
            self._gate_telemetry_probed = True
            self._gate_rows('status')
        total = int(getattr(self, '_gate_total_bytes', 0) or 0)
        if total <= 0:
            return None
        return (total,
                int(getattr(self, '_gate_non_kv_bytes', 0) or 0),
                int(getattr(self, '_gate_mapped_bytes', 0) or 0),
                getattr(self, '_gate_free_bytes', None))

    def _awake_budget_bytes(self):
        """Safe KV ceiling while the peer is awake."""
        inputs = self._device_budget_inputs()
        if inputs is None:
            return 0
        total, non_kv, _mapped, _free = inputs
        if not non_kv:
            return 0
        return (total - int(non_kv)
                - int(getattr(self, '_wake_reserve_bytes', 39 << 30))
                - int(getattr(self, '_budget_margin_bytes', 2 << 30)))

    def _preempt_over_water(self):
        """Preempt the lowest-priority request when active KV nears the line."""
        if os.getenv('KVCACHED_NATIVE_PREEMPT_OVERWATER', '0') != '1':
            return
        running = getattr(self, 'running', None)
        if not running:
            return
        active = self._active_kv_bytes()
        ceiling = self._awake_budget_bytes()
        if active is None or ceiling <= 0:
            return
        try:
            ratio = float(os.getenv('KVCACHED_NATIVE_PREEMPT_RATIO', '0.95'))
        except ValueError:
            ratio = 0.95
        if active <= ceiling * ratio:
            return
        victim = running[-1]
        try:
            if not self._request_blocks_can_be_freed(victim):
                return
            running.pop()
            self._preempt_request(
                victim, time.time(),
                drop_stale_output=getattr(self, 'requires_kv_delivery', False))
            print('KVCACHED_PREEMPT ' + json.dumps(dict(
                active_bytes=active, ceiling_bytes=ceiling,
                request=str(victim.request_id)[:24])), flush=True)
        except Exception as error:  # noqa: BLE001
            running.append(victim)
            print('KVCACHED_PREEMPT_FAILED ' + repr(error)[:120], flush=True)

    def _apply_dynamic_seq_limit(self):
        """Admit by KV budget instead of a fixed sequence count.

        free + mapped is the memory left after retiring every resident KV
        page; the wake reserve and a margin come out of it, and the remainder
        is how much *active* KV the engine may hold. Anything beyond that waits
        in the scheduler's queue without holding KV, so a sleeping peer can
        always map its weights.
        """
        inputs = self._device_budget_inputs()
        if inputs is None:
            return
        total, non_kv, mapped, free = inputs
        if non_kv:
            # Whole-device ceiling: weights/workspaces plus the room a peer
            # needs to restore its weights, independent of who is resident now
            # (a wake can arrive at any media event).
            budget = (total - int(non_kv) - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        elif free is not None:
            # Startup fallback before the worker publishes its footprint:
            # free + mapped assumes the peer's weights are the reserve.
            budget = (int(free) + mapped - self._wake_reserve_bytes
                      - self._budget_margin_bytes)
        else:
            return
        limit = max(1, int(budget // self._seq_kv_bytes))
        limit = min(limit, self._configured_max_num_seqs)
        # Admission valve on *active* KV only: blocks held by running
        # requests. Cached prefix blocks sit in the free queue and never
        # count, so a 32 GiB prefix cache cannot close the valve by itself.
        # The ceiling is the VLM-awake safe budget (~19 GB), not the larger
        # VLM-asleep ledger, so a wake can always be accommodated.
        if os.getenv('KVCACHED_NATIVE_ADMIT_VALVE', '0') == '1':
            try:
                ratio = float(os.getenv(
                    'KVCACHED_NATIVE_ADMIT_VALVE_RATIO', '0.85'))
                wide = int(os.getenv('KVCACHED_NATIVE_ADMIT_CAP', '0'))
            except ValueError:
                ratio, wide = 0.85, 0
            if wide > 0:
                limit = min(wide, self._configured_max_num_seqs)
            active = self._active_kv_bytes()
            ceiling = self._awake_budget_bytes()
            if active is not None and ceiling > 0                     and active >= ceiling * ratio:
                limit = min(limit, max(1, len(getattr(self, 'running', ()))))
        # vLLM keeps two caps: max_num_running_reqs is the model-runner slot
        # count and must stay >= the live running set (the scheduler asserts it
        # every step), while max_num_active_reqs gates admission of new
        # requests. A shrinking budget may only stop new admissions.
        self.max_num_running_reqs = self._configured_max_num_seqs
        if limit != getattr(self, '_dynamic_active_limit', None):
            self._dynamic_active_limit = limit
            self.max_num_active_reqs = limit
            if self._dynamic_seq_logged != limit:
                self._dynamic_seq_logged = limit
                print('KVCACHED_DYNAMIC_SEQS ' + json.dumps(dict(
                    limit=limit, budget_bytes=budget, free_bytes=free,
                    mapped_bytes=mapped, non_kv_bytes=non_kv,
                    reserve=self._wake_reserve_bytes)), flush=True)

    def schedule(self, *args, **kwargs):
        if getattr(self, '_dynamic_seqs', False):
            self._preempt_over_water()
            self._apply_dynamic_seq_limit()
        if (getattr(self, '_restore_gate', False)
                and self._native_admission is None):
            self._restore_credit = None
            self._restore_skipped = 0
            self._restore_skipped_bytes = 0
            self._step_restore_rejected = False
            self._restore_failed = 0
            self._restore_deferred = 0
            self._relieve_before_restore()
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
                # Multi-process ranks. Answer any pending controller shrink
                # immediately so the sleeping peer is never starved; otherwise
                # retire unowned pages on idle steps or probe pressure.
                shrink = native_gate.shrink_request()
                if shrink is not None:
                    self._apply_shrink_rpc(shrink)
                elif idle:
                    self._gate_idle()
                    if self._gate_peer_release:
                        self._relieve_peer_rpc()
                    elif self._gate_pressure:
                        # Evict only after a rank actually reports pressure;
                        # retirement above may already have brought it down.
                        self._release_cold_prefix()
                elif self._kvcached_epoch % self._gate_probe_epochs == 0:
                    self._gate_status()
                    if self._gate_peer_release:
                        self._relieve_peer_rpc()
                    elif self._gate_pressure:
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
        if getattr(self, '_restore_skipped', 0) or getattr(self, '_restore_deferred', 0):
            print('KVCACHED_NATIVE_RESTORE_GATE ' + json.dumps(dict(
                skipped_prefixes=getattr(self, '_restore_skipped', 0),
                skipped_bytes=getattr(self, '_restore_skipped_bytes', 0),
                failed_restore=getattr(self, '_restore_failed', 0),
                deferred_reqs=getattr(self, '_restore_deferred', 0),
                total_rejected=getattr(self, '_restore_rejected_total', 0),
                total_rejected_bytes=getattr(self, '_restore_rejected_bytes_total', 0),
                total_deferred=getattr(self, '_restore_deferred_total', 0),
                room_bytes=getattr(self, '_restore_credit', None),
                gate_stats=native_gate.restore_stats())), flush=True)
        if (admission is not None and not output.total_num_scheduled_tokens
                and admission.denied_allocations > denied_before):
            # The engine still processes cancellation/control between steps.
            # Avoid a hot RPC loop while a peer occupies the remaining memory.
            time.sleep(0.01)
        return output

    def _update_gate_telemetry(self, rows):
        """Cache worst-case per-rank HBM telemetry for TP>1 admission checks."""
        if not rows:
            return
        totals = [int(r['total_bytes']) for r in rows if r.get('total_bytes')]
        if totals:
            self._gate_total_bytes = min(totals)
        non_kvs = [int(r['non_kv_bytes']) for r in rows if r.get('non_kv_bytes')]
        if non_kvs:
            self._gate_non_kv_bytes = max(non_kvs)
        self._gate_mapped_bytes = max(
            (int(r.get('mapped_bytes') or 0) for r in rows), default=0)
        frees = [int(r['free_bytes']) for r in rows
                 if r.get('free_bytes') is not None]
        if frees:
            self._gate_free_bytes = min(frees)

    def _gate_rows(self, action, **extra):
        """One collective gate call; an unreachable rank is reported, not fatal."""
        payload = {'action': action, **extra}
        try:
            rows = self._gate_rpc('kvcached_native_gate', kwargs=payload)
        except Exception as error:
            print('KVCACHED_NATIVE_GATE_FAILED ' + repr(error)[:160], flush=True)
            return []
        result = [row for row in (rows or []) if isinstance(row, dict)]
        self._update_gate_telemetry(result)
        return result

    def _gate_status(self):
        """Sample per-rank pressure only; never fences and never retires."""
        rows = self._gate_rows('status')
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)

    def _gate_idle(self):
        """Ask every rank to retire unowned pages if its ledger is tight."""
        rows = self._gate_rows('idle')
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)
        return sum(int(row.get('reclaimed') or 0) for row in rows)

    def _relieve_peer_rpc(self):
        """Make cold-prefix eviction visible as physical capacity on every rank."""
        evicted = self._evict_cold_prefixes(self._handoff_evict())
        rows = self._gate_rows('reclaim_excluding', block_ids=evicted)
        reclaimed = sum(int(row.get('reclaimed') or 0) for row in rows)
        self._gate_pressure = any(row.get('pressure') for row in rows)
        self._gate_peer_release = any(
            row.get('peer_release_pending') for row in rows)
        print('KVCACHED_NATIVE_PEER_RELIEF ' + json.dumps(dict(
            blocks=len(evicted), tp_ranks=len(rows),
            reclaimed_bytes=reclaimed)), flush=True)
        return reclaimed

    def _handoff_evict(self):
        try:
            return max(1, int(os.getenv('KVCACHED_NATIVE_HANDOFF_EVICT', '64')))
        except ValueError:
            return 64

    def _shrink_mapped_target(self, shrink, *, mapped=None, free_now=None):
        """Mapped-bytes ceiling implied by a shrink request.

        A request may name the device-free bytes the peer needs instead of a
        mapped ceiling: the controller knows how much room the restore wants,
        not how this engine's pages are laid out. Releasing only the deficit
        keeps the host round trip proportional to the actual shortfall.
        """
        try:
            target = int(shrink.get('bytes') or 0)
        except (TypeError, ValueError):
            target = 0
        try:
            free_target = int(shrink.get('free_bytes') or 0)
        except (TypeError, ValueError):
            free_target = 0
        if free_target <= 0:
            return target
        if free_now is None:
            free_now = native_gate.device_free_bytes()
        if mapped is None:
            mapped = native_gate.mapped_bytes()
        if free_now is None:
            return target
        deficit = free_target - int(free_now)
        if deficit <= 0:
            return mapped
        return max(0, mapped - deficit)

    @staticmethod
    def _rank_mapped_and_free(rows):
        mapped_max = max(
            (int(r.get('mapped_bytes') or 0) for r in rows), default=0)
        frees = [int(r['free_bytes']) for r in rows
                 if r.get('free_bytes') is not None]
        free_min = min(frees) if frees else None
        return mapped_max, free_min

    def _apply_shrink_rpc(self, shrink):
        """TP>1 shrink: sample ranks, retire/evict if needed, ACK worst-case."""
        rows = self._gate_rows('status')
        if not rows:
            print('KVCACHED_NATIVE_SHRINK_FAILED ' + json.dumps(dict(
                reason='no-rank-rows',
                generation=shrink.get('generation'))), flush=True)
            return
        mapped_max, free_min = self._rank_mapped_and_free(rows)
        target = self._shrink_mapped_target(
            shrink, mapped=mapped_max, free_now=free_min)
        evicted = []
        reclaimed = 0
        if mapped_max > 0 and (target <= 0 or mapped_max > target):
            rows = self._gate_rows('reclaim_excluding', block_ids=[])
            reclaimed += sum(int(r.get('reclaimed') or 0) for r in rows)
            if rows:
                mapped_max, free_min = self._rank_mapped_and_free(rows)
                target = self._shrink_mapped_target(
                    shrink, mapped=mapped_max, free_now=free_min)
        if mapped_max > 0 and (target <= 0 or mapped_max > target):
            limit = self._shrink_blocks(shrink, mapped=mapped_max, target=target)
            extra = self._evict_cold_prefixes(limit) if limit > 0 else []
            if extra:
                evicted += extra
                rows = self._gate_rows('reclaim_excluding', block_ids=evicted)
                reclaimed += sum(int(r.get('reclaimed') or 0) for r in rows)
                if rows:
                    mapped_max, free_min = self._rank_mapped_and_free(rows)
        native_gate.ack_shrink(shrink['generation'], mapped_max, free_min)
        print('KVCACHED_NATIVE_SHRINK ' + json.dumps(dict(
            role=native_gate.role(), tp_ranks=len(rows),
            blocks=len(evicted), offload_bytes=0,
            reclaimed_bytes=reclaimed, mapped_bytes=mapped_max,
            free_bytes=free_min, generation=shrink['generation'])), flush=True)

    def _apply_shrink(self, shrink, limit):
        """Evict cold prefixes, retire their pages and answer the controller.

        Called both at an empty step and between busy steps: the peer must get
        a truthful mapped-bytes answer before the controller wakes it.
        """
        moved = 0
        target = self._shrink_mapped_target(shrink)
        evicted = []
        reclaimed = 0
        if os.getenv('KVCACHED_NATIVE_HANDOFF_OFFLOAD') == '1':
            # A host round trip only pays for prefixes that will be useful
            # again (0.9 s/GB moved vs 1.75 s/GB recomputed). Drop the cold
            # ones outright first; only the freshest are worth preserving.
            for _ in range(8):
                if target > 0 and native_gate.mapped_bytes() <= target:
                    break
                chunk = self._evict_cold_prefixes(limit)
                if not chunk:
                    break
                evicted += chunk
                reclaimed += native_gate.reclaim_excluding(
                    list(native_gate.offloaded_block_ids()) + evicted)
            for _ in range(8):
                if target > 0 and native_gate.mapped_bytes() <= target:
                    break
                chunk = self._offload_warm_prefixes(limit)
                if chunk <= 0:
                    break
                moved += chunk
        if target > 0 and native_gate.mapped_bytes() > target:
            # Retire every page the engine does not own any more (evicted or
            # garbage pages still mapped from earlier steps), without pulling
            # the host-backed prefixes back.
            reclaimed += native_gate.reclaim_excluding(
                list(native_gate.offloaded_block_ids()) + evicted)
        if target > 0 and native_gate.mapped_bytes() > target:
            # Still short: evict more rather than leave the peer without room.
            extra = self._evict_cold_prefixes(limit)
            evicted += extra
            reclaimed += native_gate.reclaim_excluding(
                list(native_gate.offloaded_block_ids()) + evicted)
        mapped = native_gate.mapped_bytes()
        free = native_gate.device_free_bytes()
        native_gate.ack_shrink(shrink['generation'], mapped, free)
        print('KVCACHED_NATIVE_SHRINK ' + json.dumps(dict(
            role=native_gate.role(), blocks=len(evicted),
            offload_bytes=moved, reclaimed_bytes=reclaimed,
            mapped_bytes=mapped, free_bytes=free,
            generation=shrink['generation'])), flush=True)

    def _shrink_blocks(self, shrink, *, mapped=None, target=None):
        """Cold blocks to evict so mapped bytes fall to the requested target.

        A request without a target keeps the old "all evictable" behaviour.
        When a positive target is already met, zero blocks need eviction.
        The per-block estimate divides the currently mapped bytes by the pool's
        block count; blocks whose pages are not mapped make it a lower bound,
        so the caller re-reads mapped bytes after the transition and reports
        the actual result.
        """
        if mapped is None:
            mapped = native_gate.mapped_bytes()
        if target is None:
            target = self._shrink_mapped_target(shrink, mapped=mapped)
        if target <= 0:
            return (1 << 20)
        if mapped <= target:
            return 0
        try:
            pool = self.kv_cache_manager.coordinator.block_pool
            total = max(1, int(getattr(pool, 'num_gpu_blocks', 0) or 0))
        except Exception:  # noqa: BLE001
            return (1 << 20)
        per_block = max(1, mapped // total)
        return max(1, (mapped - target) // per_block + 1)

    def _select_cold_nodes(self, limit=None, warm=False):
        """Evictable prefix nodes, coldest-first or freshest-first.

        ``warm=False`` returns the least recently useful nodes: the right
        victims for eviction. ``warm=True`` returns the freshest ones, which
        are the only prefixes whose host round trip can pay for itself.
        Only called at an empty scheduling point; active blocks, reuse watchers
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
        order = []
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
                    # Free-queue order is least-recent-first, so the tail is
                    # the freshest half of the cache.
                    order.append(node.block_id)
                    if not warm and len(order) >= limit:
                        break
                else:
                    # First sighting starts the idle clock; later hits reset it.
                    tracker.observe(node.block_id, now)
                    candidates.append((tracker.score(node.block_id, now),
                                       node.block_id))
        if tracker is not None:
            if warm:
                chosen = native_value.select_preserved(candidates, limit)
            else:
                chosen = native_value.select_evictions(
                    candidates, limit, native_value.floor_blocks(),
                    # ``aliases`` is empty in this vLLM build, and a zero
                    # cached-block count made the budget zero: the tracker
                    # path then evicted nothing and every shrink was a no-op.
                    max(len(aliases), len(by_id)))
        else:
            chosen = order[-limit:] if warm else order[:limit]
        selected = set(chosen)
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

    def _offload_warm_prefixes(self, limit=None):
        """Move the freshest prefix pages to host; the blocks stay registered.

        Only a prefix that will be useful again repays a host round trip; the
        cold ones are evicted outright (see _evict_cold_prefixes).
        """
        nodes = self._select_cold_nodes(limit, warm=True)
        hashes = {}
        for node in nodes:
            block_hash = getattr(node, 'block_hash', None)
            if block_hash is not None:
                hashes[node.block_id] = block_hash
        if not hashes:
            return 0
        return native_gate.offload_blocks(hashes)

    def _relieve_before_restore(self):
        """Free idle prefixes before a lookup decides what can come back.

        Eviction, not offload: the measured cost of a host round trip
        (1.11 s/GB down + 1.11 s/GB up) is higher than recomputing the prefix
        (1.75 s/GB at this model's prefill rate), and relief-selected blocks
        are the coldest ones. The honest split in the C=12 run was 204 GB of
        shrink offload against 129 GB of relief churn; the churn is what this
        removes, while the shrink still preserves the prefixes worth keeping.
        """
        if not native_gate.installed():
            return
        now = time.monotonic()
        if now - self._relief_last < self._relief_interval_s:
            return
        self._relief_last = now
        try:
            import torch
            free, _total = torch.npu.mem_get_info()
        except Exception:  # noqa: BLE001
            return
        if int(free) >= self._relief_free_bytes:
            return
        evicted = self._evict_cold_prefixes(self._relief_blocks)
        if evicted:
            print('KVCACHED_NATIVE_RELIEF ' + json.dumps(dict(
                evicted_blocks=len(evicted), free_bytes=int(free),
                host_bytes=native_gate.offload_status()['bytes'])), flush=True)

    @staticmethod
    def _extract_block_ids(new_blocks):
        """Extract flat integer block ids from KVCacheBlocks or sequences."""
        raw = (new_blocks.get_block_ids()
               if hasattr(new_blocks, 'get_block_ids') else new_blocks)
        ids = []
        stack = [raw]
        while stack:
            item = stack.pop()
            if isinstance(item, int):
                ids.append(item)
            elif hasattr(item, 'block_id'):
                ids.append(int(item.block_id))
            elif isinstance(item, (list, tuple)):
                stack.extend(item)
        return ids

    def _restore_room(self):
        """Device bytes available for host-backed prefixes in this step."""
        if self._restore_credit is None:
            rooms = []
            try:
                import torch
                free, _total = torch.npu.mem_get_info()
                rooms.append(max(0, int(free) - self._restore_reserve))
            except Exception:  # noqa: BLE001
                pass
            budget_room = native_gate.available_budget_bytes()
            if budget_room is not None:
                rooms.append(int(budget_room))
            if not rooms:
                return None
            self._restore_credit = min(rooms)
        return self._restore_credit

    def _admit_restore(self, blocks, block_hash=None):
        """Hit on a host-backed prefix only when it restores cleanly."""
        offloaded = set(native_gate.offloaded_block_ids())
        if not offloaded:
            return blocks
        wanted = [block for block in blocks if block.block_id in offloaded]
        if not wanted:
            return blocks
        need = sum(native_gate.offloaded_bytes(block.block_id)
                   for block in wanted)
        room = self._restore_room()
        if room is not None and need > room:
            # Recomputation is slower than a restore but bounded per step, and the
            # host copy survives for a later hit. Refusing here is what keeps the
            # engine alive when the peer is awake and the room is small.
            self._restore_skipped += 1
            self._restore_skipped_bytes += need
            self._restore_rejected_total += 1
            self._restore_rejected_bytes_total += need
            self._step_restore_rejected = True
            return None
        if native_gate.installed():
            wanted_hashes = {
                block.block_id: (
                    getattr(block, 'block_hash', None)
                    if getattr(block, 'block_hash', None) is not None
                    else block_hash
                )
                for block in wanted
            }
            result = native_gate.restore_offloaded_result(wanted_hashes)
            still_offloaded = set(native_gate.offloaded_block_ids())
            if (result.get('failed_blocks') or result.get('stale_blocks')
                    or any(block.block_id in still_offloaded
                           for block in wanted)):
                self._restore_skipped += 1
                self._restore_skipped_bytes += need
                self._restore_failed += 1
                self._restore_rejected_total += 1
                self._restore_rejected_bytes_total += need
                self._step_restore_rejected = True
                return None
        if room is not None:
            self._restore_credit = max(0, room - need)
        return blocks

    def _ec_transfer_pending(self, request, num_computed_tokens):
        """Defer waiting requests whose recompute cannot fit after restore failure."""
        parent = getattr(super(), '_ec_transfer_pending', None)
        if parent is not None and parent(request, num_computed_tokens):
            return True
        if (getattr(self, '_restore_gate', False)
                and getattr(self, '_step_restore_rejected', False)
                and native_gate.installed()):
            avail = native_gate.available_budget_bytes()
            if avail is not None:
                tokens_to_recompute = max(
                    0, int(getattr(request, 'num_tokens', 0)) - int(num_computed_tokens))
                block_size = max(
                    1, int(getattr(getattr(self, 'cache_config', None),
                                   'block_size', 16) or 16))
                needed_blocks = (tokens_to_recompute + block_size - 1) // block_size
                per_block_bytes = 0
                try:
                    pool = self.kv_cache_manager.coordinator.block_pool
                    total = int(getattr(pool, 'num_gpu_blocks', 0) or 0)
                    size = int(getattr(getattr(self, 'cache_config', None),
                                       'kv_cache_memory_bytes', 0) or 0)
                    if total > 0 and size > 0:
                        per_block_bytes = size // total
                except Exception:  # noqa: BLE001
                    per_block_bytes = 0
                if per_block_bytes <= 0:
                    per_block_bytes = int(native_gate.block_bytes(0) or 0)
                if (needed_blocks > 0 and per_block_bytes > 0
                        and needed_blocks * per_block_bytes > avail):
                    self._restore_deferred += 1
                    self._restore_deferred_total += 1
                    return True
        return False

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
