# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""In-process residency gate for elastic (non-capacity) serving.

Elastic mode must never fence the engine between decode steps: growth maps the
missing pages and retirement waits for an idle scheduling point. The gate is a
process-wide handle because a tensor-parallel-1 engine runs the scheduler and
the worker in one process, and the scheduler is the only place that can evict
the prefix blocks whose pages retirement is allowed to release.
"""

import json
import os
import weakref

_arena = None
_owners = None
_worker = None


def install(arena, owners, worker=None):
    global _arena, _owners, _worker
    if owners is None:
        # A worker registers before reshape publishes the owner table would
        # keep a permanent None here, and every idle reclaim would return 0
        # while the RPC still reported success. Fail loudly instead.
        raise ValueError('Native gate requires a validated owner table')
    _arena = arena
    _owners = owners
    _worker = weakref.ref(worker) if worker is not None else None
    return _arena


def clear():
    global _arena, _owners, _worker
    _arena = None
    _owners = None
    _worker = None


def installed():
    return _arena is not None and _owners is not None


def local_worker():
    """Use the same rank-local idle protocol with or without an executor RPC."""
    worker = _worker() if _worker is not None else None
    if worker is None:
        raise RuntimeError("No live Ascend worker registered for the native gate")
    return worker


def pressure(threshold=None):
    """Whether the shared ledger is mapped close to its sampled budget."""
    if _arena is None:
        return False
    if threshold is None:
        try:
            threshold = float(os.getenv(
                'KVCACHED_NATIVE_IDLE_RECLAIM_UTILIZATION', '0.8'))
        except ValueError:
            threshold = 0.8
    if threshold <= 0:
        return True
    state = _arena.operations.physical_budget_state()
    budget = int(state['budget_bytes'])
    charged = int(state['charged_bytes'])
    return budget <= 0 or charged >= budget * threshold


def reclaim_idle(target_bytes=None):
    """Fence and retire unowned pages at an idle scheduling point.

    Called on an empty step or after the final synchronous output.
    A wake reserve bounds retirement by the driver-reported deficit.
    """
    if not installed():
        raise RuntimeError("Native gate is not installed")
    # An idle snapshot may include new copy destinations. Growth belongs to
    # execute_model's normal ensure/retry path, never to idle retirement.
    required = _owners.required_pages()
    reclaimed = _arena.reclaim(required, target_bytes)
    if reclaimed:
        # Without this line a dead retirement path is indistinguishable from a
        # ledger that simply had nothing to retire.
        print('KVCACHED_NATIVE_GATE_RECLAIM ' + json.dumps(
            dict(reclaimed=reclaimed)), flush=True)
    return reclaimed
