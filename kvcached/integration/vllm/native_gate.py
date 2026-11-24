# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""In-process residency gate for elastic (non-capacity) serving.

Elastic mode must never fence the engine between decode steps: growth maps the
missing pages and retirement waits for an idle scheduling point. The gate is a
process-wide handle because a tensor-parallel-1 engine runs the scheduler and
the worker in one process, and the scheduler is the only place that can evict
the prefix blocks whose pages retirement is allowed to release.
"""

import hashlib
import json
import os
import time

_arena = None
_owners = None


def install(arena, owners):
    global _arena, _owners
    if owners is None:
        # A worker registers before reshape publishes the owner table would
        # keep a permanent None here, and every idle reclaim would return 0
        # while the RPC still reported success. Fail loudly instead.
        raise ValueError('Native gate requires a validated owner table')
    _arena = arena
    _owners = owners
    return _arena


def clear():
    global _arena, _owners
    _arena = None
    _owners = None


def installed():
    return _arena is not None and _owners is not None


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
    try:
        state = _arena.operations.physical_budget_state()
        budget = int(state.get('budget_bytes', 0) or 0)
        charged = int(state.get('charged_bytes', 0) or 0)
    except Exception:
        return True
    return budget <= 0 or charged >= budget * threshold


def _instance_name():
    try:
        return str(_arena.instance_name)
    except Exception:
        return 'unknown'


def _device_key():
    try:
        return str(_arena.operations.current_device_pci_bus_id())
    except Exception:
        try:
            return str(_arena.device)
        except Exception:
            return 'default'


def handoff_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-handoff-%s.json' % digest)


def request_peer_release(bytes_=0, reason=''):
    """Ask the other engine on this device to retire unowned pages now."""
    if _arena is None:
        return False
    payload = dict(ts=time.time(), source=_instance_name(),
                   bytes=int(bytes_), reason=str(reason)[:80])
    path = handoff_path()
    try:
        temporary = path + '.tmp'
        with open(temporary, 'w', encoding='utf-8') as handle:
            json.dump(payload, handle)
        os.replace(temporary, path)
        return True
    except Exception:
        return False


def peer_release_pending(ttl_s=None):
    """Whether a fresh release request from another engine is outstanding."""
    if _arena is None:
        return False
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(handoff_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('source') == _instance_name():
            return False
        return (time.time() - float(payload.get('ts', 0))) <= ttl_s
    except Exception:
        return False


def clear_peer_release():
    """Drop our own request once the page that needed it fit."""
    try:
        path = handoff_path()
        with open(path, encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('source') == _instance_name():
            os.unlink(path)
    except Exception:
        pass


def reclaim_idle():
    """Fence and retire unowned pages at an idle scheduling point.

    Only the scheduler's empty step may call this: the physical transition
    waits for in-flight work, which is free when nothing was scheduled.
    """
    if _arena is None or _owners is None:
        return 0
    try:
        reclaimed = int(
            _arena.transition(_owners.required_pages())['reclaimed_bytes'])
    except Exception as error:
        print('KVCACHED_NATIVE_IDLE_RECLAIM_FAILED ' + repr(error)[:200],
              flush=True)
        return 0
    if reclaimed:
        # Without this line a dead retirement path is indistinguishable from a
        # ledger that simply had nothing to retire.
        print('KVCACHED_NATIVE_GATE_RECLAIM ' + json.dumps(
            dict(reclaimed=reclaimed)), flush=True)
    return reclaimed
