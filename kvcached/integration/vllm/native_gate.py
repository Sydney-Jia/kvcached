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


def role():
    return os.getenv('KVCACHED_NATIVE_ROLE', '')


def _shrink_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-shrink-%s.json' % digest)


def shrink_path():
    return _shrink_path()


def _write_json(path, payload):
    temporary = path + '.tmp'
    with open(temporary, 'w', encoding='utf-8') as handle:
        json.dump(payload, handle)
    os.replace(temporary, path)


def request_shrink(target_role, target_bytes, generation):
    """Ask the engine with ``target_role`` to release down to a byte target."""
    try:
        _write_json(_shrink_path(), dict(
            ts=time.time(), target=str(target_role), bytes=int(target_bytes),
            generation=int(generation)))
        return True
    except Exception:
        return False


def shrink_request(ttl_s=None):
    """The outstanding shrink request addressed to this engine, if fresh."""
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(_shrink_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        if payload.get('target') != role():
            return None
        if (time.time() - float(payload.get('ts', 0))) > ttl_s:
            return None
        # The controller clears the request after the wake; until then an
        # answered generation must not be re-applied on every later step.
        try:
            with open(_shrink_path() + '.ack', encoding='utf-8') as handle:
                ack = json.load(handle)
            if int(ack.get('generation', -1)) == int(payload.get('generation')):
                return None
        except Exception:
            pass
        return payload
    except Exception:
        return None


def ack_shrink(generation, mapped_bytes):
    try:
        _write_json(_shrink_path() + '.ack', dict(
            ts=time.time(), role=role(), generation=int(generation),
            mapped_bytes=int(mapped_bytes)))
        return True
    except Exception:
        return False


def shrink_ack(generation, ttl_s=None):
    """Mapped bytes reported by the shrinking engine for this generation."""
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_HANDOFF_TTL_S', '30'))
        with open(_shrink_path() + '.ack', encoding='utf-8') as handle:
            payload = json.load(handle)
        if int(payload.get('generation', -1)) != int(generation):
            return None
        if (time.time() - float(payload.get('ts', 0))) > ttl_s:
            return None
        return int(payload.get('mapped_bytes', 0))
    except Exception:
        return None


def wake_path():
    digest = hashlib.sha1(_device_key().encode()).hexdigest()[:12]
    directory = os.getenv('KVCACHED_NATIVE_HANDOFF_DIR', '/dev/shm')
    return os.path.join(directory, 'kvcached-native-wake-%s.json' % digest)


def begin_wake_window(ttl_s=None):
    """Mark that the sleeping peer is being woken on this device.

    The shrinking engine committed its mapped bytes in the ACK; any growth
    between that answer and the end of the wake eats the room the peer's
    restore needs, so growth waits the window out.
    """
    try:
        if ttl_s is None:
            ttl_s = float(os.getenv('KVCACHED_NATIVE_WAKE_WINDOW_S', '60'))
        _write_json(wake_path(), dict(ts=time.time(), ttl_s=float(ttl_s)))
        return True
    except Exception:
        return False


def end_wake_window():
    try:
        os.unlink(wake_path())
        return True
    except Exception:
        return False


def wake_in_progress():
    """Whether a peer wake window is open and has not expired."""
    try:
        with open(wake_path(), encoding='utf-8') as handle:
            payload = json.load(handle)
        ttl = float(payload.get('ttl_s') or os.getenv(
            'KVCACHED_NATIVE_WAKE_WINDOW_S', '60'))
        return (time.time() - float(payload.get('ts', 0))) <= ttl
    except Exception:
        return False


def mapped_bytes():
    try:
        return int(_arena.residency.status()['mapped_bytes'])
    except Exception:
        return 0


def reclaim_excluding(block_ids):
    """Retire pages of the given blocks now, at an empty scheduling point.

    The scheduler evicted the blocks; their pages are still owners until the
    next snapshot, so subtract them explicitly and run one transition.
    """
    if _arena is None or _owners is None or not block_ids:
        return 0
    try:
        layout = _owners.layout
        pairs = [(group, block) for group in layout.groups for block in block_ids]
        dropped = layout.pages_for(pairs)
        required = _owners.required_pages()
        adjusted = {key: set(required[key]) - set(dropped.get(key, ()))
                    for key in required}
        return int(_arena.transition(adjusted)['reclaimed_bytes'])
    except Exception as error:
        print('KVCACHED_NATIVE_SHRINK_FAILED ' + repr(error)[:160], flush=True)
        return 0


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
