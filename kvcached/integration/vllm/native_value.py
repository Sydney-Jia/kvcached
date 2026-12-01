# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Reuse-based ordering for cached prefix blocks.

Every block in one KV group has the same size, and recomputing a block costs
time proportional to its tokens, so ``p * c / s`` reduces to ``p``.  The order
therefore only needs a good estimate of "how long since this prefix was useful":
exponential decay with a time constant learned from the observed hit intervals.
Nothing here touches pages or the device; the scheduler decides, the gate
executes.
"""

import math
import os
import time

DEFAULT_TAU_S = 600.0
MAX_GAP_SAMPLES = 64


def enabled():
    return os.getenv('KVCACHED_NATIVE_VALUE_EVICT', '0') == '1'


def floor_blocks():
    """Cached blocks that pressure alone must never evict below."""
    try:
        return max(0, int(os.getenv('KVCACHED_NATIVE_PREFIX_FLOOR_BLOCKS', '0')))
    except ValueError:
        return 0


def select_evictions(scored, limit, floor, cached_blocks):
    """Pick block ids with the lowest reuse score.

    ``scored`` is an iterable of ``(score, block_id)``; ``floor`` caps how many
    of the currently cached blocks may be evicted.
    """
    if limit <= 0:
        return []
    budget = min(limit, max(0, cached_blocks - floor))
    if budget <= 0:
        return []
    ordered = sorted(scored, key=lambda item: (item[0], item[1]))
    return [block_id for _, block_id in ordered[:budget]]


def select_preserved(scored, limit):
    """Pick the block ids with the highest reuse score.

    Offloading costs a host round trip, so only prefixes that are likely to be
    hit again are worth it; cold ones are evicted and recomputed instead.
    """
    if limit <= 0:
        return []
    ordered = sorted(scored, key=lambda item: (-item[0], item[1]))
    return [block_id for _, block_id in ordered[:limit]]


def note_hits(tracker, blocks):
    """Record a cache lookup that returned one block or a list of blocks."""
    if blocks is None:
        return
    if isinstance(blocks, (list, tuple)):
        for block in blocks:
            tracker.note_hit(block.block_id)
    else:
        tracker.note_hit(blocks.block_id)


class PrefixReuseTracker:
    """Time-since-last-use scores for cached blocks."""

    def __init__(self, tau_s=None):
        if tau_s is None:
            try:
                tau_s = float(os.getenv('KVCACHED_NATIVE_PREFIX_TAU_S',
                                        str(DEFAULT_TAU_S)))
            except ValueError:
                tau_s = DEFAULT_TAU_S
        self.tau_s = max(1.0, tau_s)
        self._last_use = {}
        self._last_hit_at = None
        self._gaps = []

    def note_hit(self, block_id, now=None):
        now = time.monotonic() if now is None else now
        if self._last_hit_at is not None:
            gap = now - self._last_hit_at
            if 0 < gap < 24 * 3600:
                self._gaps.append(gap)
                if len(self._gaps) > MAX_GAP_SAMPLES:
                    del self._gaps[:len(self._gaps) - MAX_GAP_SAMPLES]
                self.tau_s = max(1.0, 0.8 * self.tau_s + 0.2 * gap)
        self._last_hit_at = now
        self._last_use[block_id] = now

    def observe(self, block_id, now=None):
        """First sighting of a cached block starts its idle clock."""
        now = time.monotonic() if now is None else now
        self._last_use.setdefault(block_id, now)

    def score(self, block_id, now=None):
        now = time.monotonic() if now is None else now
        last = self._last_use.get(block_id)
        if last is None:
            return 0.0
        return math.exp(-max(0.0, now - last) / self.tau_s)

    def forget(self, block_ids):
        for block_id in block_ids:
            self._last_use.pop(block_id, None)
