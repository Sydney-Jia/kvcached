# SPDX-FileCopyrightText: Copyright contributors to the kvcached project
# SPDX-License-Identifier: Apache-2.0
"""Chunked asynchronous weight wake for the sleepable VLM.

The VLM sleeps with its weights offloaded to pinned host memory. Today the
wake maps and copies everything synchronously, so the first request waits for
the full restore. This module splits the offloadable allocations into chunks,
maps every chunk up front (fast), then issues one async H2D copy per chunk on
a dedicated stream. The engine resumes scheduling as soon as the copies are in
flight; a forward pre-hook on each language layer waits for the chunk that
layer belongs to, so the copy overlaps with the vision tower and the first
layers' prefill.

Gated by KVCACHED_VLM_STREAM_WAKE=1. Any failure falls back to the allocator's
synchronous wake, which is what the engine used before this module existed.
"""

import json
import os
import re

import torch

ACL_MEMCPY_HOST_TO_DEVICE = 1


def enabled():
    return os.getenv('KVCACHED_VLM_STREAM_WAKE') == '1'


def chunk_layers():
    try:
        return max(1, int(os.getenv('KVCACHED_VLM_STREAM_CHUNK_LAYERS', '4')))
    except ValueError:
        return 4


def _layer_index(name):
    match = re.search(r'layers\.(\d+)\.', name)
    return int(match.group(1)) if match else None


class ChunkPlan:
    """Owns the per-chunk device copies and the layer hooks that wait on them."""

    def __init__(self, model, allocator, layers_per_chunk=None):
        self.allocator = allocator
        self.layers_per_chunk = layers_per_chunk or chunk_layers()
        self.stream = torch.npu.Stream()
        self.events = []
        self.ready = []
        self.active = False
        # chunk index -> list of (device_ptr, bytes, host_ptr, AllocationData)
        self.chunks = []
        self._pending_backups = []
        self._build(model)

    def _build(self, model):
        allocator = self.allocator
        tensors = list(model.named_parameters()) + list(model.named_buffers())
        # Map every sleepable allocation pointer to a chunk. Language layers
        # are grouped; everything else (embeddings, norms, vision tower) joins
        # the first chunk so nothing is left unmapped after a wake.
        chunks = []
        owners = {}
        for name, tensor in tensors:
            index = _layer_index(name)
            key = (0 if index is None
                   else 1 + index // self.layers_per_chunk)
            while len(chunks) <= key:
                chunks.append([])
            lo = int(tensor.data_ptr())
            hi = lo + int(tensor.numel()) * int(tensor.element_size())
            chunks[key].append((lo, hi))
        # Re-key by allocation pointer: one allocation may cover one tensor.
        for ptr, data in allocator.pointer_to_data.items():
            # Backups appear only after the first sleep; the plan is built at
            # load time, so membership can only depend on the tag.
            if data.tag != 'weights':
                continue
            size = int(data.handle[1])
            placement = None
            for key, spans in enumerate(chunks):
                if any(lo <= ptr < hi for lo, hi in spans):
                    placement = key
                    break
            if placement is None:
                placement = 0
            while len(self.chunks) <= placement:
                self.chunks.append([])
            self.chunks[placement].append((ptr, size, data))
        if not any(self.chunks):
            return
        self.events = [None] * len(self.chunks)
        self.ready = [False] * len(self.chunks)
        # Hooks: one per language layer module, waiting on its chunk once.
        modules = dict(model.named_modules())
        hooked = 0
        layer_end = re.compile(r'\.layers\.(\d+)$')
        for name, module in modules.items():
            match = layer_end.search(name)
            if match is None:
                continue
            key = 1 + int(match.group(1)) // self.layers_per_chunk
            if key >= len(self.chunks):
                continue

            def wait(mod, inputs, key=key):
                self.wait(key)

            # No torch._dynamo.disable here: prefill runs inside a fullgraph
            # AOT capture, where calling a disabled function is unsupported.
            module.register_forward_pre_hook(wait)
            hooked += 1
        # The vision tower and the input embeddings share the first chunk and
        # run before any language layer, so they need their own guard: the
        # encoder runner calls them directly, not through the layer modules.
        guard = 0
        if self.chunks and self.chunks[0]:
            def wait_first(mod, inputs):
                self.wait(0)

            guard_hook = wait_first
            # The encoder runner calls embed_input_ids and the vision tower
            # directly, and lm_head/final_norm run outside the layer loop, so
            # they cannot rely on a layer hook having fired first.
            named = ('visual', 'embed_tokens', 'lm_head', 'final_norm')
            for name, module in modules.items():
                last = name.rsplit('.', 1)[-1]
                if name == '' or last in named:
                    module.register_forward_pre_hook(guard_hook)
                    guard += 1
        print('KVCACHED_STREAM_PLAN ' + json.dumps(dict(
            chunks=len(self.chunks),
            allocations=sum(len(c) for c in self.chunks),
            hooked_layers=hooked, guard_hooks=guard,
            layers_per_chunk=self.layers_per_chunk)), flush=True)

    def launch(self):
        """Map every chunk, then issue its async copy; returns immediately."""
        if not self.chunks:
            return False
        from acl import rt as aclrt
        from vllm_ascend.device_allocator.camem import create_and_map
        # Phase A: mapping is cheap and must complete before any copy lands.
        for ptr, size, data in (item for chunk in self.chunks for item in chunk):
            if data.cpu_backup_tensor is None:
                continue
            create_and_map(data.handle)
        # Allocations created after the plan was built still carry a host
        # backup; they are restored synchronously so nothing stays unmapped.
        covered = {ptr for chunk in self.chunks for ptr, _size, _data in chunk}
        extras = []
        for ptr, data in self.allocator.pointer_to_data.items():
            if (ptr in covered or data.tag != 'weights'
                    or data.cpu_backup_tensor is None):
                continue
            create_and_map(data.handle)
            extras.append((ptr, int(data.handle[1]), data))
        self._pending_backups = []
        launched_all = True
        # Phase B: one async copy per chunk on the dedicated stream.
        for key, chunk in enumerate(self.chunks):
            if not chunk:
                self.ready[key] = True
                continue
            self.ready[key] = False
            launched = True
            for ptr, size, data in chunk:
                host = data.cpu_backup_tensor
                if host is None:
                    continue
                self._pending_backups.append(host)
                try:
                    # aclrtMemcpyAsync takes the destination capacity, not an
                    # address, as its second argument; and the Python binding
                    # reports failures through the return code.
                    code = aclrt.memcpy_async(
                        ptr, size, int(host.data_ptr()), size,
                        ACL_MEMCPY_HOST_TO_DEVICE, self.stream.npu_stream)
                    if code not in (None, 0):
                        raise RuntimeError('aclrtMemcpyAsync rc=%s' % (code,))
                except Exception as error:  # noqa: BLE001
                    print('KVCACHED_STREAM_COPY_FALLBACK '
                          + repr(error)[:120], flush=True)
                    aclrt.memcpy(ptr, ptr + size * 2, int(host.data_ptr()),
                                 size, ACL_MEMCPY_HOST_TO_DEVICE)
                    launched = False
            event = torch.npu.Event()
            event.record(self.stream)
            self.events[key] = event
            if not launched:
                self.ready[key] = True
            launched_all = launched_all and launched
        for ptr, size, data in extras:
            host = data.cpu_backup_tensor
            if host is None:
                continue
            aclrt.memcpy(ptr, ptr + size * 2, int(host.data_ptr()), size,
                         ACL_MEMCPY_HOST_TO_DEVICE)
            data.cpu_backup_tensor = None
        self.active = True
        # A synchronous fallback has already completed its copies, so its
        # host backups can be released right away; async ones are released
        # once the consumer stream waits.
        if launched_all:
            return True
        self.wait_all()
        return True

    def wait(self, key):
        if not self.active:
            return
        if key < 0 or key >= len(self.events):
            return
        if self.ready[key]:
            return
        event = self.events[key]
        if event is not None:
            torch.npu.current_stream().wait_event(event)
        self.ready[key] = True

    def wait_all(self):
        if not self.active:
            return
        current = torch.npu.current_stream()
        for key, event in enumerate(self.events):
            if event is not None and not self.ready[key]:
                current.wait_event(event)
            if key < len(self.ready):
                self.ready[key] = True
        for event in self.events:
            if event is not None:
                event.synchronize()
        # The compute stream may still have queued kernels that read the
        # restored weights; sleep unmaps them right after this call.
        self.stream.synchronize()
        torch.npu.synchronize()
        # The copies were issued through acl.rt on the torch stream handle;
        # drain both layers explicitly before the allocator unmaps the VAs.
        try:
            from acl import rt as aclrt
            aclrt.synchronize_stream(self.stream.npu_stream)
            if hasattr(aclrt, 'synchronize_device'):
                aclrt.synchronize_device()
        except Exception:  # noqa: BLE001
            pass
        self._release_backups()
        self.active = False

    def _release_backups(self):
        for _ptr, _size, data in (item for chunk in self.chunks for item in chunk):
            data.cpu_backup_tensor = None
        self._pending_backups = []


_PLANS = {}


def attach(worker, model, allocator):
    """Build the plan for this worker's model, keeping it process-wide."""
    try:
        plan = ChunkPlan(model, allocator)
    except Exception as error:  # noqa: BLE001
        print('KVCACHED_STREAM_PLAN_FAILED ' + repr(error)[:200], flush=True)
        return None
    if not plan.chunks:
        return None
    _PLANS[id(worker)] = plan
    return plan


def detach(worker):
    return _PLANS.pop(id(worker), None)
