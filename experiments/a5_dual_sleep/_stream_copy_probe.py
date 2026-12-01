"""Validate acl.rt.memcpy_async + torch event semantics on a free card."""
import os
import time

import torch
import torch_npu  # noqa: F401

from acl import rt as aclrt

CARD = int(os.getenv('KVCACHED_CARD', '0'))
torch.npu.set_device(CARD)
size = 64 << 20
host = torch.randn(size // 4, dtype=torch.float32)
pinned = host.pin_memory()
device = torch.empty(size // 4, dtype=torch.float32, device='npu')

stream = torch.npu.Stream()
event = torch.npu.Event()
start = time.time()
aclrt.memcpy_async(device.data_ptr(), device.data_ptr() + size * 2,
                   pinned.data_ptr(), size, 1, stream.npu_stream)
event.record(stream)
event.synchronize()
torch.npu.synchronize()
elapsed = time.time() - start
ok = bool(torch.equal(pinned.npu(), device))
print('async-copy ok=%s bytes=%d elapsed=%.3fs' % (ok, size, elapsed))

start = time.time()
device.copy_(pinned, non_blocking=True)
torch.npu.synchronize()
print('torch-copy elapsed=%.3fs' % (time.time() - start))
