"""Patch vLLM's simple_kv_offload with an opt-in store_prompt_only policy.

Adds ``store_prompt_only`` to kv_connector_extra_config. In eager mode it caps
the blocks stored per request at the prompt-side blocks (plus the block that
straddles the prompt/output boundary). Defaults to off, so existing behaviour
is unchanged. Backups are written once as *.orig-20261128.
"""
import pathlib
import shutil
import sys

VLLM = pathlib.Path("/opt/a5-python/lib/python3.11/site-packages/vllm")
MANAGER = VLLM / "v1/simple_kv_offload/manager.py"
CONNECTOR = VLLM / ("distributed/kv_transfer/kv_connector/v1/"
                    "simple_cpu_offload_connector.py")
STAMP = "20261128"


def patch(path: pathlib.Path, subs):
    text = path.read_text()
    if "store_prompt_only" in text:
        print("already patched:", path)
        return
    backup = path.with_name(path.name + f".orig-{STAMP}")
    if not backup.exists():
        shutil.copyfile(path, backup)
    for old, new in subs:
        if old not in text:
            sys.exit(f"anchor not found in {path}: {old[:70]!r}")
        text = text.replace(old, new, 1)
    path.write_text(text)
    print("patched:", path)


patch(MANAGER, [
    ("        lazy_offload: bool = False,\n        disk_capacity_bytes: int = 0,",
     "        lazy_offload: bool = False,\n"
     "        store_prompt_only: bool = False,\n"
     "        disk_capacity_bytes: int = 0,"),
    ("        self._lazy_mode = lazy_offload\n",
     "        self._lazy_mode = lazy_offload\n"
     "        # Opt-in: eager mode stores prompt-side blocks only.\n"
     "        self._store_prompt_only = bool(store_prompt_only) and not lazy_offload\n"),
    ("            ready = min(len(group_gpu_ids), aligned_tokens // group_size)\n",
     "            ready = min(len(group_gpu_ids), aligned_tokens // group_size)\n"
     "            if self._store_prompt_only:\n"
     "                # Keep the block that straddles the prompt/output boundary.\n"
     "                prompt_blocks = (\n"
     "                    request.num_prompt_tokens + group_size - 1\n"
     "                ) // group_size\n"
     "                ready = min(ready, prompt_blocks)\n"),
])

patch(CONNECTOR, [
    ('        lazy_offload = bool(extra_config.get("lazy_offload", False))\n',
     '        lazy_offload = bool(extra_config.get("lazy_offload", False))\n'
     '        store_prompt_only = bool(extra_config.get("store_prompt_only", False))\n'),
    ("                lazy_offload=lazy_offload,\n"
     "                disk_capacity_bytes=disk_capacity_bytes if disk_mode else 0,",
     "                lazy_offload=lazy_offload,\n"
     "                store_prompt_only=store_prompt_only,\n"
     "                disk_capacity_bytes=disk_capacity_bytes if disk_mode else 0,"),
])

for p in (MANAGER, CONNECTOR):
    compile(p.read_text(), str(p), "exec")
print("syntax ok")
