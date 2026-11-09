"""Shared helpers, vendored for minicpm5-wf-probe-8 from minicpm5-wf-probe-1.

Torch-free adaptation of the 20261028 minicpm-ane-ctx-mlp-probe machinery for the
clef-m4-ane-env interpreter (no torch: weights load through safetensors numpy and
MLX bit views). Device stages run under BOTH Metal locks via orchestrate.lock_run
with the MLX cache capped at 1 GiB and the documented resource stops.
"""
from __future__ import annotations

import ctypes
import gc
import json
import os
import re
import subprocess
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# scripts/ -> runs/<slug>/ -> runs/ -> repo root
ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HIDDEN = 2048
INTER = 6144
KSPLIT = 3072
NLAYERS = 42
PAD = 1024                       # task-pinned static shape for the K=2 probe
LONG_CELLS = ("retrieve-en-exception", "retrieve-zh-exception")
STRUCT_VERSION = "minicpm5-wf-probe-1-v1"


def snapshot_path() -> Path:
    return Path(os.environ["ENGINETAILOR_MODEL_DIR"]).resolve()


def cache_root() -> Path:
    return Path(os.environ.get(
        "WF_CACHE_ROOT",
        Path(os.environ.get("TMPDIR", "/tmp")) / "minicpm5-wf-probe-8-ane-cache"))


def utc():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def apply_resource_caps(mx):
    """1 GiB MLX buffer cache cap (task resource rule)."""
    try:
        mx.metal.set_cache_limit(1024 ** 3)
    except Exception as exc:  # pragma: no cover - record rather than guess
        return {"cache_limit_set": False, "error": str(exc)}
    return {"cache_limit_set": True}


# ---- host state (from the 20261028 probe, unchanged semantics) ---------------------------

class _TaskVMInfo(ctypes.Structure):
    _fields_ = [
        ("virtual_size", ctypes.c_uint64), ("region_count", ctypes.c_int32),
        ("page_size", ctypes.c_int32), ("resident_size", ctypes.c_uint64),
        ("resident_size_peak", ctypes.c_uint64), ("device", ctypes.c_uint64),
        ("device_peak", ctypes.c_uint64), ("internal", ctypes.c_uint64),
        ("internal_peak", ctypes.c_uint64), ("external", ctypes.c_uint64),
        ("external_peak", ctypes.c_uint64), ("reusable", ctypes.c_uint64),
        ("reusable_peak", ctypes.c_uint64), ("purgeable_volatile_pmap", ctypes.c_uint64),
        ("purgeable_volatile_resident", ctypes.c_uint64),
        ("purgeable_volatile_virtual", ctypes.c_uint64),
        ("compressed", ctypes.c_uint64), ("compressed_peak", ctypes.c_uint64),
        ("compressed_lifetime", ctypes.c_uint64), ("phys_footprint", ctypes.c_uint64),
    ]


_LIB = ctypes.CDLL(None)
_TASK = ctypes.c_uint.in_dll(_LIB, "mach_task_self_").value

VM_FIELDS = ("Pages free", "Pages active", "Pages inactive", "Pages speculative",
             "Pages wired down", "Pages occupied by compressor",
             "Pages stored in compressor", "Swapouts", "Swapins", "Pageouts")


def phys_footprint():
    info = _TaskVMInfo()
    count = ctypes.c_int(ctypes.sizeof(info) // 4)
    code = _LIB.task_info(ctypes.c_uint(_TASK), ctypes.c_int(22),
                          ctypes.byref(info), ctypes.byref(count))
    if code != 0:
        return {"error": f"task_info {code}"}
    return {"phys_footprint_bytes": int(info.phys_footprint),
            "resident_bytes": int(info.resident_size),
            "resident_peak_bytes": int(info.resident_size_peak),
            "compressed_bytes": int(info.compressed)}


def vm_stat():
    text = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True, check=True).stdout
    out = {}
    for field in VM_FIELDS:
        match = re.search(rf"{re.escape(field)}:\s+([\d,]+)", text)
        if not match:
            raise KeyError(f"vm_stat field missing: {field}")
        out[field.lower().replace("pages ", "").replace(" ", "_")] = int(match.group(1).replace(",", ""))
    out["page_size"] = int(re.search(r"page size of (\d+) bytes", text)[1])
    return out


def swap_used_mb():
    line = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"],
                          capture_output=True, text=True, check=True).stdout
    match = re.search(r"used = ([\d.]+)([MG])", line)
    return float(match[1]) * (1024 if match[2] == "G" else 1) if match else None


def thermal_level():
    text = subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"],
                          capture_output=True, text=True).stdout
    match = re.search(r"= (\d+)", text)
    return int(match.group(1)) if match else None


def host_state():
    vm = vm_stat()
    df = subprocess.run(["df", "-k", "/System/Volumes/Data"], capture_output=True,
                        text=True).stdout.strip().splitlines()[-1].split()
    return {"utc": utc(), "vm_stat": vm,
            "swap_used_mb": swap_used_mb(),
            "free_disk_gb": round(int(df[3]) / 1024 / 1024, 2),
            "load1": float(os.getloadavg()[0]),
            "thermal": thermal_level(),
            "process": phys_footprint()}


# rank_stats.contaminated needs these keys ('swapouts' pages, 'swap_used' MB, 'thermal').
def contamination_snapshot():
    vm = vm_stat()
    return {"swapouts": vm["swapouts"], "swap_used": swap_used_mb(),
            "thermal": thermal_level() or 0}


DEVICE_STOPS = {"new_swap_gb_max": 4.0, "free_disk_gb_min": 8.0, "thermal_max": 0}


def device_stop_reason(before, after):
    """Task resource stops: 4 GiB new swap growth, thermal pressure, free disk < 8 GiB."""
    grew_gb = (after["swap_used_mb"] - before["swap_used_mb"]) / 1024
    if grew_gb > DEVICE_STOPS["new_swap_gb_max"]:
        return f"new swap growth {grew_gb:.2f} GiB exceeds 4 GiB"
    if after["free_disk_gb"] < DEVICE_STOPS["free_disk_gb_min"]:
        return f"free disk {after['free_disk_gb']} GiB below 8 GiB"
    if (after.get("thermal") or 0) > DEVICE_STOPS["thermal_max"]:
        return f"thermal pressure level {after['thermal']}"
    return None


def dir_bytes(path: Path) -> int:
    total = 0
    for root, _dirs, files in os.walk(path):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(root, name))
            except OSError:
                pass
    return total


# ---- weights (torch-free) ------------------------------------------------------------------

def _safetensors_bf16_reader():
    """(read(name) -> uint16 bits, header) for the single-shard BF16 checkpoint.

    safetensors' numpy/mlx loaders reject BF16 metadata on this torch-free
    interpreter, so the shard is parsed directly: 8-byte little-endian header
    length, JSON header, then raw tensor bytes at the declared offsets.
    """
    import json
    import struct
    import numpy as np
    path = snapshot_path() / "model-00000-of-00001.safetensors"
    with path.open("rb") as stream:
        length = struct.unpack("<Q", stream.read(8))[0]
        header = json.loads(stream.read(length))
    base = 8 + length

    def read(name):
        meta = header[name]
        if meta["dtype"] != "BF16":
            raise ValueError(f"{name} is {meta['dtype']}, expected BF16")
        with path.open("rb") as stream:
            stream.seek(base + meta["data_offsets"][0])
            raw = stream.read(meta["data_offsets"][1] - meta["data_offsets"][0])
        return np.frombuffer(raw, dtype=np.uint16).reshape(meta["shape"]).copy()

    return read, header


def load_layer_weights_bf16_bits(layer: int):
    """BF16 weight bits as uint16 numpy arrays, exact, from the pinned snapshot."""
    read, _ = _safetensors_bf16_reader()
    return {name: read(f"model.layers.{layer}.mlp.{name}.weight")
            for name in ("gate_proj", "up_proj", "down_proj")}


def bf16_bits_to_fp32(bits):
    """uint16 BF16 bits -> float32 (exact widening)."""
    import numpy as np
    u32 = bits.astype(np.uint32) << 16
    return u32.view(np.float32)


def bf16_bits_to_fp16(bits):
    """uint16 BF16 bits -> float16 via exact float32 widening then FP16 rounding."""
    import numpy as np
    return bf16_bits_to_fp32(bits).astype(np.float16)


def weights_to_mx(mx, bits):
    """BF16 bits -> MLX bfloat16 arrays sharing exact stored values."""
    import numpy as np
    out = {}
    for name, b in bits.items():
        out[name] = mx.array(np.ascontiguousarray(b)).view(mx.bfloat16)
    return out


# ---- scales --------------------------------------------------------------------------------

def power_of_two_scale(max_abs: float):
    """Largest 2^s, s <= 8, with max_abs * 2^s <= 16384 (exact in FP16; lessons L3)."""
    import math
    if not max_abs:
        return 8, 256.0
    s = min(8, math.floor(math.log2(16384.0 / max_abs)) if max_abs > 0 else 8)
    s = max(s, 0)
    return s, float(2 ** s)


def fp64_mlp(x32, w32):
    """FP64 oracle: exact stored BF16 weights and captured FP32 inputs in float64.

    x32: [rows, 2048] float32 (exact BF16-widened or FP32 captured values).
    w32: dict of float32 weight arrays (exact BF16 widenings).
    """
    import numpy as np
    x = x32.astype(np.float64)
    g = x @ w32["gate_proj"].astype(np.float64).T
    u = x @ w32["up_proj"].astype(np.float64).T
    sig = 1.0 / (1.0 + np.exp(-g))
    return (g * sig * u) @ w32["down_proj"].astype(np.float64).T


def rel_rmse(actual, want):
    import numpy as np
    d = actual.astype(np.float64) - want
    return float(np.sqrt((d ** 2).mean() / (want ** 2).mean()))
