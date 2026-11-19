#!/usr/bin/env python3
"""F_NOCACHE staged-weight probe for issue #589 (round 138).

Zero-device question: can the staged target weights be read without occupying the
macOS unified buffer cache, and does MLX's loader allow that?  Contract is
`runs/nocache-staged-20261120/META.md` (written before the measurements,
`device_runs: 0`).  This probe changes no engine source and no existing probe.

Part A (`io`, `hash`, `cold`, `copy`, `calibrate`) is stdlib-only except the MLX
arms of `calibrate`.  Part B (`load`) needs MLX and the registered interpreter
(mlx 0.32.3); it loads weights on the CPU stream and emits no token, so no Metal
lock is taken.  `load --mode aligned` uses the page-aligned F_NOCACHE reader below;
`--mode nocache` is the naive file-object attempt that still caches unaligned
safetensors tensor reads.

Examples
--------
    python3 probe/nocache_stage_probe.py hash --stage ~/Agent4Kernel/stage-w8-s3
    python3 probe/nocache_stage_probe.py io --stage ~/Agent4Kernel/stage-w8-s3

    # one fresh process per arm; run twice per arm to separate cold from warm
    /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
        probe/nocache_stage_probe.py load --stage ~/Agent4Kernel/stage-w8-s3 --mode nocache
    /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
        probe/nocache_stage_probe.py load --stage ~/Agent4Kernel/stage-w8-s3 --mode stock

    # a cold copy + the working aligned arm; calibration reproduces the offset-98 cache
    python3 probe/nocache_stage_probe.py copy --stage ~/Agent4Kernel/stage-w8-s3 \
        --dest ~/Agent4Kernel/stage-w8-s3-cold
    /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
        probe/nocache_stage_probe.py load --stage ~/Agent4Kernel/stage-w8-s3-cold --mode aligned
    /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
        probe/nocache_stage_probe.py calibrate
"""
from __future__ import annotations

import argparse
import ctypes
import fcntl
import hashlib
import importlib.util
import json
import mmap
import os
import re
import resource
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
F_NOCACHE = 48  # macOS fcntl(2): do not keep these pages in the unified buffer cache
PAGE = os.sysconf("SC_PAGE_SIZE")
MiB = float(1 << 20)
GiB = float(1 << 30)
CHUNK = 8 << 20
SHARDS = ("model.safetensors-00001-of-00002.safetensors",
          "model.safetensors-00002-of-00002.safetensors")
SIX = ("config.json", "tokenizer.json", "tokenizer_config.json", "chat_template.jinja") + SHARDS

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_LIBC.mincore.restype = ctypes.c_int


def _json(obj):
    print("PROBE " + json.dumps(obj, sort_keys=True), flush=True)


def _bytes_to_gib(n):
    return round(n / GiB, 4)


def _run(argv, timeout=15):
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def current_rss_mb():
    out = _run(["ps", "-o", "rss=", "-p", str(os.getpid())])
    try:
        return int(out.strip()) / 1024.0 if out and out.strip() else None
    except ValueError:
        return None


def peak_rss_mb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / MiB


def vm_stat():
    out = _run(["/usr/bin/vm_stat"])
    facts = {}
    if not out:
        return facts
    for line in out.splitlines():
        m = re.match(r'^"?([^:"]+)"?:\s+(\d+)\.', line)
        if m:
            facts[m.group(1).strip()] = int(m.group(2))
    aliases = {
        "Pages free": "free_gib",
        "Pages inactive": "inactive_gib",
        "File-backed pages": "file_backed_gib",
        "Anonymous pages": "anonymous_gib",
        "Pages purgeable": "purgeable_gib",
        "Pages stored in compressor": "compressor_gib",
    }
    for key, out in aliases.items():
        if key in facts:
            facts[out] = _bytes_to_gib(facts[key] * PAGE)
    return facts


def swap_mb():
    out = _run(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    if not out:
        return None
    m = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
    return float(m.group(1)) * (1024.0 if m.group(2) == "G" else 1.0) if m else None


def mincore_resident_gib(path):
    """Resident bytes of a file in the unified buffer cache, via mincore() on a mapping.

    A read-only copy-on-write mapping is used only to obtain an address; mincore()
    itself does not fault pages in.  This reports vnode page residency, not process RSS.
    """
    path = Path(path)
    size = path.stat().st_size
    fd = os.open(path, os.O_RDONLY)
    try:
        m = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
        try:
            view = (ctypes.c_char * size).from_buffer(m)
            n = (size + PAGE - 1) // PAGE
            vec = ctypes.create_string_buffer(n)
            rc = _LIBC.mincore(ctypes.c_void_p(ctypes.addressof(view)),
                               ctypes.c_size_t(size), vec)
            if rc != 0:
                raise OSError(ctypes.get_errno(), "mincore failed")
            resident = sum(1 for b in vec.raw if b & 1) * PAGE
            del view
        finally:
            m.close()
    finally:
        os.close(fd)
    return resident, size


def read_once(path, *, nocache, chunk=CHUNK):
    """Sequential read into one reused buffer; returns (seconds, bytes, rss_mb_before/after)."""
    buf = bytearray(chunk)
    rss0 = current_rss_mb()
    fd = os.open(path, os.O_RDONLY)
    try:
        if nocache:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        total = 0
        t0 = time.perf_counter()
        while True:
            n = os.readv(fd, [buf])
            if n == 0:
                break
            total += n
        dt = time.perf_counter() - t0
    finally:
        os.close(fd)
    rss1 = current_rss_mb()
    return dt, total, rss0, rss1


def sha256_once(path, *, nocache, chunk=CHUNK):
    buf = bytearray(chunk)
    digest = hashlib.sha256()
    fd = os.open(path, os.O_RDONLY)
    try:
        if nocache:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        total = 0
        t0 = time.perf_counter()
        while True:
            n = os.readv(fd, [buf])
            if n == 0:
                break
            digest.update(memoryview(buf)[:n])
            total += n
        return digest.hexdigest(), time.perf_counter() - t0, total
    finally:
        os.close(fd)


class AlignedReader:
    """File-like reader whose every pread starts on a page boundary.

    macOS F_NOCACHE bypasses the unified buffer cache only when the read starts
    page-aligned: an unaligned 512 MiB read at offset 98 cached the whole file in
    the calibration, while the same read at offset 0 stayed out.  MLX's
    safetensors loader preads each tensor at its own (usually unaligned) data
    offset, so this shim aligns the start down, reads through the request in
    CHUNK-sized preads with F_NOCACHE, and copies out the requested slice.
    """

    def __init__(self, path, chunk=CHUNK):
        self.path = os.fspath(path)
        self.fd = os.open(self.path, os.O_RDONLY)
        fcntl.fcntl(self.fd, F_NOCACHE, 1)
        self.size = os.stat(self.path).st_size
        self.pos = 0
        self.tmp = bytearray(chunk)

    @property
    def closed(self):
        return self.fd < 0

    @property
    def name(self):
        return self.path

    def close(self):
        if self.fd >= 0:
            os.close(self.fd)
            self.fd = -1

    def seek(self, off, whence=0):
        if whence == 0:
            self.pos = off
        elif whence == 1:
            self.pos += off
        elif whence == 2:
            self.pos = self.size + off
        else:
            raise ValueError(f"invalid whence {whence}")
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, view):
        n = len(view)
        if n == 0:
            return 0
        off = self.pos
        end = off + n
        if end > self.size:
            raise OSError(f"read past EOF: {end} > {self.size}")
        start = off - (off % PAGE)
        pos = start
        while pos < end:
            k = min(len(self.tmp), end - pos)
            chunk = memoryview(self.tmp)[:k]
            got = 0
            while got < k:
                r = os.preadv(self.fd, [chunk[got:]], pos + got)
                if r <= 0:
                    raise OSError(f"short read at {pos + got} of {self.path}")
                got += r
            a, b = max(off, pos), min(end, pos + k)
            if b > a:
                view[a - off:b - off] = chunk[a - pos:b - pos]
            pos += k
        self.pos += n
        return n


def load_contract():
    spec = importlib.util.spec_from_file_location(
        "dlite_contract", ROOT / "enginetailor/models/qwen35_dlite/contract.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def expected_hashes():
    return load_contract().MODEL_FILES


def check_stage(stage):
    hashes = expected_hashes()
    missing = [n for n in SIX if not (Path(stage) / n).is_file()]
    if missing:
        raise SystemExit(f"missing staged files under {stage}: {missing}")
    return hashes


def snapshot(stage):
    return {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "load1": round(os.getloadavg()[0], 3),
        "swap_used_mb": swap_mb(),
        "rss_mb": current_rss_mb(),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "residency_gib": {n: _bytes_to_gib(mincore_resident_gib(Path(stage) / n)[0])
                          for n in SHARDS},
        "vm": vm_stat(),
    }


# --------------------------------------------------------------------------- modes


def mode_hash(args):
    stage = Path(args.stage).expanduser()
    expected = check_stage(stage)
    rows = []
    for name in SIX:
        path = stage / name
        digest, dt, total = sha256_once(path, nocache=not args.buffered)
        ok = digest == expected[name]
        rows.append({"file": name, "bytes": total, "seconds": round(dt, 3),
                     "sha256": digest, "expected": expected[name], "match": ok})
        _json({"mode": "hash", **rows[-1]})
    _json({"mode": "hash_summary", "all_match": all(r["match"] for r in rows),
           "shard_seconds": round(sum(r["seconds"] for r in rows if r["file"] in SHARDS), 3),
           "shard_bytes": sum(r["bytes"] for r in rows if r["file"] in SHARDS)})
    return 0 if all(r["match"] for r in rows) else 1


def mode_io(args):
    stage = Path(args.stage).expanduser()
    check_stage(stage)
    shard1, shard2 = (stage / n for n in SHARDS)
    _json({"mode": "io_start", "host": snapshot(stage)})

    plan = [
        ("shard1-buffered-1", shard1, False),
        ("shard1-buffered-2", shard1, False),
        ("shard1-nocache-1", shard1, True),
        ("shard1-nocache-2", shard1, True),
        ("shard2-nocache-1", shard2, True),
        ("shard2-nocache-2", shard2, True),
    ]
    for label, path, nocache in plan:
        cache0, size = mincore_resident_gib(path)
        vm0, sw0 = vm_stat(), swap_mb()
        dt, total, rss0, rss1 = read_once(path, nocache=nocache, chunk=args.chunk_mb << 20)
        cache1, _ = mincore_resident_gib(path)
        vm1, sw1 = vm_stat(), swap_mb()
        _json({
            "mode": "io_pass", "label": label, "file": path.name, "nocache": nocache,
            "bytes": total, "seconds": round(dt, 3), "gb_s": round(total / dt / 1e9, 3),
            "rss_before_mb": rss0, "rss_after_mb": rss1,
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "resident_before_gib": _bytes_to_gib(cache0), "resident_after_gib": _bytes_to_gib(cache1),
            "resident_delta_gib": _bytes_to_gib(cache1 - cache0),
            "vm_file_backed_before_gib": vm0.get("file_backed_gib"),
            "vm_file_backed_after_gib": vm1.get("file_backed_gib"),
            "swap_before_mb": sw0, "swap_after_mb": sw1,
        })

    if args.cold:
        mode_cold(args)
    _json({"mode": "io_end", "host": snapshot(stage)})
    return 0


def f_nocache_copy(src, dst, limit, chunk=CHUNK):
    """Copy `limit` bytes with F_NOCACHE on both fds: destination stays out of cache."""
    src, dst = Path(src), Path(dst)
    chunk = max(1 << 20, min(chunk, limit))
    buf = bytearray(chunk)
    infd = os.open(src, os.O_RDONLY)
    outfd = os.open(dst, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        fcntl.fcntl(infd, F_NOCACHE, 1)
        fcntl.fcntl(outfd, F_NOCACHE, 1)
        remaining = limit
        while remaining:
            view = memoryview(buf)[: min(chunk, remaining)]
            n = os.readv(infd, [view])
            if n == 0:
                raise OSError("unexpected EOF")
            os.write(outfd, view[:n])
            remaining -= n
        os.fsync(outfd)
    finally:
        os.close(infd)
        os.close(outfd)


def mode_cold(args):
    """Controlled A/B on a cold scratch slice: buffered read grows cache, F_NOCACHE does not."""
    stage = Path(args.stage).expanduser()
    src = stage / SHARDS[0]
    limit = min(args.cold_mib << 20, src.stat().st_size)
    scratch = stage / ".nocache-scratch.bin"
    rows = []
    try:
        for label, nocache in (("cold-buffered", False), ("cold-nocache", True)):
            f_nocache_copy(src, scratch, limit, args.chunk_mb << 20)
            cache0, _ = mincore_resident_gib(scratch)
            vm0 = vm_stat()
            dt, total, rss0, rss1 = read_once(scratch, nocache=nocache, chunk=args.chunk_mb << 20)
            cache1, _ = mincore_resident_gib(scratch)
            vm1 = vm_stat()
            row = {"mode": "cold_pass", "label": label, "file": scratch.name, "nocache": nocache,
                   "bytes": total, "seconds": round(dt, 3), "gb_s": round(total / dt / 1e9, 3),
                   "rss_before_mb": rss0, "rss_after_mb": rss1,
                   "resident_before_gib": _bytes_to_gib(cache0),
                   "resident_after_gib": _bytes_to_gib(cache1),
                   "resident_delta_gib": _bytes_to_gib(cache1 - cache0),
                   "vm_file_backed_before_gib": vm0.get("file_backed_gib"),
                   "vm_file_backed_after_gib": vm1.get("file_backed_gib")}
            rows.append(row)
            _json(row)
        # Second buffered pass on the already-warm scratch proves the cache was real.
        dt, total, rss0, rss1 = read_once(scratch, nocache=False, chunk=args.chunk_mb << 20)
        _json({"mode": "cold_pass", "label": "cold-buffered-2", "file": scratch.name,
               "nocache": False, "bytes": total, "seconds": round(dt, 3),
               "gb_s": round(total / dt / 1e9, 3), "rss_before_mb": rss0, "rss_after_mb": rss1,
               "peak_rss_mb": round(peak_rss_mb(), 1)})
    finally:
        if scratch.exists():
            scratch.unlink()
    return rows


def _percentile(values, q):
    values = sorted(values)
    if not values:
        return None
    k = (len(values) - 1) * q
    lo, hi = int(k), min(int(k) + 1, len(values) - 1)
    return values[lo] + (values[hi] - values[lo]) * (k - lo)


def mode_copy(args):
    """Make a byte-identical staged copy whose weight shards are written with F_NOCACHE."""
    src = Path(args.stage).expanduser()
    dst = Path(args.dest).expanduser()
    check_stage(src)
    dst.mkdir(parents=True, exist_ok=True)
    rows = []
    for name in SIX:
        target = dst / name
        if name in SHARDS:
            t0 = time.perf_counter()
            f_nocache_copy(src / name, target, (src / name).stat().st_size, args.chunk_mb << 20)
            rows.append({"file": name, "bytes": target.stat().st_size,
                         "seconds": round(time.perf_counter() - t0, 3), "nocache": True})
        else:
            target.write_bytes((src / name).read_bytes())
            rows.append({"file": name, "bytes": target.stat().st_size, "seconds": 0.0,
                         "nocache": False})
        _json({"mode": "copy", **rows[-1]})
    _json({"mode": "copy_summary", "dest": str(dst), "resident_gib": {
        n: _bytes_to_gib(mincore_resident_gib(dst / n)[0]) for n in SHARDS}})
    return 0


def mode_calibrate(args):
    """Reproduce the alignment calibration: unaligned F_NOCACHE reads still cache."""
    import mlx.core as mx

    tmp = Path(args.tmp).expanduser()
    tmp.mkdir(parents=True, exist_ok=True)
    warm = tmp / "nocache-calib.safetensors"
    cold = tmp / "nocache-calib-cold.safetensors"
    arr = mx.arange(128 * 1024 * 1024, dtype=mx.float32)  # 512 MiB
    mx.save_safetensors(warm, {"w": arr})
    size = warm.stat().st_size
    with open(warm, "rb") as f:
        header = int.from_bytes(f.read(8), "little")
    data_offset = 8 + header
    _json({"mode": "calibration", "file_bytes": size, "header_bytes": header,
           "data_offset": data_offset, "page": PAGE})

    def read_from(offset, nocache=True):
        fd = os.open(cold, os.O_RDONLY)
        if nocache:
            fcntl.fcntl(fd, F_NOCACHE, 1)
        os.lseek(fd, offset, 0)
        buf = bytearray(8 << 20)
        total = 0
        while True:
            n = os.readv(fd, [buf])
            if n == 0:
                break
            total += n
        os.close(fd)
        return total

    try:
        for offset in (0, data_offset, 4096, 16384, 98304, 1 << 20):
            f_nocache_copy(warm, cold, size, args.chunk_mb << 20)
            cache0 = mincore_resident_gib(cold)[0]
            read_from(offset)
            cache1 = mincore_resident_gib(cold)[0]
            _json({"mode": "calibration_offset", "offset": offset, "bytes": size - offset,
                   "nocache": True, "resident_before_gib": _bytes_to_gib(cache0),
                   "resident_after_gib": _bytes_to_gib(cache1),
                   "resident_delta_gib": _bytes_to_gib(cache1 - cache0)})

        for label, flags in (
                ("NOCACHE", [(48, 1)]),
                ("NOCACHE+RDAHEAD0", [(48, 1), (45, 0)]),
                ("GLOBAL_NOCACHE", [(55, 1)]),
                ("GLOBAL+NOCACHE", [(55, 1), (48, 1)]),
                ("NOCACHE_EXT", [(112, 1)]),
                ("NOCACHE+NODIRECT", [(48, 1), (62, 1)])):
            f_nocache_copy(warm, cold, size, args.chunk_mb << 20)
            fd = os.open(cold, os.O_RDONLY)
            for flag, value in flags:
                fcntl.fcntl(fd, flag, value)
            os.lseek(fd, data_offset, 0)
            buf = bytearray(8 << 20)
            while True:
                n = os.readv(fd, [buf])
                if n == 0:
                    break
            os.close(fd)
            cache = mincore_resident_gib(cold)[0]
            _json({"mode": "calibration_flags", "label": label, "flags": flags,
                   "offset": data_offset, "resident_after_gib": _bytes_to_gib(cache)})

        for label, use_aligned in (("plain", False), ("aligned", True)):
            f_nocache_copy(warm, cold, size, args.chunk_mb << 20)
            cache0 = mincore_resident_gib(cold)[0]
            f = AlignedReader(cold) if use_aligned else open(cold, "rb")
            if not use_aligned:
                fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
            w = mx.load(f, format="safetensors")
            mx.eval(w)
            f.close()
            cache1 = mincore_resident_gib(cold)[0]
            _json({"mode": "calibration_mlx", "arm": label, "bytes": size,
                   "resident_before_gib": _bytes_to_gib(cache0),
                   "resident_after_gib": _bytes_to_gib(cache1),
                   "resident_delta_gib": _bytes_to_gib(cache1 - cache0),
                   "checksum": round(float(mx.sum(w["w"]).item()), 4)})
    finally:
        for path in (cold, warm):
            if path.exists():
                path.unlink()
    return 0


def mode_load(args):
    stage = Path(args.stage).expanduser()
    check_stage(stage)
    import mlx.core as mx
    from mlx_lm import load as mlx_lm_load

    files = {n: str(stage / n) for n in SHARDS}
    before = snapshot(stage)
    original_load = mx.load
    opened = []

    if args.arm in ("nocache", "aligned"):
        def wrapped(path, *a, **kw):
            if isinstance(path, (str, os.PathLike)):
                f = AlignedReader(path) if args.arm == "aligned" else open(os.fspath(path), "rb")
                if args.arm == "nocache":
                    fcntl.fcntl(f.fileno(), F_NOCACHE, 1)
                opened.append(f)
                try:
                    return original_load(f, *a, **kw)
                finally:
                    f.close()
            return original_load(path, *a, **kw)
        mx.load = wrapped

    result = {"mode": "load", "arm": args.arm, "stage": str(stage), "before": before}
    try:
        t0 = time.perf_counter()
        with mx.stream(mx.cpu):
            model, tokenizer = mlx_lm_load(str(stage))
            mx.eval(model.parameters())
        dt = time.perf_counter() - t0
        from mlx.utils import tree_flatten
        flat = tree_flatten(model.parameters())
        sums = [float(mx.sum(v).item()) for _, v in flat]
        checksum = round(sum(sums[:8]), 6)
        result.update({
            "load_seconds": round(dt, 3),
            "peak_rss_mb": round(peak_rss_mb(), 1),
            "rss_mb": current_rss_mb(),
            "mlx_peak_mb": round(mx.get_peak_memory() / MiB, 1),
            "patched_load_calls": len(opened),
            "checksum_first8": checksum,
            "checksum_all": round(sum(sums), 4),
            "tensors": len(flat),
            "after": snapshot(stage),
            "swap_delta_mb": None,
        })
        if before.get("swap_used_mb") is not None and result["after"].get("swap_used_mb") is not None:
            result["swap_delta_mb"] = round(result["after"]["swap_used_mb"] - before["swap_used_mb"], 1)
        _json(result)
    finally:
        mx.load = original_load
        for f in opened:
            if not f.closed:
                f.close()
    return 0


def mode_plan(args):
    _json({"mode": "plan", "f_nocache": F_NOCACHE, "page": PAGE, "shards": list(SHARDS),
           "stage": str(Path(args.stage).expanduser())})
    return 0


def main(argv=None):
    if sys.platform != "darwin":
        raise SystemExit("this probe needs macOS F_NOCACHE and mincore")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", default="~/Agent4Kernel/stage-w8-s3")
    parser.add_argument("--chunk-mb", type=int, default=8)
    sub = parser.add_subparsers(dest="mode", required=True)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--stage", default=argparse.SUPPRESS)
    common.add_argument("--chunk-mb", type=int, default=argparse.SUPPRESS)
    sub.add_parser("plan", parents=[common])
    p_hash = sub.add_parser("hash", parents=[common])
    p_hash.add_argument("--buffered", action="store_true", help="hash through the page cache")
    p_io = sub.add_parser("io", parents=[common])
    p_io.add_argument("--cold", action="store_true", help="also run the cold scratch A/B")
    p_io.add_argument("--cold-mib", type=int, default=1024)
    p_load = sub.add_parser("load", parents=[common])
    p_load.add_argument("--mode", dest="arm", choices=("stock", "nocache", "aligned"),
                        required=True)
    p_copy = sub.add_parser("copy", parents=[common])
    p_copy.add_argument("--dest", required=True)
    p_cal = sub.add_parser("calibrate", parents=[common])
    p_cal.add_argument("--tmp", default="/tmp")
    args = parser.parse_args(argv)
    if not hasattr(args, "chunk_mb"):
        args.chunk_mb = parser.get_default("chunk_mb")
    return {"plan": mode_plan, "hash": mode_hash, "io": mode_io, "load": mode_load,
            "copy": mode_copy, "calibrate": mode_calibrate}[args.mode](args)


if __name__ == "__main__":
    sys.exit(main())
