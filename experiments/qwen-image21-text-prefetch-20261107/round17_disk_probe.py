#!/usr/bin/env python3
"""Round 17 (prefetch session) — text-encoder disk I/O quantification.

Pure disk-level measurements, no GPU / no MLX / no Metal locks:

  A. per-layer byte ranges from the real SafeTensors headers
  B. cold sequential read time (F_NOCACHE, bypasses the VM page cache)
  C. warm read time (page-cache resident)
  D. madvise(MADV_DONTNEED) drop-cache self-check
  E. prefetch-overlap simulation at three compute budgets:
     main = read layer i (normal fd) + sleep(compute_i);
     background = read layer i+1 while main sleeps.
     Baseline arm = same loop without the background reader.
  F. madvise(MADV_WILLNEED) variant of E (kernel-async readahead).

Checkpoint: /tmp/qwenimg-c78-verify (snapshot c78c0880, round-14 provenance).
"""
import ctypes
import ctypes.util
import fcntl
import json
import mmap
import os
import struct
import sys
import threading
import time

BASE = "/tmp/qwenimg-c78-verify/text_encoder"
CHUNK = 32 << 20
F_NOCACHE = 48  # macOS fcntl: do not cache the data read through this fd
MADV_DONTNEED = 4
MADV_WILLNEED = 3

libc = ctypes.CDLL(ctypes.util.find_library("c"))
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int,
                      ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.restype = ctypes.c_int
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.restype = ctypes.c_int
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]


def parse_ranges():
    """Return ({layer: [(file, start, end)]}, total_bytes, header_stats)."""
    ranges = {}
    for entry in sorted(os.listdir(BASE)):
        if not entry.endswith(".safetensors"):
            continue
        path = os.path.join(BASE, entry)
        real = os.path.realpath(path)
        with open(real, "rb") as f:
            hlen = struct.unpack("<Q", f.read(8))[0]
            header = json.loads(f.read(hlen))
        payload0 = 8 + hlen
        for name, info in header.items():
            if name == "__metadata__":
                continue
            s, e = info["data_offsets"]
            parts = name.split(".")
            key = int(parts[1]) if parts[0] == "layers" else -1
            ranges.setdefault(key, []).append((real, payload0 + s, payload0 + e))
    for rs in ranges.values():
        rs.sort(key=lambda r: (r[0], r[1]))
    total = sum(e - s for rs in ranges.values() for _, s, e in rs)
    return ranges, total


def open_nocache(path):
    fd = os.open(path, os.O_RDONLY)
    fcntl.fcntl(fd, fcntl.F_SETNOSIGPIPE, 1) if False else None
    fcntl.fcntl(fd, F_NOCACHE, 1)
    return fd


def read_ranges(ranges, nocache=False):
    """Read every range; return (bytes, seconds)."""
    t0 = time.perf_counter()
    total = 0
    fds = {}
    sink = 0
    for path, s, e in ranges:
        fd = fds.get(path)
        if fd is None:
            fd = open_nocache(path) if nocache else os.open(path, os.O_RDONLY)
            fds[path] = fd
        pos = s
        while pos < e:
            n = min(CHUNK, e - pos)
            data = os.pread(fd, n, pos)
            sink += data[0] if data else 0
            pos += len(data)
        total += e - s
    for fd in fds.values():
        os.close(fd)
    return total, time.perf_counter() - t0


def _mmap_ro(path):
    size = os.path.getsize(path)
    fd = os.open(path, os.O_RDONLY)
    addr = libc.mmap(None, ctypes.c_size_t(size), 1, 1, fd, 0)  # PROT_READ, MAP_SHARED
    os.close(fd)
    if addr in (None, ctypes.c_void_p(-1).value):
        raise OSError(f"mmap {path} failed")
    return addr, size


def drop_cache(paths):
    """Purge clean file-backed pages via MADV_DONTNEED on a shared RO mmap."""
    for path in paths:
        addr, size = _mmap_ro(path)
        rc = libc.madvise(ctypes.c_void_p(addr), ctypes.c_size_t(size), MADV_DONTNEED)
        if rc != 0:
            raise OSError(f"madvise(DONTNEED) rc={rc}")
        libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))


def willneed(path, s, e):
    """Async page-in hint for one file range."""
    addr, size = _mmap_ro(path)
    libc.madvise(ctypes.c_void_p(addr + s), ctypes.c_size_t(e - s), MADV_WILLNEED)
    libc.munmap(ctypes.c_void_p(addr), ctypes.c_size_t(size))


def layer_bytes(ranges, i):
    return sum(e - s for _, s, e in ranges[i])


def fmt(t):
    return f"{t:7.3f} s"


def main():
    ranges, total = parse_ranges()
    layers = sorted(ranges)
    print(f"layers: {len(layers) - 1} (+ root), total {total/1e9:.3f} GB")
    per = {i: layer_bytes(ranges, i) for i in layers}
    print(f"per-layer MB: root={per[-1]/1e6:.1f} "
          f"layers={per[0]/1e6:.1f} x {len(layers)-1}")
    order = [-1] + [i for i in layers if i >= 0]

    if os.environ.get("SKIP_READS") != "1":
        # ---- B: cold read, F_NOCACHE ----
        print("\n== B: cold read (F_NOCACHE) ==")
        cold_total = 0.0
        cold_bytes = 0
        for i in order:
            b, dt = read_ranges(ranges[i], nocache=True)
            cold_bytes += b
            cold_total += dt
            if i in (-1, 0, 1, 2, 34, 35):
                print(f"  layer {i:>3}: {b/1e6:7.1f} MB in {fmt(dt)} "
                      f"({b/dt/1e9:.2f} GB/s)")
        print(f"  TOTAL {cold_bytes/1e9:.3f} GB in {fmt(cold_total)} "
              f"({cold_bytes/cold_total/1e9:.2f} GB/s)")

        # ---- C: warm read ----
        print("\n== C: warm read (page cache, just-touched) ==")
        warm_total = 0.0
        warm_bytes = 0
        for i in order:
            b, dt = read_ranges(ranges[i])
            warm_bytes += b
            warm_total += dt
        print(f"  TOTAL {warm_bytes/1e9:.3f} GB in {fmt(warm_total)} "
              f"({warm_bytes/warm_total/1e9:.2f} GB/s)")

    # ---- D: drop-cache self-check ----
    print("\n== D: MADV_DONTNEED self-check (layer 0 after purge) ==")
    drop_cache({r[0] for rs in ranges.values() for r in rs})
    b, dt = read_ranges(ranges[0])
    print(f"  layer 0 after purge: {b/1e6:.1f} MB in {fmt(dt)} "
          f"({b/dt/1e9:.2f} GB/s) -> purge {'WORKS' if dt > 0.5 else 'BROKEN'}")

    # ---- E/F: prefetch overlap simulation ----
    computes = {"short(T=55)": 0.020, "medium(T=917)": 0.120, "long(T=2034)": 0.250}
    for label, compute in computes.items():
        for mode in ("baseline", "thread", "madvise"):
            drop_cache({r[0] for rs in ranges.values() for r in rs})
            stop = threading.Event()
            done = threading.Event()
            queue = []
            lock = threading.Lock()

            def worker():
                while True:
                    with lock:
                        job = queue.pop(0) if queue else None
                    if job is None:
                        if stop.is_set():
                            return
                        done.wait(0.005)
                        continue
                    i = job
                    if mode == "madvise":
                        for path, s, e in ranges[i]:
                            willneed(path, s, e)
                    else:
                        read_ranges(ranges[i])

            t0 = time.perf_counter()
            bg = threading.Thread(target=worker)
            bg.start()
            for k, i in enumerate(order):
                read_ranges(ranges[i])  # cache-hit if the prefetcher finished
                with lock:
                    if k + 1 < len(order) and mode != "baseline":
                        queue.append(order[k + 1])
                time.sleep(compute)
            stop.set()
            bg.join()
            print(f"  E/{label:15s} {mode:8s}: {fmt(time.perf_counter() - t0)} "
                  f"(compute {compute*36:.2f} s serial floor)")


if __name__ == "__main__":
    main()
