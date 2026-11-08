#!/usr/bin/env python3
"""Microbench: madvise(MADV_DONTNEED) vs madvise(MADV_FREE) on a 386 MB
file-backed range (one text-encoder layer), idle vs concurrent disk read.

Measures: call latency, and the vm_stat effect (inactive/purgeable/free).
For MADV_FREE also verifies the pages are actually reclaimed under memory
pressure without swap. This picks the eviction primitive for round 19.
"""
import ctypes, os, re, subprocess, sys, threading, time

libc = ctypes.CDLL("/usr/lib/libc.dylib", use_errno=True)
libc.mmap.restype = ctypes.c_void_p
libc.mmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_long]
libc.madvise.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int]
libc.munmap.argtypes = [ctypes.c_void_p, ctypes.c_size_t]

PROT_READ, MAP_PRIVATE = 1, 0x02
MADV_DONTNEED, MADV_FREE = 4, 5
PAGE = 16384
SHARD = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d/text_encoder/4.safetensors"
SPAN = 386 * 1024 * 1024  # one layer


def vmstat():
    out = subprocess.run(["vm_stat"], capture_output=True, text=True).stdout
    def g(name):
        m = re.search(rf"{name}:\s+(\d+)", out)
        return int(m.group(1)) if m else 0
    return {"free": g("Pages free"), "active": g("Pages active"),
            "inactive": g("Pages inactive"), "spec": g("Pages speculative"),
            "purgeable": g("Pages purgeable"), "swapouts": g("Swapouts")}


def warm(fd, offset, length):
    """Read the range into page cache (like the prefetch worker)."""
    os.lseek(fd, offset, os.SEEK_SET)
    left, chunk = length, 8 << 20
    while left > 0:
        buf = os.read(fd, min(chunk, left))
        if not buf:
            break
        left -= len(buf)


def advise(fd, offset, length, op):
    addr = libc.mmap(None, length, PROT_READ, MAP_PRIVATE, fd, offset)
    assert addr not in (None, ctypes.c_void_p(-1).value), f"mmap failed: {ctypes.get_errno()}"
    t0 = time.perf_counter()
    rc = libc.madvise(ctypes.c_void_p(addr), length, op)
    dt = time.perf_counter() - t0
    assert rc == 0, f"madvise failed: {ctypes.get_errno()}"
    libc.munmap(ctypes.c_void_p(addr), length)
    return dt


stop_flag = False
def bg_reader(fd):
    """Stream the shard sequentially, like the prefetch worker does."""
    off = 0
    while not stop_flag and off < 2 * 1024**3:
        try:
            os.pread(fd, 8 << 20, off)
        except OSError:
            break
        off += 8 << 20


def trial(op, name, contended):
    fd = os.open(SHARD, os.O_RDONLY)
    reader = None
    if contended:
        reader = threading.Thread(target=bg_reader, args=(fd,), daemon=True)
        reader.start()
        time.sleep(0.1)
    lat = []
    # three separate 386 MB spans, warmed then advised
    for k in range(3):
        off = (1 + k) * (512 * 1024 * 1024)
        before = vmstat()
        warm(fd, off, SPAN)
        mid = vmstat()
        dt = advise(fd, off, SPAN, op)
        after = vmstat()
        lat.append(dt)
        print(f"  {name} span{k}: advise={dt*1000:.1f} ms | "
              f"warm Δinact {(mid['inactive']-before['inactive'])*PAGE/2**20:+.0f} MB -> "
              f"advise Δinact {(after['inactive']-mid['inactive'])*PAGE/2**20:+.0f} MB, "
              f"Δpurge {(after['purgeable']-mid['purgeable'])*PAGE/2**20:+.0f} MB, "
              f"Δfree {(after['free']-mid['free'])*PAGE/2**20:+.0f} MB", flush=True)
    if contended:
        global stop_flag
        stop_flag = True
        reader.join(timeout=5)
        stop_flag = False
    os.close(fd)
    print(f"  {name}: median {sorted(lat)[1]*1000:.1f} ms", flush=True)


def pressure_test():
    """After MADV_FREE, force ~8 GB of allocations: purgeable must drain
    with no swap storm."""
    fd = os.open(SHARD, os.O_RDONLY)
    warm(fd, 512 * 1024 * 1024, SPAN)
    advise(fd, 512 * 1024 * 1024, SPAN, MADV_FREE)
    os.close(fd)
    before = vmstat()
    print(f"  pressure: before alloc purgeable={before['purgeable']*PAGE/2**20:.0f} MB "
          f"swapouts={before['swapouts']}", flush=True)
    blobs = []
    for _ in range(32):  # ~8 GB touched
        b = bytearray(256 * 1024 * 1024)
        for i in range(0, len(b), PAGE):
            b[i] = 1
        blobs.append(b)
    mid = vmstat()
    print(f"  pressure: after 8 GB alloc purgeable={mid['purgeable']*PAGE/2**20:.0f} MB "
          f"free={mid['free']*PAGE/2**20:.0f} MB swapouts Δ={mid['swapouts']-before['swapouts']}", flush=True)
    del blobs
    time.sleep(0.5)


if __name__ == "__main__":
    print("== idle ==", flush=True)
    trial(MADV_DONTNEED, "DONTNEED idle", False)
    trial(MADV_FREE, "FREE     idle", False)
    print("== contended (concurrent 8 MiB sequential reads) ==", flush=True)
    trial(MADV_DONTNEED, "DONTNEED busy", True)
    trial(MADV_FREE, "FREE     busy", True)
    print("== pressure after FREE ==", flush=True)
    pressure_test()
    print("DONE", flush=True)
