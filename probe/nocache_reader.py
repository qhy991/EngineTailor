#!/usr/bin/env python3
"""Page-aligned F_NOCACHE reader shared by the #589 probe and the S3 load path.

macOS `F_NOCACHE` bypasses the unified buffer cache only when each `pread` starts
page-aligned. MLX's safetensors loader preads every tensor at its data offset, so
`mx.load(path)` itself cannot use it; passing a file object whose reads stay
page-aligned can (see issue #589). This module is the single implementation used
by `probe/nocache_stage_probe.py` and by the S3 load path in
`probe/dlite_target_w8_screen.py`:

* `AlignedReader`: a file-like reader over one `pread`-aligned mapping.
* `mincore_resident_gib` / `vm_stat` / `swap_mb`: page-cache and pressure probes
  (`mincore` reports vnode pages, not process RSS).
* `patch_mx_load`: a call-layer context manager that routes `mx.load(path)`
  through `AlignedReader`. It never edits `mlx.core.load` itself; the original
  function is restored on exit.

The reader is usable on any POSIX host, but only macOS actually has F_NOCACHE;
elsewhere `AlignedReader` keeps the page-aligned reads and skips the flag.
"""
from __future__ import annotations

import ctypes
import fcntl
import hashlib
import mmap
import os
from pathlib import Path

F_NOCACHE = 48  # macOS fcntl(2): do not keep these pages in the unified buffer cache
PAGE = os.sysconf("SC_PAGE_SIZE")
CHUNK = 8 << 20
MiB = float(1 << 20)
GiB = float(1 << 30)

_LIBC = ctypes.CDLL(None, use_errno=True)
_LIBC.mincore.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_char_p]
_LIBC.mincore.restype = ctypes.c_int

_MACOS = os.uname().sysname == "Darwin"


def _run(argv, timeout=15):
    """Return stdout when the command succeeds, otherwise None. Never raises."""
    import subprocess
    try:
        out = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout if out.returncode == 0 else None


def _bytes_to_gib(n):
    return round(n / GiB, 4)


def vm_stat():
    """Selected `vm_stat` page counts in GiB; empty when the host has no vm_stat."""
    import re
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
    """`vm.swapusage` used in MB, or None when the host does not report it."""
    import re
    out = _run(["/usr/sbin/sysctl", "-n", "vm.swapusage"])
    if not out:
        return None
    m = re.search(r"used\s*=\s*([\d.]+)([MG])", out)
    return float(m.group(1)) * (1024.0 if m.group(2) == "G" else 1.0) if m else None


def mincore_resident_gib(path):
    """Resident bytes of a file in the unified buffer cache, via mincore() on a mapping.

    A read-only copy-on-write mapping is used only to obtain an address; mincore()
    itself does not fault pages in. This reports vnode page residency, not process
    RSS. Returns (resident_bytes, file_size).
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


def resident_gib(paths):
    """Total vnode-page residency of `paths` in GiB."""
    return _bytes_to_gib(sum(mincore_resident_gib(p)[0] for p in paths))


class AlignedReader:
    """File-like reader whose every pread starts on a page boundary.

    macOS F_NOCACHE bypasses the unified buffer cache only when the read starts
    page-aligned: an unaligned 512 MiB read at offset 98 cached the whole file in
    the calibration, while the same read at offset 0 stayed out. MLX's
    safetensors loader preads each tensor at its own (usually unaligned) data
    offset, so this shim aligns the start down, reads through the request in
    CHUNK-sized preads with F_NOCACHE, and copies out the requested slice.
    """

    def __init__(self, path, chunk=CHUNK):
        self.path = os.fspath(path)
        self.fd = os.open(self.path, os.O_RDONLY)
        if _MACOS:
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

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False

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

    def read(self, n=-1):
        """Read up to `n` bytes (all remaining when `n` is negative)."""
        remaining = self.size - self.pos if n is None or n < 0 else min(n, self.size - self.pos)
        if remaining <= 0:
            return b""
        buf = bytearray(remaining)
        self.readinto(buf)
        return bytes(buf)


def sha256_aligned(path, chunk=CHUNK):
    """sha256 of `path` read entirely through `AlignedReader` (no added page cache)."""
    path = Path(path)
    digest = hashlib.sha256()
    with AlignedReader(path, chunk=chunk) as reader:
        buf = bytearray(min(chunk, max(reader.size, 1)))
        remaining = reader.size
        while remaining:
            n = min(len(buf), remaining)
            view = memoryview(buf)[:n]
            got = reader.readinto(view)
            digest.update(view[:got])
            remaining -= got
    return digest.hexdigest()


class patch_mx_load:
    """Route `mx.load(path)` through `AlignedReader` for the duration of a block.

    Only the call layer is touched: `mlx.core.load` itself is unchanged, and the
    original attribute is restored on exit. A file-like argument is passed
    through untouched. Use it where MLX is loaded, e.g.::

        import mlx.core as mx
        with patch_mx_load(mx), mx.stream(mx.cpu):
            model, tokenizer = mlx_lm.load(staged_dir)
    """

    def __init__(self, mx, enabled=True):
        self.mx = mx
        self.enabled = enabled
        self.readers = []
        self._original = None
        self._patched = False

    def __enter__(self):
        self._original = getattr(self.mx, "load", None)
        if not self.enabled or self._original is None:
            self.enabled = False
            return self
        original = self._original

        def wrapped(path, *args, **kwargs):
            if isinstance(path, (str, os.PathLike)):
                reader = AlignedReader(path)
                self.readers.append(reader)
                try:
                    return original(reader, *args, **kwargs)
                finally:
                    reader.close()
            return original(path, *args, **kwargs)

        self.mx.load = wrapped
        self._patched = True
        return self

    def __exit__(self, *exc):
        if self._patched:
            self.mx.load = self._original
        for reader in self.readers:
            if not reader.closed:
                reader.close()
        return False

    @property
    def calls(self):
        return len(self.readers)
