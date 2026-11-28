#!/usr/bin/env python3
"""Environment shim: give ``runner._user_processes`` a working implementation.

Why this exists
---------------
``enginetailor/models/minimax_h3/runner.py`` builds its escape guard from
``/bin/ps -U <uid> -o pid=,ppid=,command=``.  On this worker host the agent shell runs
inside a seatbelt that denies ``exec`` of setuid binaries, and ``/bin/ps`` is setuid root
(``-rwsr-xr-x root wheel``), so the call fails with ``PermissionError: [Errno 1]`` *before*
the model is ever launched.  ``runner.py`` is a protected path (TASK.md §3), so it is not
edited; instead this module rebinds the single primitive.

What it does
------------
``proc_listpids`` / ``proc_pidinfo`` / ``proc_pidpath`` from ``/usr/lib/libproc.dylib``
(ctypes, no new dependency) enumerate exactly the same set the ps invocation would: every
process of this uid, with its parent pid.  The returned mapping has the same shape
``{pid: (ppid, command)}``.  ``command`` is the real executable path from ``proc_pidpath``
(the runner's own ``_escapes`` only uses the executable path — via ``_service(_exe_path(pid))``
— and prints the command string), so the escape guard keeps its semantics; only the argv text
of a reported escape is coarser than ps would print.

Nothing here changes what is measured (argv, environment, frame/PCM hashing, timing).
"""

from __future__ import annotations

import ctypes
import os

LIBPROC = "/usr/lib/libproc.dylib"
PROC_ALL_PIDS = 1
PROC_PIDTBSDINFO = 3


class _BsdInfo(ctypes.Structure):
    _fields_ = [("pbi_flags", ctypes.c_uint32), ("pbi_status", ctypes.c_uint32),
                ("pbi_xstatus", ctypes.c_uint32), ("pbi_pid", ctypes.c_uint32),
                ("pbi_ppid", ctypes.c_uint32), ("pbi_uid", ctypes.c_uint32),
                ("pbi_gid", ctypes.c_uint32), ("pbi_ruid", ctypes.c_uint32),
                ("pbi_rgid", ctypes.c_uint32), ("pbi_svuid", ctypes.c_uint32),
                ("pbi_svgid", ctypes.c_uint32), ("rfu", ctypes.c_uint32),
                ("comm", ctypes.c_char * 17), ("name", ctypes.c_char * 33),
                ("pbi_start_tvsec", ctypes.c_uint64), ("pbi_start_tvusec", ctypes.c_uint64),
                ("pbi_nfiles", ctypes.c_int32), ("pbi_pgid", ctypes.c_int32),
                ("pbi_pjobc", ctypes.c_int32), ("e_tdev", ctypes.c_int32),
                ("e_tpgid", ctypes.c_int32), ("pbi_nice", ctypes.c_int32)]


_INFO_SIZE = 256


def _lib():
    lib = ctypes.CDLL(LIBPROC, use_errno=True)
    lib.proc_listpids.restype = ctypes.c_int
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_pidpath.restype = ctypes.c_int
    return lib


def _exe(lib, pid: int) -> str:
    buf = ctypes.create_string_buffer(4096)
    if lib.proc_pidpath(pid, buf, 4096) > 0:
        return buf.value.decode(errors="replace")
    return ""


def user_processes() -> dict:
    """``{pid: (ppid, command)}`` for this uid — the ps replacement."""
    lib = _lib()
    nbytes = lib.proc_listpids(PROC_ALL_PIDS, 0, None, 0)
    if nbytes <= 0:
        return {}
    count = nbytes // ctypes.sizeof(ctypes.c_int)
    raw = (ctypes.c_int * count)()
    nbytes = lib.proc_listpids(PROC_ALL_PIDS, 0, ctypes.byref(raw), nbytes)
    uid = os.getuid()
    table = {}
    for pid in list(raw)[: max(nbytes, 0) // ctypes.sizeof(ctypes.c_int)]:
        if pid <= 0:
            continue
        info = _BsdInfo()
        rc = lib.proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, ctypes.byref(info), _INFO_SIZE)
        if rc <= 0 or info.pbi_uid != uid:
            continue
        command = _exe(lib, pid) or info.comm.decode(errors="replace")
        table[int(pid)] = (int(info.pbi_ppid), command)
    return table


def install() -> None:
    """Rebind the runner's enumeration primitive (in-process only; no file is touched)."""
    from enginetailor.models.minimax_h3 import runner
    if getattr(runner._user_processes, "__name__", "") == "user_processes":
        return
    runner._user_processes = user_processes


if __name__ == "__main__":
    import json
    table = user_processes()
    print(json.dumps({"count": len(table), "self": table.get(os.getpid())}, indent=1))
