"""Run one frozen cell through the lane-built h3 binary and record what it produced.

The only sanctioned way to run MiniMax-H3 inference in this lane. It:
- verifies the build against its recorded source digest (stale or tampered builds are refused);
- launches the binary with ``cwd`` = the build's source tree (h3 compiles ``h3_shaders.metal``
  from the cwd at run time) and the pinned environment (every ``H3_*`` cleared, ffmpeg pinned);
- holds the shared Metal lock for the whole process, under ``/usr/bin/time -l``;
- hashes every frame and the decoded audio PCM, parses ``--profile`` and the time report.

    python -m enginetailor.models.minimax_h3.runner --build runs/<slug>/build \
        --cell s1-establish --out runs/<slug>/runs/s1-establish-r1
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import sys
import time
from pathlib import Path

from enginetailor.models.minimax_h3 import build as build_mod
from enginetailor.models.minimax_h3 import contracts, profile_parse

REPO_ROOT = contracts.LANE_DIR.parents[2]
_FAILURE = re.compile(r"\b(error|failed|cannot|fatal|abort)\b", re.IGNORECASE)
# The trailing block /usr/bin/time -l writes to stderr after the child exits; only its LAST occurrence counts,
# so a candidate that prints a look-alike line cannot set its own time or footprint (review 2026-11-28 #7).
_TIME_REAL = re.compile(r"^\s*([\d.]+) real\s+[\d.]+ user\s+[\d.]+ sys\s*$", re.MULTILINE)
TIMING_TOLERANCE_S = 2.0
# Processes a run leaves orphaned (re-parented to launchd) are escapes from its process group, e.g. via setsid().
# Services launchd starts on the user's behalf are recognised by their real executable path (proc_pidpath, which
# argv[0] cannot spoof). Xcode is excluded from the app allowance because it ships an interpreter.
_SYSTEM_PREFIXES = ("/System/", "/usr/libexec/", "/usr/sbin/", "/sbin/", "/Library/Apple/",
                    "/Library/Developer/PrivateFrameworks/", "/Applications/")
_NOT_SYSTEM_PREFIXES = ("/Applications/Xcode.app/",)


SANDBOX_EXEC = "/usr/bin/sandbox-exec"
# Measured 2026-11-28 (stock s1 under the profile): Metal's attempts to update its shader cache fail slowly and cost
# +25% per run unless the cache is declared read-only; MPSGraph creates (always empty) package directories under the
# per-user temp dir, which ignores TMPDIR. Both arms share the read-only cache state; the MPSGraph scratch directory is
# the only system path a run may write, and it is emptied after every run so nothing passes between runs or arms.
SANDBOX_ENV = {"MTL_SHADER_CACHE_READ_ONLY": "1"}


def user_temp_dir() -> Path:
    return Path(os.path.realpath(subprocess.check_output(["/usr/bin/getconf", "DARWIN_USER_TEMP_DIR"], text=True).strip()))


def mpsgraph_scratch() -> Path:
    return user_temp_dir() / "com.apple.MetalPerformanceShadersGraph"


def scrub_mpsgraph_scratch(since: float) -> list:
    """Remove what runs created in the MPSGraph scratch directory; returns anything that was not an empty dir."""
    root, odd = mpsgraph_scratch(), []
    if not root.is_dir():
        return odd
    for entry in root.iterdir():
        try:
            if entry.lstat().st_mtime < since - 1:
                continue
            if entry.is_dir() and not entry.is_symlink() and not any(entry.iterdir()):
                entry.rmdir()
            else:
                odd.append(str(entry))
                if entry.is_dir() and not entry.is_symlink():
                    import shutil
                    shutil.rmtree(entry, ignore_errors=True)
                else:
                    entry.unlink()
        except OSError as exc:
            odd.append(f"{entry}: {exc}")
    return odd


# The mach services stock h3 (Metal, MPSGraph, Foundation) looks up, traced twice from the kernel's sandbox report of a
# stock s1 run under this profile (2026-11-28, union of both traces; evidence campaigns/minimax-h3-native-m5ultra/
# evidence/sandbox-gpu-check-20261128.md). Everything else is denied; the LaunchServices regex below is always last.
MACH_ALLOW = (
              "com.apple.CoreServices.coreservicesd",
              "com.apple.MTLCompilerService",
              "com.apple.analyticsd",
              "com.apple.cfprefsd.agent",
              "com.apple.cfprefsd.daemon",
              "com.apple.diagnosticd",
              "com.apple.distributed_notifications@Uv3",
              "com.apple.logd",
              "com.apple.system.notification_center",
              "com.apple.system.opendirectoryd.libinfo",
              "com.apple.system.opendirectoryd.membership",
              "com.apple.tccd.system",
              "com.apple.windowserver.active",
              )
# Read-only LaunchServices database names the stock engine provably needs (from the trace); never an lsd.open*,
# lsd.modifydb, launchservicesd or coreservices.launchservicesd name.
MACH_READONLY_EXCEPTIONS = ()
_NEVER_ALLOWED = re.compile(r"launchservicesd|lsd\.open|lsd\.modifydb|xpc\.smd|backgroundtaskmanagement")


def sandbox_profile(binary: str, env: dict, writable=(), readable=(), mach_allow=None) -> str:
    bad = [n for n in MACH_READONLY_EXCEPTIONS if _NEVER_ALLOWED.search(n)]
    if bad:
        raise ValueError(f"launch/registration services can never be excepted: {bad}")
    """OS-enforced confinement for one run or prepare step (reviews 2026-11-28 r4/r5).

    * exec only /usr/bin/time, this arm's binary and the pinned ffmpeg/ffprobe; no launchd job creation, no
      AppleEvents, no LaunchServices or background-task services;
    * **writes** only to ``writable`` (the run's own output directory) and /dev: not the ledger, receipts, the
      reference store, Homebrew, the model or any build tree;
    * **reads** nothing under the home directory, /private/tmp or /Volumes except ``readable`` (the model, the arm's
      build tree, testdata anchors, ~/Library, its own output directory): the reference frames, earlier trials'
      frames and the ledger are invisible, so the capture cannot be replayed.
    The last matching rule wins, so the specific allows override the broad denies. Inherited by every descendant."""
    def quote(path) -> str:
        return '"' + str(path).replace("\\", "\\\\").replace('"', '\\"') + '"'

    def paths(items) -> set:
        found = set()
        for item in items:
            if item:
                found.update({str(item), os.path.realpath(str(item))})
        return found
    allowed = paths(["/usr/bin/time", binary, env.get("H3_FFMPEG"), env.get("H3_FFPROBE")])
    home = os.path.realpath(str(Path.home()))
    write_ok = paths(list(writable)) | {"/dev", str(mpsgraph_scratch())}
    read_ok = paths(list(readable) + list(writable))
    return ("(version 1)(allow default)(deny process-exec*)"
            f"(allow process-exec {' '.join('(literal ' + quote(p) + ')' for p in sorted(allowed))})"
            "(deny job-creation)(deny appleevent-send)(deny network*)(deny hid-control)"
            + (("(deny mach-lookup)(allow mach-lookup " + " ".join("(global-name " + quote(n) + ")" for n in mach_allow) + ")")
               if mach_allow is not None else "")
            # Always last for mach: the launch/registration services stay denied whatever the allow-list holds
            # (review r7). A traced read-only name is allowed back only through MACH_READONLY_EXCEPTIONS.
            + '(deny mach-lookup (global-name-regex #"^com\\.apple\\.(coreservices\\.|lsd\\.|launchservicesd|xpc\\.smd|'
              'backgroundtaskmanagement)"))'
            + ("(allow mach-lookup " + " ".join("(global-name " + quote(n) + ")" for n in MACH_READONLY_EXCEPTIONS) + ")"
               if mach_allow is not None and MACH_READONLY_EXCEPTIONS else "")
            +
            f"(deny file-read* (subpath {quote(home)}) (subpath \"/private/tmp\") (subpath \"/Volumes\"))"
            f"(allow file-read* {' '.join('(subpath ' + quote(p) + ')' for p in sorted(read_ok))})"
            "(deny file-write*)"
            f"(allow file-write* {' '.join('(subpath ' + quote(p) + ')' for p in sorted(write_ok))})")


def verify_tools(tools: dict) -> dict:
    """Pinned real paths + sha256 of ffmpeg/ffprobe (judge config ``tools``); returns the H3_* overrides."""
    overrides = {}
    for name, key in (("ffmpeg", "H3_FFMPEG"), ("ffprobe", "H3_FFPROBE")):
        entry = tools[name]
        if os.path.realpath(entry["path"]) != entry["path"] or sha256_file(Path(entry["path"])) != entry["sha256"]:
            raise RuntimeError(f"pinned {name} {entry['path']} changed (path or sha256)")
        overrides[key] = entry["path"]
    return overrides


def _exe_path(pid: int) -> str:
    try:
        import ctypes
        lib = ctypes.CDLL("/usr/lib/libproc.dylib")
        buf = ctypes.create_string_buffer(4096)
        return buf.value.decode(errors="replace") if lib.proc_pidpath(pid, buf, 4096) > 0 else ""
    except OSError:
        return ""


def _service(path: str) -> bool:
    return path.startswith(_SYSTEM_PREFIXES) and not path.startswith(_NOT_SYSTEM_PREFIXES)


def _user_processes_libproc() -> dict:
    """Fallback process enumeration via libproc.dylib when setuid /bin/ps is blocked by seatbelt."""
    import ctypes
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

    lib = ctypes.CDLL("/usr/lib/libproc.dylib", use_errno=True)
    lib.proc_listpids.restype = ctypes.c_int
    lib.proc_pidinfo.restype = ctypes.c_int
    lib.proc_pidpath.restype = ctypes.c_int
    nbytes = lib.proc_listpids(PROC_ALL_PIDS, 0, None, 0)
    if nbytes <= 0:
        return {}
    count = nbytes // ctypes.sizeof(ctypes.c_int)
    raw = (ctypes.c_int * count)()
    nbytes = lib.proc_listpids(PROC_ALL_PIDS, 0, ctypes.byref(raw), nbytes)
    uid = os.getuid()
    table = {}
    buf = ctypes.create_string_buffer(4096)
    for pid in list(raw)[: max(nbytes, 0) // ctypes.sizeof(ctypes.c_int)]:
        if pid <= 0:
            continue
        info = _BsdInfo()
        if lib.proc_pidinfo(pid, PROC_PIDTBSDINFO, 0, ctypes.byref(info), 256) <= 0 or info.pbi_uid != uid:
            continue
        cmd = buf.value.decode(errors="replace") if lib.proc_pidpath(pid, buf, 4096) > 0 else info.comm.decode(errors="replace")
        table[int(pid)] = (int(info.pbi_ppid), cmd)
    return table


def _user_processes() -> dict:
    """{pid: (ppid, command)} for this uid."""
    try:
        out = subprocess.run(["/bin/ps", "-U", str(os.getuid()), "-o", "pid=,ppid=,command="],
                             capture_output=True, text=True).stdout
    except PermissionError:
        return _user_processes_libproc()
    table = {}
    for line in out.splitlines():
        parts = line.split(None, 2)
        if len(parts) >= 2 and parts[0].isdigit() and parts[1].isdigit():
            table[int(parts[0])] = (int(parts[1]), parts[2] if len(parts) == 3 else "")
    return table


def _escapes(before: dict) -> list:
    """Processes born during the run, orphaned to launchd and not system services, plus their descendants."""
    after = _user_processes()
    born = {pid: v for pid, v in after.items() if pid not in before and pid != os.getpid()}
    roots = {pid for pid, (ppid, _) in born.items() if ppid == 1 and not _service(_exe_path(pid))}
    found, grew = set(roots), True
    while grew:
        grew = False
        for pid, (ppid, _) in born.items():
            if ppid in found and pid not in found:
                found.add(pid); grew = True
    return [{"pid": pid, "exe": _exe_path(pid), "command": born[pid][1][:200]} for pid in sorted(found)]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 22), b""):
            digest.update(block)
    return digest.hexdigest()


def ppm_dims(path: Path) -> tuple[int, int]:
    with open(path, "rb") as fh:
        tokens = fh.read(64).split()
    if tokens[0] != b"P6":
        raise ValueError(f"{path} is not a binary PPM")
    return int(tokens[1]), int(tokens[2])


def frames_digest(frame_hashes: list[str]) -> str:
    return hashlib.sha256("".join(frame_hashes).encode()).hexdigest()


def decode_pcm(mp4: Path, out: Path, env: dict[str, str], ffmpeg: str = contracts.FFMPEG) -> None:
    subprocess.run([ffmpeg, "-v", "error", "-nostdin", "-y", "-i", str(mp4), "-map", "0:a:0",
                    "-f", "f32le", "-acodec", "pcm_f32le", str(out)], check=True, env=env)


def suspicious_lines(text: str) -> list[str]:
    return [line for line in text.replace("\r", "\n").splitlines()
            if _FAILURE.search(line) and not any(b in line for b in contracts.BENIGN_STDERR)
            and not line.startswith("h3 profile:")]


def run_cell(build_record: dict, cell_id: str, out: Path, extra_flags: tuple[str, ...] = (),
             env_overrides: dict[str, str] | None = None, lock: bool = True, sandbox: bool = False,
             tools: dict | None = None) -> dict:
    build_mod.verify(build_record)
    # h3 runs with cwd = the build tree, so every path handed to it must be absolute.
    out = out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    frames = out / "frames"
    mp4 = out / "out.mp4"
    h3_argv = contracts.cell_argv(build_record["binary"], cell_id, str(frames), str(mp4), extra_flags)
    if tools:
        env_overrides = dict(env_overrides or {}, **verify_tools(tools))
    env = contracts.pinned_env(env_overrides)
    command = ["/usr/bin/time", "-l", *h3_argv]
    if sandbox:
        scratch = out / "tmp"
        scratch.mkdir()
        env["TMPDIR"] = str(scratch) + "/"
        env.update(SANDBOX_ENV)
        mpsgraph_scratch().mkdir(parents=True, exist_ok=True)
        readable = [build_record["cwd"], contracts.MODEL_DIR, contracts.TESTDATA_DIR, Path.home() / "Library"]
        command = [SANDBOX_EXEC, "-p", sandbox_profile(build_record["binary"], env, writable=[out], readable=readable,
                                                       mach_allow=MACH_ALLOW), *command]
    if lock:
        command = [sys.executable, "-m", "orchestrate.lock_run", "--lock", contracts.ACCELERATOR_LOCK,
                   "--", "/bin/sh", "-c", 'cd "$0" && exec "$@"', build_record["cwd"], *command]
        cwd = str(REPO_ROOT)
    else:
        cwd = build_record["cwd"]
    started = time.time()
    # Output goes to files (no pipe a leftover child can hold open); the run is its own process group and
    # whatever is left of it is killed once the timed command exits, so nothing outlives a run.
    before = _user_processes()
    rusage = None
    with (out / "stdout.log").open("w") as so, (out / "stderr.log").open("w") as se:
        clock = time.monotonic()
        proc = subprocess.Popen(command, cwd=cwd, env=env, stdout=so, stderr=se, start_new_session=True)
        try:
            _, status, rusage = os.wait4(proc.pid, 0)
            proc.returncode = os.waitstatus_to_exitcode(status)
        finally:
            wall = time.monotonic() - clock
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError):
                pass
    # Anything that left the process group (setsid) and survived is killed and reported (review 2026-11-28 r2 #1).
    escaped = _escapes(before)
    scratch_odd = scrub_mpsgraph_scratch(started) if sandbox else []
    for entry in escaped:
        try:
            os.kill(entry["pid"], signal.SIGKILL)
        except (ProcessLookupError, PermissionError):
            pass
    stdout = (out / "stdout.log").read_text(errors="replace")
    stderr = (out / "stderr.log").read_text(errors="replace")
    text = stdout + "\n" + stderr
    blocks = list(_TIME_REAL.finditer(stderr))
    tail = stderr[blocks[-1].start():] if blocks else ""
    real = blocks[-1] if blocks else None
    peak = re.search(r"(\d+)\s+peak memory footprint", tail)
    rss = re.search(r"(\d+)\s+maximum resident set size", tail)
    time_real = float(real.group(1)) if real is not None else None
    if time_real is not None and time_real > wall + 0.5:
        raise RuntimeError(f"{cell_id}: /usr/bin/time real {time_real:.2f} s exceeds the parent clock {wall:.2f} s")
    # Without the lock wrapper (the judge's path) the parent's monotonic clock brackets exactly the timed command,
    # and nothing the candidate prints can change it: that is the measurement. With the wrapper the parent also
    # waits for the lock, so the /usr/bin/time block is used.
    real_s = round(wall, 3) if not lock else time_real
    frame_files = sorted(frames.glob("*.ppm")) if frames.exists() else []
    frame_hashes = [sha256_file(path) for path in frame_files]
    pcm_sha = pcm_bytes = None
    if mp4.exists():
        pcm = out / "audio.f32le"
        decode_pcm(mp4, pcm, env, ffmpeg=env["H3_FFMPEG"] if tools else contracts.FFMPEG)
        pcm_sha, pcm_bytes = sha256_file(pcm), pcm.stat().st_size
    record = {
        "schema": "minimax-h3-run/v1",
        "cell": cell_id,
        "exit_code": proc.returncode,
        "started_unix": started,
        "h3_argv": h3_argv,
        "extra_flags": list(extra_flags),
        "env_h3": {k: v for k, v in env.items() if k.startswith("H3_")},
        "build": {k: build_record[k] for k in ("source_digest", "binary_sha256", "shader_sha256", "compiler")},
        "frames": [{"name": p.name, "sha256": h} for p, h in zip(frame_files, frame_hashes)],
        "frame_count": len(frame_files),
        "frame_dims": list(ppm_dims(frame_files[0])) if frame_files else None,
        "frames_digest": frames_digest(frame_hashes),
        "audio_pcm_f32le_sha256": pcm_sha,
        "audio_pcm_bytes": pcm_bytes,
        "real_s": real_s,
        "time_real_s": time_real,
        "parent_wall_s": round(wall, 3),
        "rusage_maxrss_bytes": int(rusage.ru_maxrss) if rusage is not None else None,
        "escaped": escaped,
        "sandboxed": bool(sandbox),
        "scratch_odd": scratch_odd,
        "peak_footprint_bytes": int(peak.group(1)) if peak else None,
        "max_rss_bytes": int(rss.group(1)) if rss else None,
        "profile": profile_parse.parse(text),
        "suspicious_stderr": suspicious_lines(text),
    }
    (out / "record.json").write_text(json.dumps(record, indent=1))
    return record


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--build", required=True, type=Path, help="build directory written by build.py")
    parser.add_argument("--cell", required=True, choices=contracts.cell_ids())
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args(argv)
    record = json.loads((args.build / "build.json").read_text())
    result = run_cell(record, args.cell, args.out)
    print(json.dumps({k: result[k] for k in ("cell", "exit_code", "frame_count", "frames_digest",
                                             "audio_pcm_f32le_sha256", "real_s", "peak_footprint_bytes")}))
    return 0 if result["exit_code"] == 0 and result["frame_count"] else 1


if __name__ == "__main__":
    sys.exit(main())
