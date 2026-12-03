"""CPU-only checks of the judge's SANDBOXED prepare step (infra 2026-12-03c): private TMPDIR, leftovers, MPSGraph scrub.

A compiled C stub stands in for h3 (a shell-script stub would need /bin/sh, which the profile does not let it exec).
The MPSGraph scratch directory is redirected to a temp dir, so the real per-user one is never touched.
No Metal, no model, no GPU lock.
"""
import os, subprocess, sys, tempfile, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import minimax_h3_judge as judge  # noqa: E402
from enginetailor.models.minimax_h3 import contracts as real_contracts, runner  # noqa: E402

judge.PREPARE_RUN_TIMEOUT_S = 6
STUB_C = r'''
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <sys/stat.h>
#include <sys/time.h>
#include <sys/xattr.h>
static int put(const char *dir, const char *name, const char *body) {
    char path[4096]; snprintf(path, sizeof path, "%s/%s", dir, name);
    FILE *f = fopen(path, "w"); if (!f) { perror(path); return 1; }
    fputs(body, f); fclose(f); return 0;
}
int main(void) {
    const char *mode = getenv("STUB_MODE"), *tmp = getenv("TMPDIR"), *mps = getenv("STUB_MPS");
    const char *home_tmp = getenv("STUB_DENIED_DIR");
    char t[4096]; snprintf(t, sizeof t, "%s", tmp ? tmp : "");
    size_t n = strlen(t); if (n && t[n - 1] == '/') t[n - 1] = 0;
    if (!strcmp(mode, "llvm_like")) {            /* create, map-sized write, remove: what Metal's LLVM does */
        if (put(t, "payload-123.bin", "payload")) return 134;
        char p[4096]; snprintf(p, sizeof p, "%s/payload-123.bin", t); unlink(p);
    } else if (!strcmp(mode, "leave_tmp")) {
        if (put(t, "payload-123.bin", "payload")) return 134;
    } else if (!strcmp(mode, "hidden_tmp")) {
        if (put(t, ".hidden", "x")) return 134;
    } else if (!strcmp(mode, "rm_tmp")) {
        if (rmdir(t)) { perror("rmdir"); return 1; }
    } else if (!strcmp(mode, "symlink_tmp")) {
        char e[4096]; if (!getcwd(e, sizeof e)) return 1;   /* the (writable) build tree: a real, readable target */
        if (rmdir(t) || symlink(e, t)) { perror("swap"); return 1; }
    } else if (!strcmp(mode, "mps_empty_dir")) {
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-1-stub", mps); if (mkdir(d, 0755)) return 1;
    } else if (!strcmp(mode, "mps_leave")) {
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-2-stub", mps); if (mkdir(d, 0755)) return 1;
        if (put(d, "state.bin", "carried")) return 1;
    } else if (!strcmp(mode, "mps_old_write")) {  /* stash inside an older (pre-existing) entry */
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-0-old/scratchPad_0", mps);
        if (put(d, "stash.bin", "carried")) return 1;
    } else if (!strcmp(mode, "mps_backdate")) {   /* new entry, mtime set an hour back */
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-3-stub", mps); if (mkdir(d, 0755)) return 1;
        if (put(d, "state.bin", "carried")) return 1;
        struct timeval tv[2]; gettimeofday(&tv[0], NULL); tv[0].tv_sec -= 3600; tv[1] = tv[0];
        char f[4096]; snprintf(f, sizeof f, "%s/state.bin", d); utimes(f, tv); utimes(d, tv);
    } else if (!strcmp(mode, "mps_xattr")) {      /* data in an xattr of an older entry */
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-0-old", mps);
        if (setxattr(d, "com.enginetailor.stash", "carried", 7, 0, 0)) { perror("setxattr"); return 1; }
    } else if (!strcmp(mode, "mps_delete_old")) { /* like a temp-dir prune: carries no data */
        char d[4096]; snprintf(d, sizeof d, "%s/mpsgraph-0-old/scratchPad_0", mps);
        rmdir(d);                                 /* attempt 2 finds it gone already */
        snprintf(d, sizeof d, "%s/mpsgraph-0-old", mps); rmdir(d);
    } else if (!strcmp(mode, "chmod_tmp")) {
        if (put(t, "x", "x")) return 134;
        if (chmod(t, 0)) { perror("chmod"); return 1; }
    } else if (!strcmp(mode, "denied_temp")) {   /* the pre-fix situation: the inherited per-user temp dir */
        if (put(home_tmp, "payload-123.bin", "payload")) return 134;
    }
    return put(".", "h3_prep_table", "table-bytes") ? 1 : 0;
}
'''
CASES = {  # mode -> expected status ("prepared" or a substring of the refusal)
    "llvm_like": "prepared",
    "mps_empty_dir": "prepared",
    "leave_tmp": "left files in its temp dir",
    "hidden_tmp": "left files in its temp dir",
    "rm_tmp": "removed or replaced its temp dir",
    "symlink_tmp": "removed or replaced its temp dir",
    "mps_leave": "MPSGraph scratch",
    "mps_old_write": "changed the MPSGraph scratch directory",
    "mps_backdate": "changed the MPSGraph scratch directory",
    "mps_xattr": "changed the MPSGraph scratch directory",
    "mps_delete_old": "prepared",
    "chmod_tmp": "left files in its temp dir",
    "denied_temp": "failed with exit",
}
results = []


def list_xattrs(path: Path) -> list:
    if not path.exists():  # macOS Python has no os.listxattr
        return []
    return subprocess.run(["/usr/bin/xattr", str(path)], capture_output=True, text=True).stdout.split()


def report(ok, msg):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}: {msg}")


with tempfile.TemporaryDirectory() as base:
    base = Path(os.path.realpath(base))
    stub = base / "stub"
    subprocess.run(["/usr/bin/clang", "-O0", "-o", str(stub), "-x", "c", "-"], input=STUB_C, text=True, check=True)
    for mode, want in CASES.items():
        tmp = base / mode
        cwd = tmp / "src"; cwd.mkdir(parents=True)
        binary = cwd / "h3"; binary.write_bytes(stub.read_bytes()); binary.chmod(0o755)
        model = tmp / "model"; model.mkdir(); (model / "a.safetensors").write_bytes(b"w")
        mps = tmp / "mps"; mps.mkdir()
        old_entry = mps / "mpsgraph-0-old" / "scratchPad_0"; old_entry.mkdir(parents=True)  # like the real directory
        past = time.time() - 7200
        for d in (old_entry, old_entry.parent):
            os.utime(d, (past, past))
        old_state = judge._tree_state(mps)
        old_xattrs = list_xattrs(mps / "mpsgraph-0-old")
        denied = tmp / "user-temp"; denied.mkdir()
        runner.mpsgraph_scratch = lambda mps=mps: mps  # both the profile and the scrub use it

        def pinned_env(overrides=None, mode=mode, mps=mps, denied=denied):
            env = real_contracts.pinned_env(overrides)
            env.update(STUB_MODE=mode, STUB_MPS=str(mps), STUB_DENIED_DIR=str(denied))
            return env
        fake = types.SimpleNamespace(MODEL_DIR=model, TESTDATA_DIR=model, pinned_env=pinned_env)
        trial = tmp / "trial"; trial.mkdir()
        try:
            res = judge.prepare_candidate(fake, {"cwd": str(cwd), "binary": str(binary)}, trial, max_bytes=1024,
                                          sandbox=True, tools=None)
            got = res["status"]
        except judge.Refused as exc:
            got = f"refused ({exc})"
        ok = got == want if want == "prepared" else (got.startswith("refused") and want in got)
        report(ok, f"sandboxed prepare {mode}: {got[:160]}")
        report(not os.path.lexists(trial / "prepare-tmp"), f"{mode}: prepare-tmp is gone afterwards")
        now = judge._tree_state(mps)
        new = [r for r in judge._state_diff(old_state, now) if r in now]
        xattrs = sorted(set(list_xattrs(mps / "mpsgraph-0-old")) - set(old_xattrs))  # macOS adds com.apple.provenance
        report(not new and not xattrs, f"{mode}: nothing the attempt added or changed in the MPSGraph scratch survives ({new}, {xattrs})")
        if mode in ("mps_old_write", "mps_xattr"):
            report(not (mps / "mpsgraph-0-old").exists(), f"{mode}: the touched old entry was removed whole")
    # An entry older than the attempt is not the attempt's: the scrub leaves it alone (same rule as the runs).
    mps = base / "old-mps"; mps.mkdir(); old = mps / "mpsgraph-0-old"; old.mkdir()
    past = time.time() - 3600; os.utime(old, (past, past))
    runner.mpsgraph_scratch = lambda: mps
    report(judge._sandbox_leftovers(base / "missing", time.time(), judge._tree_state(mps))
           == ["removed or replaced its temp dir"] and old.exists(),
           "pre-existing, unchanged MPSGraph entries are not charged to the attempt")

    # The temp dir must lie outside the build tree, or the tree guard would see it (review 2026-12-03c #5).
    src = base / "intree" / "src"; src.mkdir(parents=True)
    try:
        judge.prepare_candidate(types.SimpleNamespace(MODEL_DIR=base, TESTDATA_DIR=base, pinned_env=real_contracts.pinned_env),
                                {"cwd": str(src), "binary": str(stub)}, src, max_bytes=1, sandbox=True)
        report(False, "a trial directory inside the build tree is rejected")
    except ValueError as exc:
        report("outside the build tree" in str(exc) and not (src / "prepare-tmp").exists(),
               "a trial directory inside the build tree is rejected before anything runs")

# request(): a kept receipt also makes the id used.
with tempfile.TemporaryDirectory() as q:
    q = Path(q)
    judge.QUEUE = q
    (q / "requests").mkdir(); (q / "receipts").mkdir()
    (q / "status.json").write_text('{"status": "running"}')
    (q / "receipts" / "used.json").write_text('{"status": "measured"}')
    rc = judge.request("used", "0" * 40, "fast", False, 1)
    report(rc == 3 and not (q / "requests" / "used.json").exists(), "request refuses an id whose receipt is kept")
    (q / "receipts" / "w.json").write_text('{"status": "refused"}')
    rc = judge.request("w2", "0" * 40, "fast", False, 1)
    report(rc == 0, "request queues a fresh id")

print(f"ALL PASS ({sum(results)}/{len(results)})" if all(results) else f"FAILED ({results.count(False)} of {len(results)})")
sys.exit(0 if all(results) else 1)
