"""CPU-only checks of the judge's prepare step, tree guard and committed-product refusal (stub binaries; no Metal, no model)."""
import os, stat, sys, tempfile, time, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import minimax_h3_judge as judge  # noqa: E402
from enginetailor.models.minimax_h3 import build as build_mod, contracts as real_contracts  # noqa: E402

judge.PREPARE_RUN_TIMEOUT_S = 4
STUBS = {  # $3 is the model directory the judge passes with -d
    "unsupported": ("echo \"h3: unrecognized option \\`--enginetailor-prepare'\" >&2; exit 2", "unsupported"),
    "false_unsupported_writes": ("printf x > h3_prep_cache; echo \"h3: unrecognized option \\`--enginetailor-prepare'\" >&2; exit 2", "refused"),
    "slow_unsupported": ("sleep 3; echo \"h3: unrecognized option \\`--enginetailor-prepare'\" >&2; exit 2", "unsupported"),
    "deterministic": ("printf 'table-bytes' > h3_prep_adaln_v1; printf 'int8' > h3_prep_int8_v1", "prepared"),
    "metallib": ("printf 'lib' > h3_shaders.metallib", "prepared"),
    "nondeterministic": ("date +%s%N > h3_prep_adaln_v1", "refused"),
    "skips_if_present_nondet": ("[ -f h3_prep_once ] || date +%s%N > h3_prep_once", "refused"),
    "skips_if_present_det": ("[ -f h3_prep_once ] || printf same > h3_prep_once", "prepared"),
    "non_product": ("printf x > prepared.bin", "refused"),
    "dotted_h3_name": ("printf x > h3_prep.bin", "refused"),
    "subdir_product_name": ("mkdir sub && printf x > sub/h3_prep_x", "refused"),
    "fifo": ("mkfifo h3_prep_fifo", "refused"),
    "hardlink": ("printf x > ../outside && ln ../outside h3_prep_hl", "refused"),
    "symlink": ("ln -s /etc/hosts h3_prep_link", "refused"),
    "fails": ("exit 1", "refused"),
    "writes_nothing": ("exit 0", "refused"),
    "edits_source": ("printf 'tampered' >> h3_dit.c; printf t > h3_prep_x", "refused"),
    "writes_model_dir": ("printf x > \"$3/zz-int8.safetensors\"; printf t > h3_prep_x", "refused"),
    "too_big": ("head -c 2048 /dev/zero > h3_prep_big", "refused"),
    "timeout_detached_child": ("(sleep 6; printf late > h3_prep_late) & sleep 30", "refused:timeout"),
}
results = []
def report(ok, msg):
    results.append(ok); print(f"{'PASS' if ok else 'FAIL'}: {msg}")

for name, (body, want) in STUBS.items():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp) / "src"; cwd.mkdir()
        model = Path(tmp) / "model"; model.mkdir(); (model / "a.safetensors").write_bytes(b"w")
        fake = types.SimpleNamespace(MODEL_DIR=model, pinned_env=real_contracts.pinned_env)
        (cwd / "h3_dit.c").write_text("int x;\n")
        binary = cwd / "h3"; binary.write_text("#!/bin/sh\n" + body + "\n")
        binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
        out = Path(tmp) / "trial"; out.mkdir()
        started = time.time()
        try:
            res = judge.prepare_candidate(fake, {"cwd": str(cwd), "binary": str(binary)}, out, max_bytes=1024)
            got = res["status"]
        except judge.Refused as exc:
            got = f"refused ({exc})"
        took = time.time() - started
        ok = got == want or (want.startswith("refused") and got.startswith("refused")
                             and (":" not in want or want.split(":")[1] in got.replace("timed out", "timeout").replace("ran", "slow")))
        if name == "slow_unsupported":
            judge_max = judge.UNSUPPORTED_MAX_S
        if name == "timeout_detached_child":
            time.sleep(7)
            leaked = (cwd / "h3_prep_late").exists()
            ok = ok and not leaked
            got += f"; grandchild wrote after kill: {leaked}; took {took:.1f} s"
        report(ok, f"prepare {name}: expected {want}; got {got}")

# slow-unsupported threshold: patch to 2 s and re-run that stub
judge.UNSUPPORTED_MAX_S = 2.0
with tempfile.TemporaryDirectory() as tmp:
    cwd = Path(tmp) / "src"; cwd.mkdir(); model = Path(tmp) / "m"; model.mkdir()
    binary = cwd / "h3"; binary.write_text("#!/bin/sh\n" + STUBS["slow_unsupported"][0] + "\n"); binary.chmod(0o755)
    try:
        judge.prepare_candidate(types.SimpleNamespace(MODEL_DIR=model, pinned_env=real_contracts.pinned_env),
                                {"cwd": str(cwd), "binary": str(binary)}, Path(tmp), max_bytes=1024)
        report(False, "slow unsupported (3 s > 2 s cap) accepted")
    except judge.Refused as exc:
        report("no prepare support ran" in str(exc), f"slow unsupported refused: {exc}")

with tempfile.TemporaryDirectory() as tmp:
    a, b = Path(tmp) / "a", Path(tmp) / "b"; a.mkdir(); b.mkdir(); (a / "f").write_text("1")
    guard = judge.TreeGuard({"tree a": a, "tree b": b})
    try:
        guard.check("unchanged"); report(True, "tree guard: unchanged trees pass")
    except judge.Refused as exc:
        report(False, f"tree guard false alarm: {exc}")
    (b / "h3_cache").write_text("x")
    try:
        guard.check("after write"); report(False, "tree guard missed a new file")
    except judge.Refused as exc:
        report(True, f"tree guard: new file refused ({exc})")
    (b / "h3_cache").unlink(); time.sleep(0.01); (a / "f").write_text("2")
    try:
        guard.check("after rewrite"); report(False, "tree guard missed a rewritten file")
    except judge.Refused as exc:
        report(True, f"tree guard: rewritten file refused ({exc})")

with tempfile.TemporaryDirectory() as tmp:
    tree = Path(tmp) / judge.VENDOR_REL; tree.mkdir(parents=True); (tree / "h3.c").write_text("x")
    try:
        judge.refuse_committed_products(build_mod, Path(tmp)); report(True, "committed products: clean tree passes")
    except judge.Refused as exc:
        report(False, f"committed products false alarm: {exc}")
    (tree / "h3_cache").write_text("x")
    try:
        judge.refuse_committed_products(build_mod, Path(tmp)); report(False, "committed product file accepted")
    except judge.Refused as exc:
        report(True, f"committed products: refused ({exc})")
print(("ALL PASS" if all(results) else "SOME FAIL") + f" ({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
