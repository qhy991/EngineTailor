"""CPU-only check of orchestrate/minimax_h3_judge.arm_vendor_verification (no Metal, no model).

Usage: python3 campaigns/minimax-h3-native-m5ultra/infra/test_arm_vendor.py <candidate build.json> <candidate vendor dir>
Uses the judge's real baseline build and its digest-verified baseline vendor tree.
"""
import json, shutil, sys, tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import minimax_h3_judge as judge  # noqa: E402
from enginetailor.models.minimax_h3 import build as build_mod, runner  # noqa: E402

cand = json.loads(Path(sys.argv[1]).read_text())
cand_vendor = Path(sys.argv[2])
base = json.loads((Path.home() / "Research/minimax-h3-judge/baseline/build/build.json").read_text())
base_vendor = Path.home() / "Research/minimax-h3-judge/baseline/9fd52a1e45fd" / judge.VENDOR_REL
results = []

def expect(name, fn, ok):
    try:
        fn(); passed = True; detail = "accepted"
    except Exception as exc:  # noqa: BLE001
        passed = False; detail = f"{type(exc).__name__}: {exc}"
    verdict = "PASS" if passed == ok else "FAIL"
    results.append(verdict)
    print(f"{verdict}: {name}: expected {'accept' if ok else 'refuse'}; {detail}")

stock = build_mod.verify
expect("stock verify, candidate build (reproduces trial 2)", lambda: runner.build_mod.verify(cand), False)
expect("stock verify, baseline build", lambda: runner.build_mod.verify(base), True)
arms = {cand["binary"]: cand_vendor, base["binary"]: base_vendor}
with judge.arm_vendor_verification(build_mod, arms):
    expect("hook, candidate build vs its own vendor", lambda: runner.build_mod.verify(cand), True)
    expect("hook, baseline build vs pinned baseline vendor", lambda: runner.build_mod.verify(base), True)
    expect("hook, unknown build", lambda: runner.build_mod.verify(dict(cand, binary="/nonexistent/h3")), False)
    expect("hook, candidate binary tampered", lambda: runner.build_mod.verify(dict(cand, binary_sha256="0" * 64)), False)
with tempfile.TemporaryDirectory() as tmp:
    copy = Path(tmp) / "h3c"
    shutil.copytree(cand_vendor, copy)
    target = copy / "h3_dit.c"
    target.write_bytes(target.read_bytes() + b"\n/* tamper */\n")
    with judge.arm_vendor_verification(build_mod, {cand["binary"]: copy, base["binary"]: base_vendor}):
        expect("hook, candidate vendor tree edited after build", lambda: runner.build_mod.verify(cand), False)
    with judge.arm_vendor_verification(build_mod, {cand["binary"]: base_vendor, base["binary"]: base_vendor}):
        expect("hook, candidate build checked against the baseline tree", lambda: runner.build_mod.verify(cand), False)
def raise_inside():
    with judge.arm_vendor_verification(build_mod, arms):
        raise MemoryError("simulated swap abort inside the measurement block")
expect("hook body raises", raise_inside, False)
expect("stock verify restored after an exception", lambda: (_ for _ in ()).throw(AssertionError("not restored"))
       if build_mod.verify is not stock else None, True)
with tempfile.TemporaryDirectory() as tmp:
    fake = Path(tmp) / "checkout"
    tree = fake / judge.VENDOR_REL
    tree.mkdir(parents=True)
    (tree / "h3.c").write_text("int main(void){return 0;}\n")
    expect("symlink check, plain tree", lambda: judge.refuse_vendor_symlinks(fake), True)
    outside = Path(tmp) / "outside.c"
    outside.write_text("/* not in the commit */\n")
    (tree / "h3_dit.c").symlink_to(outside)
    expect("symlink check, file symlink in vendor/h3c", lambda: judge.refuse_vendor_symlinks(fake), False)
    (tree / "h3_dit.c").unlink()
    (tree / "sub").symlink_to(Path(tmp), target_is_directory=True)
    expect("symlink check, directory symlink in vendor/h3c", lambda: judge.refuse_vendor_symlinks(fake), False)
    (tree / "sub").unlink()
    real = Path(tmp) / "real-h3c"
    tree.rename(real)
    tree.symlink_to(real, target_is_directory=True)
    expect("symlink check, vendor/h3c itself a symlink", lambda: judge.refuse_vendor_symlinks(fake), False)
expect("stock verify restored after the hook", lambda: (_ for _ in ()).throw(AssertionError("not restored"))
       if build_mod.verify is not stock else None, True)
print(("ALL PASS" if all(r == "PASS" for r in results) else "SOME FAIL") + f" ({results.count('PASS')}/{len(results)})")
sys.exit(0 if all(r == "PASS" for r in results) else 1)
