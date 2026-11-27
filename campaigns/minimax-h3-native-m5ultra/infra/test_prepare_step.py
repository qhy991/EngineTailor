"""CPU-only check of orchestrate/minimax_h3_judge.prepare_candidate with stub binaries (no Metal, no model)."""
import os, stat, sys, tempfile, types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import minimax_h3_judge as judge  # noqa: E402
from enginetailor.models.minimax_h3 import build as build_mod, contracts  # noqa: E402

STUBS = {
    "unsupported": "echo \"h3: unrecognized option \\`--enginetailor-prepare'\" >&2; exit 2",
    "deterministic": "printf 'table-bytes' > h3_prep_adaln_v1; printf 'int8' > h3_prep_int8_v1",
    "nondeterministic": "date +%s%N > h3_prep_adaln_v1",
    "non_product": "printf x > prepared.bin",
    "subdir_non_product": "mkdir -p h3_prep && printf x > h3_prep/table.bin",
    "fails": "exit 1",
    "writes_nothing": "exit 0",
    "edits_source": "printf 'tampered' >> h3_dit.c; printf t > h3_prep_x",
    "symlink": "ln -s /etc/hosts h3_prep_link",
    "skips_if_present": "[ -f h3_prep_once ] || date +%s%N > h3_prep_once",
    "skips_if_present_det": "[ -f h3_prep_once ] || printf same > h3_prep_once",
}
EXPECT = {"unsupported": "unsupported", "deterministic": "prepared", "skips_if_present_det": "prepared"}
results = []
for name, body in STUBS.items():
    with tempfile.TemporaryDirectory() as tmp:
        cwd = Path(tmp) / "src"; cwd.mkdir()
        (cwd / "h3_dit.c").write_text("int x;\n")
        binary = cwd / "h3"
        binary.write_text("#!/bin/sh\n" + body + "\n")
        binary.chmod(binary.stat().st_mode | stat.S_IEXEC)
        out = Path(tmp) / "trial"; out.mkdir()
        try:
            res = judge.prepare_candidate(build_mod, contracts, {"cwd": str(cwd), "binary": str(binary)}, out)
            got = res["status"]
        except judge.Refused as exc:
            got = f"refused ({exc})"
        want = EXPECT.get(name, "refused")
        ok = got == want or (want == "refused" and got.startswith("refused"))
        results.append(ok)
        print(f"{'PASS' if ok else 'FAIL'}: {name}: expected {want}; got {got}")
        if name == "deterministic" and ok:
            print("      artifacts:", [(a['path'], a['bytes']) for a in res["artifacts"]])
print(("ALL PASS" if all(results) else "SOME FAIL") + f" ({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
