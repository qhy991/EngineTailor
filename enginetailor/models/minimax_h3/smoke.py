"""Structural smoke for the MiniMax-H3 lane. CPU only: no weights, no Metal, no build.

Checks the frozen contract against the checkout it runs in, so a drifted pin, an edited
cell, a changed anchor or an undeclared vendored deviation fails in a second.
"""

from __future__ import annotations

import hashlib
import json
import re

from enginetailor.models.minimax_h3 import build, contracts, profile_parse

_SAMPLE_PROFILE = (
    "h3 profile: H3 DiT                   GPU Euler denoise wall=   9.117s encode=  0.028s "
    "wait=   9.087s root-gpu=  9.082s peak= 18.885GiB alloc=  0.000GiB submissions=20 "
    "direct=8200 linear=0 conv=0 attention=1000"
)


def _vendor_table() -> dict[str, tuple[str, str]]:
    text = (contracts.VENDOR_DIR.parent / "VENDOR.md").read_text(encoding="utf-8")
    rows = {}
    for match in re.finditer(r"^\| `([^`]+)` \| `([0-9a-f]{64})`(?: → `([0-9a-f]{64})`)? \| (.+?) \|$", text, re.M):
        path, upstream, vendored, deviation = match.groups()
        rows[path] = (vendored or upstream, deviation.strip())
    return rows


def main() -> int:
    try:
        for value, name in ((contracts.UPSTREAM_COMMIT, "upstream"), (contracts.MODEL_REVISION, "model")):
            if not re.fullmatch(r"[0-9a-f]{40}", value):
                raise RuntimeError(f"{name} pin is not a 40-hex commit")
        cases = contracts.load_cases()
        ids = contracts.cell_ids()
        if ids != ["t2v-512", "t2v-864", "fl2va-512"]:
            raise RuntimeError(f"frozen cell list changed: {ids}")
        common = cases["common"]
        if (common["seed"], common["steps"], common["layers"], common["reuse"], common["core_reuse"]) != (42, 20, 50, 1, 1):
            raise RuntimeError("cell settings drifted from h3.c exact defaults")
        for cell_id in ids:
            argv = contracts.cell_argv("h3", cell_id, "/tmp/f", "/tmp/o.mp4")
            for flag in contracts.FORBIDDEN_CELL_FLAGS:
                if flag in argv:
                    raise RuntimeError(f"{cell_id} argv carries forbidden flag {flag}")
            entry = contracts.cell(cell_id)
            if entry["mode"] == "fl2va":
                for key in ("first_frame", "last_frame"):
                    if not contracts.anchor_path(entry[key]).is_file():
                        raise RuntimeError(f"{cell_id} anchor {entry[key]} is missing")
        env = contracts.pinned_env()
        if sorted(k for k in env if k.startswith("H3_")) != ["H3_FFMPEG", "H3_FFPROBE"]:
            raise RuntimeError("pinned environment leaks H3_* knobs")

        rows = _vendor_table()
        files = {p.relative_to(contracts.VENDOR_DIR).as_posix(): p for p in build.source_files(contracts.VENDOR_DIR)}
        if set(rows) != set(files):
            raise RuntimeError(f"VENDOR.md lists {len(rows)} files, the tree has {len(files)}")
        deviations = 0
        for path, (digest, deviation) in rows.items():
            if hashlib.sha256(files[path].read_bytes()).hexdigest() != digest:
                raise RuntimeError(f"vendored {path} differs from VENDOR.md")
            deviations += deviation != "none"
        if deviations != 1:
            raise RuntimeError(f"expected exactly 1 declared deviation, found {deviations}")

        if contracts.CAPTURE_PATH.exists():
            capture = json.loads(contracts.CAPTURE_PATH.read_text())
            if sorted(capture["cells"]) != sorted(ids):
                raise RuntimeError("capture does not cover the frozen cells")
            for cell_id in ids:
                entry = contracts.cell(cell_id)
                if entry["mode"] == "fl2va":
                    for key in ("first_frame", "last_frame"):
                        got = hashlib.sha256(contracts.anchor_path(entry[key]).read_bytes()).hexdigest()
                        if got != capture["anchors"][entry[key]]:
                            raise RuntimeError(f"anchor {entry[key]} differs from the capture pin")
            capture_state = "frozen"
        else:
            capture_state = "absent"

        record = profile_parse.parse_line(_SAMPLE_PROFILE)
        if not record or record["stage"] != "denoise" or record["root_gpu_s"] != 9.082 or record["peak_gib"] != 18.885:
            raise RuntimeError("profile parser arithmetic changed")

        print(f"SMOKE PASS: minimax_h3 lane cells={','.join(ids)} vendored={len(files)} "
              f"deviations={deviations} capture={capture_state} source_digest={build.source_digest()[:12]}")
        return 0
    except (OSError, KeyError, ValueError, RuntimeError) as exc:
        print(f"SMOKE FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
