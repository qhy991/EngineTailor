# SPDX-License-Identifier: Apache-2.0
"""Structural floor check for the in-tree native Qwen4 lane (no model load)."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

from enginetailor.models.qwen4 import contracts, native


def main() -> int:
    # Verify frozen capture and vendor tree on disk.
    capture = contracts.load_capture()
    env_info = native.python_env()
    py311 = Path(env_info['python'])
    if not py311.is_file():
        print(f"SMOKE FAIL: missing bundled Python 3.11 at {py311}")
        return 1
    vendor_lang = native.VENDOR_MLX_VLM / "models" / "qwen4_exp" / "language.py"
    if not vendor_lang.is_file():
        print(f"SMOKE FAIL: missing vendored qwen4_exp at {vendor_lang}")
        return 1

    # Verify the vendored package imports cleanly under Python 3.11 without loading weights.
    repo = str(Path(__file__).resolve().parents[3])
    sub_env = dict(os.environ)
    sub_env["PYTHONHOME"] = env_info['PYTHONHOME']
    sub_env["PYTHONPATH"] = f"{repo}:{env_info['resources']}:{env_info['site_packages']}"
    probe = (
        "from enginetailor.models.qwen4 import native; "
        "p = native.ensure_vendor_registered(); "
        "import mlx_vlm.models.qwen4_exp.language as l; "
        "assert hasattr(l, 'LanguageModel'); "
        "print(p)"
    )
    proc = subprocess.run([str(py311), "-c", probe], env=sub_env, capture_output=True, text=True)
    if proc.returncode != 0:
        print(f"SMOKE FAIL: vendor import probe failed: {proc.stderr.strip()[:400]}")
        return 1

    windows = ",".join(contracts.WINDOW_IDS)
    tokens = ",".join(str(capture["windows"][w]["declared_tokens"]) for w in contracts.WINDOW_IDS)
    print(
        f"SMOKE PASS: qwen4 native lane windows={windows} tokens={tokens} "
        f"precision={contracts.PRECISION} capture=pinned revision={contracts.REVISION[:12]} "
        f"vendor={proc.stdout.strip()}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
