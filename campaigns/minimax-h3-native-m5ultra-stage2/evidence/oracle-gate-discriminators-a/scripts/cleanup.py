#!/usr/bin/env python
"""G2a end-of-task cleanup: delete the large dumps, keep every JSON/text/PNG, and
write a sha256 manifest of exactly what was deleted (TASK.md section 5).

Deletes, under runs/oracle-gate-discriminators-a/runs/:
  * the QKV dump tree (q/k/v/sdpa .bf16),
  * every per-run frame directory (*.ppm),
  * the per-step latent dumps ({in,out}-<k>.{v,a}),
  * the rendered MP4 and the decoded PCM (audio.f32le).
Keeps every record.json, summary.json, index.json, stderr/stdout log, PNG and the
whole results/ directory.

    python runs/oracle-gate-discriminators-a/cleanup.py --root runs/oracle-gate-discriminators-a/runs
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

KEEP_SUFFIX = {".json", ".log", ".txt", ".md", ".py", ".png", ".sh", ".out", ".err", ".patch"}


def should_delete(path: Path) -> bool:
    if path.suffix.lower() in KEEP_SUFFIX:
        return False
    if path.name.endswith((".v", ".a")):
        return True
    if path.suffix.lower() in (".ppm", ".mp4", ".f32le", ".bf16"):
        return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", type=Path, default=Path("runs/oracle-gate-discriminators-a/runs"))
    ap.add_argument("--out", type=Path,
                    default=Path("runs/oracle-gate-discriminators-a/results/deleted-manifest.json"))
    args = ap.parse_args()

    root = args.root.resolve()
    victims = [p for p in sorted(root.rglob("*")) if p.is_file() and should_delete(p)]
    manifest = {"root": str(root), "count": len(victims), "bytes": 0, "total_before_bytes": 0,
                "deleted": []}
    for p in victims:
        digest = hashlib.sha256()
        with p.open("rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                digest.update(chunk)
        size = p.stat().st_size
        manifest["bytes"] += size
        manifest["deleted"].append({"path": str(p.relative_to(root)), "bytes": size,
                                    "sha256": digest.hexdigest()})
    for p in sorted(victims, key=lambda x: -x.stat().st_size):
        p.unlink()
    # prune the now-empty directories under the dump tree
    for d in sorted((p for p in root.rglob("*") if p.is_dir()), key=lambda x: -len(x.parts)):
        try:
            d.rmdir()
        except OSError:
            pass
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(manifest, indent=1))
    print(f"deleted {manifest['count']} files, {manifest['bytes']/1e9:.2f} GB; "
          f"manifest -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
