#!/usr/bin/env python3
"""Generate one image with the accepted step-cache lever (#195 round 10).

This is the round's user-facing runtime entry -- the code that actually calls
the pinned upstream ``QwenImage21.generate_image``.  Integration contract
(owner ruling, 2026-11-06, issuecomment-6679331408):

* default tier = **0.25** (owner independently viewed and accepted that
  tier's 512x512 visual quality);
* ratio resolution order: ``--step-cache-ratio`` > ``$QWENIMG_STEP_CACHE_RATIO``
  > default 0.25;
* rollback: ``0`` / ``off`` / ``none`` (via either channel) -> ``None`` ->
  the unchanged upstream denoise loop, i.e. stock behavior;
* 0.5 is measured only as an upper-bound/optional tier and is never the
  default here.

The trusted exact-only collector/gate under ``enginetailor/models/qwen_image21/``
are intentionally untouched: their reference generation must stay bit-exact.
This entry carries the owner-authorized reviewed-tolerance-v1 lever; run it
through ``run_image.sh`` so both Metal locks are held (DISPATCH-TEMPLATE §1).

Usage:
  /tmp/qwenane313/bin/python generate.py --snapshot <SNAP> --output out.png
  # optional: --prompt-id composition-en|poster-zh  (or --prompt "...")
  # optional: --width 1024 --height 576 --steps 40
  # optional: --step-cache-ratio 0.5   (wins over QWENIMG_STEP_CACHE_RATIO)
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import resource
import sys
import time

DEFAULT_TIER = 0.25
VALID_RATIOS = (0.25, 0.5)
ENV_NAME = "QWENIMG_STEP_CACHE_RATIO"
ROLLBACK_TOKENS = {"", "0", "0.0", "off", "none", "null"}

# Byte-identical to enginetailor/models/qwen_image21/collector.py and the
# fc25/protocol.json A007 suite (seeds 42/43, fixed prompts).
PROMPTS = (
    {"id": "composition-en", "seed": 42,
     "prompt": "A studio product photograph of exactly three ceramic cups on a wooden table: "
               "a red cup on the left, a blue cup in the center, and a green cup on the right. "
               "Plain cream background, soft window light, no writing."},
    {"id": "poster-zh", "seed": 43,
     "prompt": "一张简洁的咖啡店海报，米白色背景。画面中央是一杯拿铁，旁边放着两颗咖啡豆。"
               "海报顶部清晰写着四个汉字“今日咖啡”，底部写着“COFFEE”。柔和自然光，干净的平面设计。"},
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def rgb_sha256(image) -> str:
    """Hash of the decoded RGB bytes only (metadata-independent)."""
    return sha256_bytes(image.image.convert("RGB").tobytes())


def parse_ratio_token(token: str) -> float | None:
    """Parse one ratio token; rollback tokens mean stock (None)."""
    if token.strip().lower() in ROLLBACK_TOKENS:
        return None
    value = float(token)
    if not 0.0 < value < 1.0:
        raise ValueError(
            f"step-cache ratio must be in (0,1) or a rollback token "
            f"(0/off/none); got {token!r}")
    return value


def resolve_ratio(cli_value: str | None) -> tuple[float | None, dict]:
    """Return (ratio, provenance) applying CLI > env > default tier."""
    env_value = os.environ.get(ENV_NAME)
    if cli_value is not None:
        token, source = cli_value, "cli"
    elif env_value is not None:
        token, source = env_value, "env"
    else:
        token, source = f"{DEFAULT_TIER:g}", "default-tier"
    try:
        ratio = parse_ratio_token(token)
    except ValueError as exc:
        raise SystemExit(f"{source} step-cache ratio {token!r} is invalid: {exc}")
    provenance = {"source": source, "token": token,
                  "resolved": ratio, "rollback": ratio is None,
                  "default_tier": DEFAULT_TIER, "env_name": ENV_NAME}
    return ratio, provenance


def choose_prompt(args) -> tuple[str, int]:
    if args.prompt and args.prompt_id:
        raise SystemExit("pass either --prompt or --prompt-id, not both")
    if args.prompt:
        return args.prompt, args.seed if args.seed is not None else 42
    prompt_id = args.prompt_id or "composition-en"
    row = next((p for p in PROMPTS if p["id"] == prompt_id), None)
    if row is None:
        raise SystemExit(f"unknown --prompt-id {prompt_id!r}")
    seed = args.seed if args.seed is not None else row["seed"]
    return row["prompt"], seed


def parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--snapshot", type=Path, required=True,
                   help="weights snapshot directory (the pinned revision)")
    p.add_argument("--output", type=Path, required=True,
                   help="PNG to write (must not already exist)")
    p.add_argument("--prompt-id", choices=[row["id"] for row in PROMPTS],
                   default=None, help="A007 suite prompt (default composition-en)")
    p.add_argument("--prompt", default=None, help="free-form prompt (overrides --prompt-id)")
    p.add_argument("--seed", type=int, default=None,
                   help="default 42 (composition) / 43 (poster)")
    p.add_argument("--width", type=int, default=512)
    p.add_argument("--height", type=int, default=512)
    p.add_argument("--steps", type=int, default=40)
    p.add_argument("--step-cache-ratio", default=None,
                   help=f"tier in (0,1), or 0/off/none for stock; wins over ${ENV_NAME}; "
                        f"default {DEFAULT_TIER:g}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = parser().parse_args(argv)
    if args.width <= 0 or args.height <= 0 or args.steps <= 0:
        raise SystemExit("width/height/steps must be positive")
    if args.output.exists():
        raise SystemExit(f"output exists; refusing to overwrite: {args.output}")

    ratio, ratio_info = resolve_ratio(args.step_cache_ratio)
    prompt, seed = choose_prompt(args)
    snapshot = args.snapshot.resolve()
    if not snapshot.is_dir():
        raise SystemExit(f"snapshot is not a directory: {snapshot}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    started_utc = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
    wall_start = time.perf_counter()

    import mlx.core as mx
    from mflux.callbacks.callback_manager import CallbackManager
    from mflux.models.qwen21.cli.qwen21_generate import build_parser
    from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

    # Same CLI namespace the real command hands to CallbackManager, so any
    # callback that reads the ratio sees what this draw actually ran.
    cli_args = [
        "--model", str(snapshot), "--base-model", "qwen-image-2.1",
        "--steps", str(args.steps), "--scheduler", "linear", "--guidance", "1.0",
        "--width", str(args.width), "--height", str(args.height),
        "--seed", str(seed), "--prompt", prompt, "--low-ram", "--metadata",
        "--output", str(args.output),
    ]
    if ratio is not None:
        cli_args += ["--step-cache-ratio", f"{ratio:g}"]
    previous_argv = sys.argv
    try:
        sys.argv = ["mflux-generate-qwen-2.1", *cli_args]
        cli = build_parser().parse_args()
    finally:
        sys.argv = previous_argv

    load_start = time.perf_counter()
    model = QwenImage21(model_path=str(snapshot))
    load_seconds = time.perf_counter() - load_start
    CallbackManager.register_callbacks(cli, model, Qwen21LatentCreator)
    mx.synchronize()

    generate_start = time.perf_counter()
    image = QwenImage21.generate_image(
        model, seed=seed, prompt=prompt, num_inference_steps=args.steps,
        guidance=1.0, scheduler="linear", negative_prompt=None,
        step_cache_ratio=ratio, width=args.width, height=args.height)
    mx.synchronize()
    generate_seconds = time.perf_counter() - generate_start

    image.save(path=str(args.output), export_json_metadata=True)
    wall_seconds = time.perf_counter() - wall_start

    report = {
        "schema_version": 1,
        "kind": "qwen-image21.step-cache.runtime-draw",
        "issue": "https://github.com/qhy991/EngineTailor/issues/195",
        "policy": "reviewed-tolerance-v1",
        "started_utc": started_utc,
        "snapshot": str(snapshot),
        "output": str(args.output),
        "prompt_id": args.prompt_id or ("free" if args.prompt else "composition-en"),
        "seed": seed,
        "width": args.width, "height": args.height, "steps": args.steps,
        "step_cache_ratio": ratio,
        "step_cache": ratio_info,
        "load_seconds": round(load_seconds, 4),
        "generate_seconds": round(generate_seconds, 4),
        "wall_seconds": round(wall_seconds, 4),
        "timing_scope": "complete fresh-process draw: imports, load, generation, save",
        "rgb_sha256": rgb_sha256(image),
        "image_sha256": sha256_file(args.output),
        "max_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
        "mlx_peak_bytes": int(mx.get_peak_memory()),
        "mlx": getattr(mx, "__version__", "unknown"),
        "rollback": ("stock upstream loop (ratio=None); omitting the flag and "
                     "setting the ratio to 0/off/none are equivalent" if ratio is None
                     else None),
    }
    print(json.dumps(report, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
