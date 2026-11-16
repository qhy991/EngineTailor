#!/usr/bin/env python3
"""One fresh-process Qwen-Image 2.1 image, stock or GPU+ANE, with a software timeline.

This is a diagnostic/research harness, not the trusted collector and not the
gate.  It drives the unchanged upstream ``QwenImage21.generate_image`` with the
same arguments the collector builds, in a new process, and records wall-clock
spans as a Chrome Trace Event JSON (Perfetto-compatible).  A traced run carries
observer overhead: its durations describe structure, not a latency statistic.
Latency numbers come from the same command with ``--trace ""``.

The GPU+ANE arm installs the prior A007 block frontier (an MLP-column split plus
value heads on the Neural Engine) on all 32 transformer blocks.  That frontier
changes arithmetic; the target's exact-no-drift policy therefore does not admit
it, and this harness does not claim a gate pass.

Examples (hold the shared Metal lock outside this script)::

    measure.py --arm stock --output runs/stock-512-1
    measure.py --arm ane --frontier frontier_ane.py --output runs/ane-512-1
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import importlib.util
import json
import os
import resource
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
STARTED = time.perf_counter()

PROMPTS = {
    "composition-en": (
        42,
        "A studio product photograph of exactly three ceramic cups on a wooden table: "
        "a red cup on the left, a blue cup in the center, and a green cup on the right. "
        "Plain cream background, soft window light, no writing.",
    ),
    "poster-zh": (
        43,
        "一张简洁的咖啡店海报，米白色背景。画面中央是一杯拿铁，旁边放着两颗咖啡豆。"
        "海报顶部清晰写着四个汉字“今日咖啡”，底部写着“COFFEE”。柔和自然光，干净的平面设计。",
    ),
}


class Recorder:
    """Append-in-memory Chrome Trace Event recorder; one durable flush at the end."""

    def __init__(self, path: str | None):
        self.path = path
        self.events: list[dict] = []
        self.t0 = time.perf_counter()
        self.limit = 20000

    def _ts(self) -> int:
        return int((time.perf_counter() - self.t0) * 1e6)

    def begin(self, name: str, cat: str, **args) -> dict | None:
        if not self.path:
            return None
        ev = {"name": name, "cat": cat, "ph": "X", "pid": os.getpid(), "tid": 1,
              "ts": self._ts(), "args": args or {}}
        if len(self.events) < self.limit:
            self.events.append(ev)
        return ev

    def end(self, ev: dict | None) -> None:
        if ev is not None:
            ev["dur"] = max(0, self._ts() - ev["ts"])

    def instant(self, name: str, cat: str, **args) -> None:
        if not self.path:
            return
        self.events.append({"name": name, "cat": cat, "ph": "i", "s": "t",
                            "pid": os.getpid(), "tid": 1, "ts": self._ts(),
                            "args": args or {}})

    def flush(self) -> None:
        if not self.path:
            return
        try:
            Path(self.path).write_text(
                json.dumps({"traceEvents": self.events, "displayTimeUnit": "ms"})
            )
        except Exception as exc:  # a trace write must never fail the request
            print(f"trace flush failed: {exc}", file=sys.stderr)


TRACE: Recorder | None = None
STATS: dict[str, float] = {}
IN_GENERATE = False


@contextmanager
def stage(name: str, cat: str, stats: bool = False, **args):
    ev = TRACE.begin(name, cat, **args) if TRACE else None
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        if stats:
            STATS[name] = STATS.get(name, 0.0) + elapsed
        if TRACE:
            TRACE.end(ev)


def swap_mb() -> float:
    raw = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    return float(raw.split("used = ")[1].split("M")[0])


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def install_stage_patches(mx) -> None:
    """Time the collector's observation boundaries and the per-step host span.

    No tensor is read or written and no scheduling change is introduced; the
    wrappers only time the existing call.  The upstream loop already calls
    ``mx.eval(latents)`` each step, so ``mx.eval`` is timed without adding a
    synchronization of our own.
    """
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder import Qwen21PromptEncoder
    from mflux.utils.image_util import ImageUtil

    original_latents = LatentCreator.create_for_txt2img_or_img2img

    def timed_latents(*args, **kwargs):
        with stage("latent-create", "host", stats=True):
            return original_latents(*args, **kwargs)

    LatentCreator.create_for_txt2img_or_img2img = staticmethod(timed_latents)

    original_encode = Qwen21PromptEncoder.encode_prompt

    def timed_encode(*args, **kwargs):
        with stage("prompt-encode", "host", stats=True):
            return original_encode(*args, **kwargs)

    Qwen21PromptEncoder.encode_prompt = staticmethod(timed_encode)

    original_decode = VAEUtil.decode

    def timed_decode(*args, **kwargs):
        with stage("vae-decode", "host", stats=True):
            return original_decode(*args, **kwargs)

    VAEUtil.decode = staticmethod(timed_decode)

    original_to_image = ImageUtil.to_image

    def timed_to_image(*args, **kwargs):
        with stage("to-image", "host", stats=True):
            return original_to_image(*args, **kwargs)

    ImageUtil.to_image = staticmethod(timed_to_image)

    original_eval = mx.eval

    def timed_eval(*args, **kwargs):
        if not IN_GENERATE:
            return original_eval(*args, **kwargs)
        ev = TRACE.begin("mx.eval", "gpu") if TRACE else None
        try:
            return original_eval(*args, **kwargs)
        finally:
            if TRACE:
                TRACE.end(ev)

    mx.eval = timed_eval


def install_transformer_patch(model) -> None:
    transformer_type = type(model.transformer)
    original = transformer_type.__call__

    def timed_call(transformer, *args, **kwargs):
        step = int(kwargs.get("t", -1))
        with stage(f"denoise-step-{step:02d}", "step", stats=True, t=step):
            return original(transformer, *args, **kwargs)

    transformer_type.__call__ = timed_call


def install_ane_patch(ane_module) -> None:
    original = ane_module.Async

    class TimedAsync(original):
        def __init__(self, model, feed):
            self._event = TRACE.begin("ane-predict", "ane") if TRACE else None
            super().__init__(model, feed)

        def result(self):
            try:
                return super().result()
            finally:
                if TRACE:
                    TRACE.end(self._event)

    ane_module.Async = TimedAsync


def main() -> int:
    global TRACE, IN_GENERATE

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm", choices=["stock", "ane"], required=True)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frontier", type=Path, default=HERE / "frontier_ane.py")
    parser.add_argument("--trace", default="", help="Chrome trace JSON path; empty disables")
    parser.add_argument("--prompt-id", choices=sorted(PROMPTS), default="composition-en")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=40)
    args = parser.parse_args()

    args.output.mkdir(parents=True, exist_ok=False)
    TRACE = Recorder(args.trace or None)
    seed, prompt = PROMPTS[args.prompt_id]
    snapshot = args.snapshot.resolve()
    swap_before = swap_mb()
    receipt: dict = {
        "schema_version": 1,
        "kind": "qwen-image21.ane-gpu-timeline-diagnostic",
        "arm": args.arm,
        "case": f"{args.prompt_id}-{args.width}x{args.height}",
        "settings": {"steps": args.steps, "guidance": 1.0, "scheduler": "linear",
                     "low_ram": True, "seed": seed, "width": args.width, "height": args.height},
        "snapshot": str(snapshot),
        "frontier": None,
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    request = TRACE.begin(f"request-{args.width}x{args.height}", "timeline",
                          arm=args.arm, steps=args.steps, seed=seed)
    try:
        with stage("imports", "host", stats=True):
            import mlx.core as mx
            import numpy as np
            from mflux.callbacks.callback_manager import CallbackManager
            from mflux.models.qwen21.cli.qwen21_generate import build_parser
            from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
            from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

        import_s = STATS["imports"]

        cli_args = [
            "--model", str(snapshot), "--base-model", "qwen-image-2.1",
            "--steps", str(args.steps), "--scheduler", "linear", "--guidance", "1.0",
            "--width", str(args.width), "--height", str(args.height), "--seed", str(seed),
            "--prompt", prompt, "--low-ram", "--metadata",
            "--output", str(args.output / "image.png"),
        ]
        previous_argv = sys.argv
        try:
            sys.argv = ["mflux-generate-qwen-2.1", *cli_args]
            cli = build_parser().parse_args()
        finally:
            sys.argv = previous_argv

        install_stage_patches(mx)

        with stage("model-load", "host", stats=True):
            model = QwenImage21(model_path=str(snapshot))
        load_s = STATS["model-load"]
        install_transformer_patch(model)

        if args.arm == "ane":
            sys.path.insert(0, str(HERE))
            spec = importlib.util.spec_from_file_location("qwen21_ane_frontier", args.frontier)
            if spec is None or spec.loader is None:
                raise RuntimeError("cannot load the ANE frontier")
            frontier = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(frontier)
            import ane  # helper next to this script / frontier
            install_ane_patch(ane)
            with stage("ane-install", "host", stats=True):
                blocks = model.transformer.transformer_blocks
                if len(blocks) != 32:
                    raise RuntimeError("expected 32 transformer blocks")
                for block in blocks:
                    block.image_forward = frontier.create(block)
                del blocks
            receipt["frontier"] = {"path": str(args.frontier.resolve()),
                                   "sha256": sha256(args.frontier.resolve()),
                                   "install_seconds": STATS["ane-install"]}
            if hasattr(ane, "COUNTS"):
                receipt["ane_counts"] = dict(ane.COUNTS)
            # The ANE frontier sets COMPILE=False: its own MLX segments are compiled, but the
            # upstream whole-step mx.compile cannot trace a Core ML predict or mx.async_eval.
            # Bind after create() so the frontier's decorators still see the real mx.compile.
            original_compile = mx.compile

            def _identity_compile(function=None, *compile_args, **compile_kwargs):
                return function if function is not None else (lambda fn: fn)

            mx.compile = _identity_compile
            receipt["outer_mx_compile"] = "disabled"

        CallbackManager.register_callbacks(cli, model, Qwen21LatentCreator)
        mx.synchronize()

        IN_GENERATE = True
        generate_started = time.perf_counter()
        with stage("generate-image", "host", stats=True):
            image = QwenImage21.generate_image(
                model, seed=seed, prompt=prompt, num_inference_steps=args.steps,
                guidance=1.0, scheduler="linear", negative_prompt=None,
                step_cache_ratio=None, width=args.width, height=args.height,
            )
        mx.synchronize()
        generate_s = time.perf_counter() - generate_started
        IN_GENERATE = False

        with stage("save", "host", stats=True):
            image.save(path=str(args.output / "image.png"), export_json_metadata=False)
        image_sha = sha256(args.output / "image.png")
        rgb = np.asarray(image.image.convert("RGB"))
        np.save(args.output / "rgb.npy", rgb, allow_pickle=False)

        receipt.update(
            status="complete",
            import_seconds=round(import_s, 4),
            load_seconds=round(load_s, 4),
            install_seconds=round(STATS.get("ane-install", 0.0), 4),
            generate_seconds=round(generate_s, 4),
            denoise_seconds=round(sum(v for k, v in STATS.items() if k.startswith("denoise-step-")), 4),
            prompt_encode_seconds=round(STATS.get("prompt-encode", 0.0), 4),
            vae_seconds=round(STATS.get("vae-decode", 0.0), 4),
            save_seconds=round(STATS.get("save", 0.0), 4),
            process_seconds=round(time.perf_counter() - STARTED, 4),
            mlx_peak_bytes=int(mx.get_peak_memory()),
            max_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            swap_mb_before=swap_before,
            swap_mb_after=swap_mb(),
            image_sha256=image_sha,
            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            shape=list(rgb.shape),
            mlx=mx.__version__,
            mflux=importlib.metadata.version("mflux"),
            trace_events=len(TRACE.events) if TRACE else 0,
        )
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}")
        raise
    finally:
        IN_GENERATE = False
        if TRACE:
            TRACE.end(request)
            TRACE.instant("process-end", "timeline",
                          process_seconds=round(time.perf_counter() - STARTED, 4))
            TRACE.flush()
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps(receipt, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
