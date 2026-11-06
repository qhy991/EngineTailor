#!/usr/bin/env python3
"""One fresh-process Qwen-Image 2.1 512x512 image with a dual-axis timeline.

Diagnostic/research harness, not the trusted collector and not the gate. It
drives the unchanged upstream ``QwenImage21.generate_image`` with the same
arguments the fc25 collector builds, in a new process, and records:

* a Chrome Trace Event JSON (software axis: wall-clock spans, Perfetto-ready);
* ``os_signpost`` intervals (one per operator kind) emitted through the C shim,
  visible to ``xctrace`` Metal System Trace on the hardware clock;
* per-eval MLX peak memory + current RSS, plus a 100 ms RSS sampler.

Observer overhead: traced/signposted runs describe *structure only*. Latency
statistics come from a trace-off/signpost-off run; the instrumented A/A check
is that the emitted RGB still equals the frozen stock reference.

Examples (hold both Metal locks outside this script)::

    QWENIMG_SIGNPOST=1 .../python measure.py --snapshot <snap> --output runs/r1
    QWENIMG_SIGNPOST=1 .../python measure.py --trace runs/r2/trace.json ...

See ``signpost_shim.c`` / ``timeline_signpost.py`` for the signpost path.
"""

from __future__ import annotations

import argparse
import ctypes
import hashlib
import importlib.metadata
import json
import os
import resource
import subprocess
import sys
import threading
import time
from contextlib import contextmanager
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import timeline_signpost as sp  # noqa: E402

# Real long-prompt workload (Lead's #198 budget note: user runs a 3.6k
# character Chinese infographic prompt — the text encoder is a real
# bottleneck candidate). Loaded from file so the prompt itself is frozen
# evidence, not a source-string that edits silently change the workload.
_LONG_ZH_PROMPT = (HERE / "prompts" / "long-zh-infographic.txt").read_text(
    encoding="utf-8"
).strip()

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
    "long-zh": (44, _LONG_ZH_PROMPT),
    # Mid-length arm for #200 round 12's mechanism probe: the first 1200
    # characters of the frozen long-zh prompt (~909 raw tokens) give a third
    # point on the text-token axis (47 / 909 / 3178 raw tokens).
    "medium-zh": (44, _LONG_ZH_PROMPT[:1200]),
}


class Recorder:
    """Append-in-memory Chrome Trace Event recorder; one durable flush at the end."""

    def __init__(self, path: str | None):
        self.path = path
        self.events: list[dict] = []
        self.t0 = time.perf_counter()
        self.limit = 50000
        self.dropped = 0

    def _ts(self) -> int:
        return int((time.perf_counter() - self.t0) * 1e6)

    def begin(self, name: str, cat: str, **args) -> dict | None:
        if not self.path:
            return None
        ev = {"name": name, "cat": cat, "ph": "X", "pid": os.getpid(), "tid": 1,
              "ts": self._ts(), "args": args or {}}
        if len(self.events) < self.limit:
            self.events.append(ev)
        else:
            self.dropped += 1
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
            target = Path(self.path)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(
                json.dumps({"traceEvents": self.events, "displayTimeUnit": "ms"})
            )
        except Exception as exc:  # a trace write must never fail the request
            print(f"trace flush failed: {exc}", file=sys.stderr)


TRACE: Recorder | None = None
STATS: dict[str, float] = {}
LAST_STEP = -1
BLOCK_INDEX: dict[int, int] = {}
TRACE_PATH: str | None = None
STARTED = time.perf_counter()
ATTACH_WAIT = 0.0
SIGNPOST_RECEIPT: dict = {}
SAMPLES: list[dict] = []
SAMPLES_LOCK = threading.Lock()
# Per-stage CPU attribution: separates "the thread burned user cycles scheduling
# the graph" from "the thread blocked in the kernel / took page faults", which is
# what decides whether mx.compile can close the text-cache bubble.
RUSAGE_KEYS = ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt",
               "ru_nswap", "ru_nvcsw", "ru_nivcsw")
STAGE_RUSAGE: dict[str, dict] = {}
CANDIDATE_STATS: dict = {}
# StepCache observation: deterministic skip set, per-step reuse hits, and the
# one-time signal-evaluation cost.  Filled by install_step_cache_instrumentation().
STEP_CACHE_STATS: dict = {}
# #200 round 12 mechanism probe: the actual text-token count the transformer
# sees (after the tokenizer's 2048 cap and the system-prefix drop), captured
# from the live tensors rather than re-tokenizing a copy of the prompt.
TOKEN_COUNTS: list[dict] = []
TEXT_LENS: list[int] = []


def rusage_now() -> dict[str, float]:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {key: getattr(r, key) for key in RUSAGE_KEYS}


def rusage_delta(before: dict[str, float], after: dict[str, float] | None = None) -> dict[str, float]:
    after = after or rusage_now()
    return {key: after[key] - before[key] for key in RUSAGE_KEYS}


def current_rss_bytes() -> int:
    """Resident size of this process via TASK_BASIC_INFO_64 (not ru_maxrss)."""
    class Info(ctypes.Structure):
        # mach_task_basic_info_data_t on arm64; TASK_BASIC_INFO_64 (flavor 5).
        _fields_ = [("virtual_size", ctypes.c_uint64),
                    ("resident_size", ctypes.c_uint64),
                    ("resident_size_max", ctypes.c_uint64),
                    ("policy", ctypes.c_int),
                    ("suspend_count", ctypes.c_int)]

    try:
        lib = ctypes.CDLL(None)
        task_self = ctypes.c_uint32.in_dll(lib, "mach_task_self_").value
        info = Info()
        count = ctypes.c_uint32(ctypes.sizeof(Info) // ctypes.sizeof(ctypes.c_uint32))
        lib.task_info.argtypes = [ctypes.c_uint32, ctypes.c_int, ctypes.c_void_p,
                                   ctypes.POINTER(ctypes.c_uint32)]
        lib.task_info.restype = ctypes.c_int
        kr = lib.task_info(task_self, 5, ctypes.byref(info), ctypes.byref(count))
        return int(info.resident_size) if kr == 0 else 0
    except Exception:
        return 0


def swap_mb() -> float:
    raw = subprocess.check_output(["/usr/sbin/sysctl", "-n", "vm.swapusage"], text=True)
    return float(raw.split("used = ")[1].split("M")[0])


def vm_stat_counts() -> dict[str, int]:
    """Cumulative pager counters used for the measurement-coupling check."""
    out: dict[str, int] = {}
    try:
        text = subprocess.check_output(["/usr/bin/vm_stat"], text=True)
    except Exception:
        return out
    for line in text.splitlines():
        if ":" not in line:
            continue
        key, _, value = line.partition(":")
        value = value.strip().rstrip(".").replace(",", "")
        if value.isdigit():
            out[key.strip()] = int(value)
    return out


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _record(name: str, cat: str, elapsed: float, stats: bool, args: dict) -> None:
    if stats:
        STATS[name] = STATS.get(name, 0.0) + elapsed


@contextmanager
def stage(name: str, cat: str = "host", stats: bool = False,
          sp_kind: str | None = None, sp_value: int = 0, **args):
    """Wall-clock span recorded on the software axis and as an os_signpost."""
    ev = TRACE.begin(name, cat, **args) if TRACE else None
    sid = sp.begin(sp_kind, sp_value) if sp_kind else None
    started = time.perf_counter()
    try:
        yield
    finally:
        elapsed = time.perf_counter() - started
        if stats:
            STATS[name] = STATS.get(name, 0.0) + elapsed
        if TRACE:
            TRACE.end(ev)
        if sp_kind:
            sp.end(sp_kind, sid)


def call_stage(name: str, cat: str, fn, *fargs, stats: bool = True,
               sp_kind: str | None = None, sp_value: int = 0, **fkwargs):
    """Time a single call (used for context-manager enter/exit and statics)."""
    ev = TRACE.begin(name, cat) if TRACE else None
    sid = sp.begin(sp_kind, sp_value) if sp_kind else None
    started = time.perf_counter()
    try:
        return fn(*fargs, **fkwargs)
    finally:
        elapsed = time.perf_counter() - started
        if stats:
            STATS[name] = STATS.get(name, 0.0) + elapsed
        if TRACE:
            TRACE.end(ev)
        if sp_kind:
            sp.end(sp_kind, sid)


def register_block_indices(model) -> None:
    """Map block/attn/mlp object identities to their layer index for signposts."""
    for index, block in enumerate(model.transformer.transformer_blocks):
        BLOCK_INDEX[id(block)] = index
        BLOCK_INDEX[id(block.attn)] = index
        BLOCK_INDEX[id(block.img_mlp)] = index


def install_patches(mx) -> None:
    """Install software-axis observation points (no scheduling or tensor change)."""
    from mflux.models.common.latent_creator.latent_creator import LatentCreator
    from mflux.models.common.vae.vae_util import VAEUtil
    from mflux.models.qwen21.model.qwen21_text_encoder.qwen21_prompt_encoder import Qwen21PromptEncoder
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_attention import Qwen21Attention
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_feed_forward import Qwen21SwiGLUFeedForward
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_norm_out import Qwen21AdaLayerNormContinuous
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer import Qwen21Transformer
    from mflux.models.qwen21.model.qwen21_transformer.qwen21_transformer_block import Qwen21TransformerBlock
    from mflux.utils.image_util import ImageUtil
    from mlx import nn

    original_latents = LatentCreator.create_for_txt2img_or_img2img

    def timed_latents(*args, **kwargs):
        with stage("latent_create", "host", stats=True):
            return original_latents(*args, **kwargs)

    LatentCreator.create_for_txt2img_or_img2img = staticmethod(timed_latents)

    original_encode = Qwen21PromptEncoder.encode_prompt

    def timed_encode(*args, **kwargs):
        with stage("prompt_encode", "host", stats=True, sp_kind="prompt_encode"):
            result = original_encode(*args, **kwargs)
        # Capture the real encoder output length (template + system prefix +
        # prompt, before the system-prefix drop) so the mechanism probe can
        # plot token count against per-step time from the same run.
        try:
            embeds, mask = result
            prompt_arg = (args[0] if args and isinstance(args[0], str)
                          else kwargs.get("prompt"))
            TOKEN_COUNTS.append({
                "prompt_chars": len(prompt_arg) if isinstance(prompt_arg, str) else None,
                "encoder_tokens": int(embeds.shape[1]),
                "valid_tokens": int(mask.sum()) if mask is not None else None,
            })
            if "candidate_token_cap" in sys.modules:
                sys.modules["candidate_token_cap"].observe(
                    len(prompt_arg) if isinstance(prompt_arg, str) else 0,
                    int(embeds.shape[1]),
                    int(mask.sum()) if mask is not None else 0,
                )
        except Exception:
            pass
        return result

    Qwen21PromptEncoder.encode_prompt = staticmethod(timed_encode)

    original_decode = VAEUtil.decode

    def timed_decode(*args, **kwargs):
        with stage("vae_decode", "gpu", stats=True, sp_kind="vae"):
            return original_decode(*args, **kwargs)

    VAEUtil.decode = staticmethod(timed_decode)

    original_to_image = ImageUtil.to_image

    def timed_to_image(*args, **kwargs):
        with stage("to_image", "host", stats=True, sp_kind="to_image"):
            return original_to_image(*args, **kwargs)

    ImageUtil.to_image = staticmethod(timed_to_image)

    # -- transformer: request/step/text-cache/block/attn/mlp/final/head --------
    original_transformer_call = Qwen21Transformer.__call__

    def timed_transformer_call(self, t, config, *args, **kwargs):
        global LAST_STEP
        step = int(t) if isinstance(t, (int, float)) else -1
        LAST_STEP = step
        # text_len = encoder_hidden_states.shape[1] is what the image-attention
        # SDPA actually attends over (cached text K/V + image tokens); record it
        # once per run for the #200 round-12 token-axis probe.
        try:
            enc = args[1] if len(args) >= 2 else kwargs.get("encoder_hidden_states")
            if enc is not None:
                text_len = int(enc.shape[1])
                if not TEXT_LENS or TEXT_LENS[-1] != text_len:
                    TEXT_LENS.append(text_len)
        except Exception:
            pass
        with stage(f"denoise_step_{step:02d}", "step", stats=True,
                   sp_kind="step", sp_value=step, t=step):
            return original_transformer_call(self, t, config, *args, **kwargs)

    Qwen21Transformer.__call__ = timed_transformer_call

    original_text_cache = Qwen21Transformer._build_text_cache

    def timed_text_cache(self, *args, **kwargs):
        ru0 = rusage_now()
        with stage("text_cache", "host", stats=True, sp_kind="text_cache"):
            result = original_text_cache(self, *args, **kwargs)
        # One call per generation; attributes the whole text-cache cost.
        STAGE_RUSAGE["text_cache"] = rusage_delta(ru0)
        return result

    Qwen21Transformer._build_text_cache = timed_text_cache

    original_projection_pack = Qwen21Transformer.inference_projections

    class TimedProjections:
        """Times only the enter (pack) and exit (clear), not the generation body."""

        def __init__(self, inner):
            self._inner = inner

        def __enter__(self):
            return call_stage("projection_pack_enter", "host",
                              self._inner.__enter__, sp_kind="projection_pack")

        def __exit__(self, *exc):
            return call_stage("projection_pack_exit", "host",
                              self._inner.__exit__, *exc, sp_kind="projection_pack")

    def timed_projections(self):
        return TimedProjections(original_projection_pack(self))

    Qwen21Transformer.inference_projections = timed_projections

    original_image_forward = Qwen21TransformerBlock.image_forward

    def timed_image_forward(self, *args, **kwargs):
        index = BLOCK_INDEX.get(id(self), -1)
        with stage("block", "layer", stats=True, sp_kind="block", sp_value=index,
                   block=index):
            return original_image_forward(self, *args, **kwargs)

    Qwen21TransformerBlock.image_forward = timed_image_forward

    original_text_forward = Qwen21TransformerBlock.text_forward

    def timed_text_forward(self, *args, **kwargs):
        index = BLOCK_INDEX.get(id(self), -1)
        with stage("text_block", "layer", stats=True, sp_kind="text_block",
                   sp_value=index, block=index):
            return original_text_forward(self, *args, **kwargs)

    Qwen21TransformerBlock.text_forward = timed_text_forward

    original_image_attention = Qwen21Attention.image_attention

    def timed_image_attention(self, *args, **kwargs):
        index = BLOCK_INDEX.get(id(self), -1)
        with stage("attention", "layer", stats=True, sp_kind="attention",
                   sp_value=index, block=index):
            return original_image_attention(self, *args, **kwargs)

    Qwen21Attention.image_attention = timed_image_attention

    original_text_attention = Qwen21Attention.text_attention

    def timed_text_attention(self, *args, **kwargs):
        index = BLOCK_INDEX.get(id(self), -1)
        with stage("text_attn", "layer", stats=True, sp_kind="text_attn",
                   sp_value=index, block=index):
            return original_text_attention(self, *args, **kwargs)

    Qwen21Attention.text_attention = timed_text_attention

    original_mlp = Qwen21SwiGLUFeedForward.__call__

    def timed_mlp(self, *args, **kwargs):
        index = BLOCK_INDEX.get(id(self), -1)
        with stage("mlp", "layer", stats=True, sp_kind="mlp", sp_value=index,
                   block=index):
            return original_mlp(self, *args, **kwargs)

    Qwen21SwiGLUFeedForward.__call__ = timed_mlp

    original_norm_out = Qwen21AdaLayerNormContinuous.__call__

    def timed_norm_out(self, *args, **kwargs):
        with stage("final_norm", "host", stats=True, sp_kind="final_norm"):
            return original_norm_out(self, *args, **kwargs)

    Qwen21AdaLayerNormContinuous.__call__ = timed_norm_out

    class SignpostLinear(nn.Module):
        """Wraps the projection head so the (tiny) lm-head slice is labelled."""

        def __init__(self, inner):
            super().__init__()
            self.inner = inner

        def __call__(self, hidden_states):
            with stage("proj_head", "host", stats=True, sp_kind="proj_head"):
                return self.inner(hidden_states)

    # -- mx.eval drains --------------------------------------------------------
    original_eval = mx.eval

    def timed_eval(*args, **kwargs):
        eval_started = time.perf_counter()
        ru0 = rusage_now()
        with stage("eval", "gpu", stats=True, sp_kind="eval"):
            result = original_eval(*args, **kwargs)
        elapsed = time.perf_counter() - eval_started
        peak = int(mx.get_peak_memory())
        with SAMPLES_LOCK:
            SAMPLES.append({"step": LAST_STEP, "kind": "eval", "peak": peak,
                             "rss": current_rss_bytes(), "dur_ms": elapsed * 1000.0,
                             "ts": time.perf_counter(),
                             "rusage": rusage_delta(ru0)})
        return result

    mx.eval = timed_eval

    # Store constructors used after model load.
    install_patches._SignpostLinear = SignpostLinear  # type: ignore[attr-defined]


def install_model_wraps(model, mx) -> None:
    transformer = model.transformer
    transformer.proj_out = install_patches._SignpostLinear(transformer.proj_out)  # type: ignore[attr-defined]
    register_block_indices(model)


def install_step_cache_instrumentation() -> None:
    """Observe mflux's ``StepCache`` without changing its numerics.

    Records the deterministic skip set, the per-step reuse hits and the cost of
    the one-time signal evaluation.  A skipped step is also surfaced as its own
    ``denoise_step`` span and ``LAST_STEP`` is advanced to it: without that the
    instrument would lump a skipped step's scheduler ``mx.eval`` into the
    previous computed step, and the timeline could not show the removed work.
    The wrappers add only Python-level bookkeeping (two ``perf_counter`` reads
    per denoise step), identical on every arm.
    """
    from mflux.models.common.step_cache.step_cache import StepCache

    original_for_run = StepCache.for_run
    original_reuse = StepCache.reuse
    original_store = StepCache.store

    def observed_for_run(config, ratio, signal_fn=None):
        started = time.perf_counter()
        cache = original_for_run(config, ratio, signal_fn)
        STEP_CACHE_STATS.update({
            "instrumented": True,
            "ratio": ratio,
            "setup_seconds": round(time.perf_counter() - started, 6),
            "signal_fn": (getattr(signal_fn, "__name__", type(signal_fn).__name__)
                          if signal_fn is not None else None),
            "init_time_step": int(config.init_time_step),
            "num_inference_steps": int(config.num_inference_steps),
            "total_steps": (int(config.num_inference_steps)
                            - int(config.init_time_step)),
            "min_steps": int(StepCache.MIN_STEPS),
            "protected_fraction": float(StepCache.PROTECTED_FRACTION),
            "skip_steps": sorted(int(t) for t in cache.skip_steps),
            "skip_count": len(cache.skip_steps),
            "active": bool(cache.active),
        })
        return cache

    def observed_reuse(self, t):
        global LAST_STEP
        cached = original_reuse(self, t)
        STEP_CACHE_STATS["reuse_calls"] = STEP_CACHE_STATS.get("reuse_calls", 0) + 1
        if cached is None:
            return None
        step = int(t)
        LAST_STEP = step
        STEP_CACHE_STATS["reuse_hits"] = STEP_CACHE_STATS.get("reuse_hits", 0) + 1
        reused = STEP_CACHE_STATS.setdefault("reused_steps", [])
        if step not in reused:
            reused.append(step)
        # Near-zero transformer window, then the normal scheduler + eval: the
        # exact shape of the work the candidate deletes.
        with stage(f"denoise_step_{step:02d}", "step", stats=True,
                   sp_kind="step", sp_value=step, t=step, reused=True):
            return cached

    def observed_store(self, output):
        STEP_CACHE_STATS["store_calls"] = STEP_CACHE_STATS.get("store_calls", 0) + 1
        return original_store(self, output)

    StepCache.for_run = staticmethod(observed_for_run)
    StepCache.reuse = observed_reuse
    StepCache.store = observed_store


class RssSampler(threading.Thread):
    """Samples current RSS at a fixed interval; stopped by the owner."""

    def __init__(self, interval: float = 0.1):
        super().__init__(daemon=True, name="rss-sampler")
        self.interval = interval
        self._stop = threading.Event()
        self.rows: list[dict] = []

    def run(self) -> None:
        while not self._stop.is_set():
            self.rows.append({"ts": time.perf_counter(),
                               "rss": current_rss_bytes(),
                               "peak": 0})
            self._stop.wait(self.interval)

    def stop(self) -> None:
        self._stop.set()


def main() -> int:
    global TRACE, TRACE_PATH, STARTED, ATTACH_WAIT, SIGNPOST_RECEIPT

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--snapshot", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--trace", default="", help="Chrome trace JSON path; empty disables")
    parser.add_argument("--prompt-id", choices=sorted(PROMPTS), default="composition-en")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, default=512)
    parser.add_argument("--steps", type=int, default=40)
    parser.add_argument("--attach-wait", type=float, default=0.0,
                        help="sleep before imports so xctrace --attach can start first")
    parser.add_argument("--sample-ms", type=float, default=100.0)
    parser.add_argument("--hold-seconds", type=float, default=0.0,
                        help="stay alive after the receipt so an attached xctrace "
                             "can reach its --time-limit cleanly")
    parser.add_argument("--candidate", default="none",
                        choices=["none", "compile-whole", "vae-untiled",
                                 "longprompt-diag", "token-cap"],
                        help="optimization candidate installed before the recorder "
                             "patches, so before/after use the identical instrument")
    parser.add_argument("--token-cap", type=int, default=512,
                        help="max_length for the --candidate token-cap arm "
                             "(default 512; the stock cap is 2048)")
    parser.add_argument("--step-cache-ratio", type=float, default=None,
                        help="mflux TeaCache-style step reuse ratio within (0, 1); "
                             "None (default) is the off/baseline rollback path")
    parser.add_argument("--step-cache-control", action="store_true",
                        help="placebo arm: ratio=0.01 leaves the skip set empty but "
                             "still runs the signal-eval + reuse code path, so the "
                             "measurement apparatus can be shown unbiased (F4)")
    args = parser.parse_args()

    if args.step_cache_ratio is not None and not 0 < args.step_cache_ratio < 1:
        parser.error(f"--step-cache-ratio must be within (0, 1), got {args.step_cache_ratio}")
    if args.step_cache_control:
        if args.step_cache_ratio is not None:
            parser.error("--step-cache-control cannot be combined with --step-cache-ratio")
        args.step_cache_ratio = 0.01

    if args.attach_wait > 0:
        time.sleep(args.attach_wait)
    ATTACH_WAIT = args.attach_wait
    STARTED = time.perf_counter()
    usage_start = resource.getrusage(resource.RUSAGE_SELF)

    # Clock anchor: one short os_signpost interval whose emission times are also
    # captured on the perf_counter clock. The xctrace export of this interval
    # yields the affine offset between the software axis and the hardware
    # (trace) clock, so Chrome-trace spans and GPU rows can be joined exactly.
    anchor_perf_begin = time.perf_counter_ns()
    aid = sp.begin("anchor")
    time.sleep(0.02)
    anchor_perf_end = time.perf_counter_ns()
    sp.end("anchor", aid)

    args.output.mkdir(parents=True, exist_ok=True)
    TRACE_PATH = args.trace or None
    TRACE = Recorder(TRACE_PATH)
    trace_origin_perf_ns = time.perf_counter_ns()
    TRACE.origin_perf_ns = trace_origin_perf_ns  # type: ignore[attr-defined]
    TRACE.anchor_perf_begin_ns = anchor_perf_begin  # type: ignore[attr-defined]
    TRACE.anchor_perf_end_ns = anchor_perf_end  # type: ignore[attr-defined]
    seed, prompt = PROMPTS[args.prompt_id]
    snapshot = args.snapshot.resolve()
    swap_before = swap_mb()
    vm_before = vm_stat_counts()
    sampler = RssSampler(args.sample_ms / 1000.0)
    sampler.start()

    receipt: dict = {
        "schema_version": 2,
        "kind": "qwen-image21.timeline-diagnostic",
        "case": (f"{args.prompt_id}-{args.width}x{args.height}"
                 + (f"-sc{args.step_cache_ratio:g}"
                    + ("-ctl" if args.step_cache_control else "")
                    if args.step_cache_ratio is not None else "")
                 + (f"-cap{args.token_cap}" if args.candidate == "token-cap" else "")),
        "settings": {"steps": args.steps, "guidance": 1.0, "scheduler": "linear",
                     "low_ram": True, "seed": seed, "width": args.width,
                     "height": args.height, "prompt_id": args.prompt_id,
                     "prompt_chars": len(prompt),
                     "step_cache_ratio": args.step_cache_ratio,
                     "step_cache_control": bool(args.step_cache_control)},
        "snapshot": str(snapshot),
        "trace_path": TRACE_PATH,
        "attach_wait_seconds": ATTACH_WAIT,
        "anchor_perf_begin_ns": anchor_perf_begin,
        "anchor_perf_end_ns": anchor_perf_end,
        "trace_origin_perf_ns": trace_origin_perf_ns if TRACE_PATH else None,
        "signposts": {"enabled": sp.ENABLED, "missing": sp.MISSING,
                      "dylib": os.environ.get("QWENIMG_SIGNPOST_DYLIB", "")},
        "status": "running",
        "started_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }

    request = TRACE.begin(f"request_{args.width}x{args.height}", "timeline",
                          steps=args.steps, seed=seed) if TRACE else None
    sid_req = sp.begin("request")
    generate_started = None
    qmm_receipt = None
    try:
        with stage("imports", "host", stats=True):
            import mlx.core as mx
            import numpy as np
            from mflux.callbacks.callback_manager import CallbackManager
            from mflux.models.qwen21.cli.qwen21_generate import build_parser
            from mflux.models.qwen21.latent_creator.qwen21_latent_creator import Qwen21LatentCreator
            from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21

        import_s = STATS["imports"]

        # qmm BM64 is the promoted runtime default (#191): install it after the
        # import stage (so header inline/build is not charged to imports) and
        # before model load, as enginetailor.backends.mlx_affine_qmm's contract
        # requires.  QWENIMG_QMM_BM64=0 selects the rollback arm; both arms run
        # this same measure.py, so the only difference is the BM64 retile.
        _ROOT = Path(__file__).resolve().parents[2]
        if str(_ROOT) not in sys.path:
            sys.path.insert(0, str(_ROOT))
        from enginetailor.backends import mlx_affine_qmm as _qmm_backend
        qmm_receipt = _qmm_backend.install_from_env()

        cli_args = [
            "--model", str(snapshot), "--base-model", "qwen-image-2.1",
            "--steps", str(args.steps), "--scheduler", "linear", "--guidance", "1.0",
            "--width", str(args.width), "--height", str(args.height), "--seed", str(seed),
            "--prompt", prompt, "--low-ram", "--metadata",
            "--output", str(args.output / "image.png"),
        ]
        if args.step_cache_ratio is not None:
            # Same namespace the real CLI hands to CallbackManager, so any
            # callback that reads the ratio sees what the arm actually ran.
            cli_args += ["--step-cache-ratio", f"{args.step_cache_ratio:g}"]
        previous_argv = sys.argv
        try:
            sys.argv = ["mflux-generate-qwen-2.1", *cli_args]
            cli = build_parser().parse_args()
        finally:
            sys.argv = previous_argv

        # Model first: the candidate patches the live transformer instance.
        with stage("model_load", "host", stats=True):
            model = QwenImage21(model_path=str(snapshot))
        load_s = STATS["model_load"]

        if args.candidate not in (None, "", "none"):
            # Candidate installs before install_patches(), so
            # install_patches() captures the candidate as original_text_cache
            # and the text_cache signpost/Chrome recorder times the candidate
            # with the identical instrument used for the baseline.
            if args.candidate == "vae-untiled":
                # MemorySaver.__init__ only runs later, at
                # CallbackManager.register_callbacks(); the wrapped/no-tiling
                # proof is checked there (after generate) so a no-op cannot
                # reach the receipt.
                import candidate_vae_decode
                CANDIDATE_STATS.update(
                    candidate_vae_decode.install(args.candidate, model=model))
            elif args.candidate == "longprompt-diag":
                # #200 round-12 diagnostic: bypass mx.compile and force an
                # mx.eval after the attention and MLP phases inside each image
                # block, so GPU time per phase can be attributed.  Installed
                # before install_patches() for identical instrumentation.
                import candidate_longprompt_diag
                CANDIDATE_STATS.update(
                    candidate_longprompt_diag.install(args.candidate, model=model))
            elif args.candidate == "token-cap":
                # #200 round-12 bounded lever: lower the LanguageTokenizer's
                # max_length so the text stream (and every image-attention key
                # sequence) is shorter.  Changes prompt semantics -> reviewed-
                # tolerance-v1 + A007 four-case review required.
                import candidate_token_cap
                CANDIDATE_STATS.update(
                    candidate_token_cap.install(args.candidate, model=model,
                                                max_length=args.token_cap))
            else:
                import candidate_text_cache
                CANDIDATE_STATS.update(
                    candidate_text_cache.install(args.candidate, model=model))
                patched = int(CANDIDATE_STATS.get("patched_transformers", 0))
                if patched < 1:
                    raise RuntimeError(
                        "candidate installed but reached no transformer instance "
                        f"(mode={args.candidate!r}, receipt={CANDIDATE_STATS!r}); "
                        "refusing to record a no-op candidate as a measurement")
        else:
            CANDIDATE_STATS.update({"mode": "none", "installed": False,
                                    "patched_transformers": 0})

        # Installed on every arm (baseline included) so the wrapper overhead is
        # symmetric and the inactive cache is itself evidence for the control.
        install_step_cache_instrumentation()
        install_patches(mx)
        install_model_wraps(model, mx)

        CallbackManager.register_callbacks(cli, model, Qwen21LatentCreator)
        mx.synchronize()

        generate_started = time.perf_counter()
        with stage("generate_image", "host", stats=True):
            image = QwenImage21.generate_image(
                model, seed=seed, prompt=prompt, num_inference_steps=args.steps,
                guidance=1.0, scheduler="linear", negative_prompt=None,
                step_cache_ratio=args.step_cache_ratio,
                width=args.width, height=args.height,
            )
        mx.synchronize()
        generate_s = time.perf_counter() - generate_started
        sp.end("request", sid_req)
        sid_req = None

        with stage("save", "host", stats=True):
            image.save(path=str(args.output / "image.png"), export_json_metadata=False)
        image_sha = sha256(args.output / "image.png")
        rgb = np.asarray(image.image.convert("RGB"))
        np.save(args.output / "rgb.npy", rgb, allow_pickle=False)

        # Per-step series from the software axis (host span, eval peak, RSS).
        per_step: dict[int, dict] = {}
        for ev in TRACE.events if TRACE else []:
            if ev.get("cat") == "step":
                t = int(ev.get("args", {}).get("t", -1))
                if t >= 0:
                    per_step.setdefault(t, {})["host_ms"] = round(ev["dur"] / 1000.0, 4)
        with SAMPLES_LOCK:
            for sample in SAMPLES:
                t = sample["step"]
                if t >= 0:
                    row = per_step.setdefault(t, {})
                    row["peak_bytes"] = max(row.get("peak_bytes", 0), sample["peak"])
                    row["rss_bytes"] = max(row.get("rss_bytes", 0), sample["rss"])
                    if sample.get("kind") == "eval":
                        row["eval_ms"] = round(row.get("eval_ms", 0.0)
                                                + sample.get("dur_ms", 0.0), 4)

        # Candidate-exercise gate: a receipt claiming an optimization was
        # measured must prove the candidate's own code ran.  inference_projections
        # __exit__ pops the active _STATE entry, so accounting is read from the
        # durable _HISTORY / _TEXT_CACHE_CALLS counters.
        if CANDIDATE_STATS.get("installed") and "candidate_text_cache" in sys.modules:
            exercised = sys.modules["candidate_text_cache"].stats()
            calls = int(exercised.get("text_cache_calls", 0))
            compiled = int(exercised.get("compiled_transformers", 0))
            if calls < 1 or compiled < 1:
                raise RuntimeError(
                    "candidate installed but patched_build() never executed "
                    f"(text_cache_calls={calls}, compiled_transformers={compiled}); "
                    "refusing to record a no-op candidate as a measurement")
        if CANDIDATE_STATS.get("installed") and "candidate_vae_decode" in sys.modules:
            exercised = sys.modules["candidate_vae_decode"].stats()
            final = exercised.get("candidate_tiling_config") or {}
            if exercised.get("wrapped") is not True or final.get("tiles_per_dim") is not None:
                raise RuntimeError(
                    "vae-untiled candidate installed but MemorySaver did not apply "
                    f"the no-tiling config (receipt={exercised}); refusing to record "
                    "a no-op candidate as a measurement")
        if CANDIDATE_STATS.get("installed") and "candidate_longprompt_diag" in sys.modules:
            exercised = sys.modules["candidate_longprompt_diag"].stats()
            calls = int(exercised.get("image_forward_calls", 0))
            if calls < 1:
                raise RuntimeError(
                    "longprompt-diag candidate installed but image_forward never "
                    f"executed (calls={calls}); refusing to record a no-op candidate")
        if CANDIDATE_STATS.get("installed") and "candidate_token_cap" in sys.modules:
            exercised = sys.modules["candidate_token_cap"].stats()
            if exercised.get("installed") is not True or int(exercised.get("calls", 0)) < 1:
                raise RuntimeError(
                    "token-cap candidate installed but the patched tokenizer was "
                    f"never used (receipt={exercised}); refusing to record a no-op "
                    "candidate as a measurement")

        # Step-cache hygiene: a receipt claiming reuse ran must prove its skip
        # set was actually exercised.  The control is the deliberate exception
        # -- an empty skip set is the whole point of that arm.
        if args.step_cache_ratio is not None:
            selected = int(STEP_CACHE_STATS.get("skip_count", 0))
            hits = int(STEP_CACHE_STATS.get("reuse_hits", 0))
            if args.step_cache_control:
                if selected != 0 or hits != 0:
                    raise RuntimeError(
                        "step-cache control must select and hit no steps, got "
                        f"skip_count={selected} reuse_hits={hits}")
            else:
                if selected < 1 or hits < 1:
                    raise RuntimeError(
                        "step-cache candidate selected or hit no steps "
                        f"(skip_count={selected} reuse_hits={hits}); refusing "
                        "to record a no-op candidate as a measurement")
                if hits != selected:
                    raise RuntimeError(
                        f"step-cache skip mismatch: skip_steps={selected} "
                        f"reuse_hits={hits}")

        receipt.update(
            status="complete",
            import_seconds=round(import_s, 4),
            load_seconds=round(load_s, 4),
            projection_pack_seconds=round(STATS.get("projection_pack_enter", 0.0)
                                           + STATS.get("projection_pack_exit", 0.0), 4),
            text_cache_seconds=round(STATS.get("text_cache", 0.0), 4),
            generate_seconds=round(generate_s, 4),
            step_host_seconds=round(sum(v for k, v in STATS.items()
                                         if k.startswith("denoise_step_")), 4),
            eval_seconds=round(STATS.get("eval", 0.0), 4),
            prompt_encode_seconds=round(STATS.get("prompt_encode", 0.0), 4),
            # #200 round-12 token-axis probe: real encoder length and the
            # text_len the image-attention SDPA attends over (after the 2048
            # tokenizer cap and the 14-token system-prefix drop).
            text_tokens=TOKEN_COUNTS[0] if TOKEN_COUNTS else None,
            text_len=TEXT_LENS[0] if TEXT_LENS else None,
            text_len_series=TEXT_LENS,
            vae_seconds=round(STATS.get("vae_decode", 0.0), 4),
            to_image_seconds=round(STATS.get("to_image", 0.0), 4),
            save_seconds=round(STATS.get("save", 0.0), 4),
            process_seconds=round(time.perf_counter() - STARTED, 4),
            mlx_peak_bytes=int(mx.get_peak_memory()),
            max_rss_bytes=int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss),
            final_rss_bytes=current_rss_bytes(),
            swap_mb_before=swap_before,
            swap_mb_after=swap_mb(),
            vm_stat_before=vm_before,
            vm_stat_after=vm_stat_counts(),
            image_sha256=image_sha,
            rgb_sha256=hashlib.sha256(rgb.tobytes()).hexdigest(),
            shape=list(rgb.shape),
            mlx=mx.__version__,
            mflux=importlib.metadata.version("mflux"),
            trace_events=len(TRACE.events) if TRACE else 0,
            trace_dropped=TRACE.dropped if TRACE else 0,
            signpost_ctypes_calls=sp.CALLS,
            per_step=[{"t": t, **per_step[t]} for t in sorted(per_step)],
            rss_samples=len(sampler.rows),
            rusage_self={key: getattr(resource.getrusage(resource.RUSAGE_SELF), key)
                         for key in ("ru_utime", "ru_stime", "ru_maxrss", "ru_minflt",
                                     "ru_majflt", "ru_nswap", "ru_inblock", "ru_oublock",
                                     "ru_nvcsw", "ru_nivcsw")},
            rusage_self_delta={key: getattr(resource.getrusage(resource.RUSAGE_SELF), key)
                               - getattr(usage_start, key)
                               for key in ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt",
                                           "ru_nswap", "ru_inblock", "ru_oublock",
                                           "ru_nvcsw", "ru_nivcsw")},
            # -- #190 qmm BM64 runtime default (receipt: tiles/installed/calls)
            qmm_bm64=dict(qmm_receipt) if qmm_receipt is not None else None,
            # -- #178 candidate instrumentation ---------------------------------
            # stats() may carry live callables (e.g. candidate_vae_decode's
            # stats_fn); strip them so the receipt stays JSON-serializable.
            candidate={k: v for k, v in CANDIDATE_STATS.items()
                       if not callable(v)},
            candidate_stats={k: v for k, v in (
                                 sys.modules["candidate_text_cache"].stats()
                                 if CANDIDATE_STATS.get("installed")
                                 and "candidate_text_cache" in sys.modules
                                 else (sys.modules["candidate_vae_decode"].stats()
                                       if CANDIDATE_STATS.get("installed")
                                       and "candidate_vae_decode" in sys.modules
                                       else (sys.modules["candidate_longprompt_diag"].stats()
                                             if CANDIDATE_STATS.get("installed")
                                             and "candidate_longprompt_diag" in sys.modules
                                             else (sys.modules["candidate_token_cap"].stats()
                                                   if CANDIDATE_STATS.get("installed")
                                                   and "candidate_token_cap" in sys.modules
                                                   else {})))).items()
                             if not callable(v)},
            # -- #195 step-cache instrumentation --------------------------------
            step_cache=dict(STEP_CACHE_STATS),
            step_cache_control=bool(args.step_cache_control),
            stage_rusage={name: {k: round(v, 6) for k, v in delta.items()}
                          for name, delta in STAGE_RUSAGE.items()},
            eval_rusage=[{"step": s["step"], "dur_ms": round(s["dur_ms"], 4),
                           "rusage": {k: round(v, 6) for k, v in s["rusage"].items()}}
                          for s in SAMPLES if s.get("kind") == "eval"],
        )
    except BaseException as exc:
        receipt.update(status="failed", error=f"{type(exc).__name__}: {exc}",
                       qmm_bm64=(dict(qmm_receipt)
                                 if qmm_receipt is not None else None))
        raise
    finally:
        if sid_req is not None:
            sp.end("request", sid_req)
        sampler.stop()
        sampler.join(timeout=2.0)
        if TRACE:
            if request is not None:
                TRACE.end(request)
            TRACE.instant("process_end", "timeline",
                          process_seconds=round(time.perf_counter() - STARTED, 4))
            TRACE.flush()
        receipt.setdefault("rss_series", [{"ts": round(r["ts"] - STARTED, 4),
                                            "rss": r["rss"]} for r in sampler.rows])
        # The install-time snapshot has tiled_calls=0; refresh from the backend
        # so the receipt proves the BM64 retile actually served the denoise GEMMs.
        if qmm_receipt is not None:
            try:
                receipt["qmm_bm64"] = _qmm_backend.stats()
            except Exception:  # diagnostic only; never mask the measurement
                pass
        receipt["finished_utc"] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        (args.output / "receipt.json").write_text(json.dumps(receipt, indent=2) + "\n")
        print(json.dumps({k: v for k, v in receipt.items() if k != "rss_series"}, indent=2),
              flush=True)
    if args.hold_seconds > 0:
        # The measurement itself is over; keep the pid alive so the recorder can
        # terminate on its own time limit instead of on target exit.
        time.sleep(args.hold_seconds)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
