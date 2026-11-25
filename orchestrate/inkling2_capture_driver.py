"""Trusted in-process driver for ``metal_capture_service`` (inkling2 native lane).

Runs under the bundled mlx interpreter with ``PYTHONPATH=<frozen candidate checkout>:<mlx site-packages>``.
This file always comes from the control checkout; the only candidate code it runs is the engine
(``enginetailor.models.inkling2.native``) imported from the frozen checkout. The prompts are read from
the control checkout too. ``mlx`` and ``enginetailor`` are imported lazily, so plain stdlib python can
import this module (tests do).

Per requested cell it runs one decode phase named ``<cell>_<suffix>`` and records the MTP
``cycle_log`` plus a wall-clock ``time.time()`` stamp at every draft proposal (one per cycle), so
``mst_report.py report --driver`` can place each cycle on the trace's time axis. The output JSON is
rewritten after every phase, so a crash or an xctrace time limit keeps what finished.

    python3 inkling2_capture_driver.py --model-dir DIR --out JSON --cells e1k,e100k --tokens 256 --suffix TRACED
    python3 inkling2_capture_driver.py --probe --out JSON      # no model: ~3 s of named MLX matmul/gemv shaders
"""
from __future__ import annotations

import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import statistics
import subprocess
import time

CONTROL = Path(__file__).resolve().parents[1]
PROMPTS = CONTROL / "enginetailor" / "models" / "inkling2" / "testdata" / "inkling2-e2e-prompts.json"
CELLS = ("e1k", "e10k", "e100k")
SUFFIX_RE = re.compile(r"[A-Za-z0-9_]{1,24}\Z")
PHASE_KEYS = ("build_ms", "encode_ms", "wait_ms", "host_ms")
PREFILL_STEP = 2048


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--probe", action="store_true", help="no model: a short MLX matmul/gemv loop")
    parser.add_argument("--model-dir")
    parser.add_argument("--cells", help="comma-separated subset of " + ",".join(CELLS))
    parser.add_argument("--tokens", type=int)
    parser.add_argument("--suffix")
    args = parser.parse_args(argv)
    given = [args.model_dir, args.cells, args.tokens, args.suffix]
    if args.probe:
        if any(value is not None for value in given):
            parser.error("--probe takes only --out")
        return args
    if any(value is None for value in given):
        parser.error("--model-dir, --cells, --tokens and --suffix are required without --probe")
    cells = args.cells.split(",")
    if len(set(cells)) != len(cells) or not set(cells) <= set(CELLS):
        parser.error(f"--cells must be distinct members of {CELLS}")
    if not 16 <= args.tokens <= 1024:
        parser.error("--tokens must be within 16..1024")
    if not SUFFIX_RE.fullmatch(args.suffix):
        parser.error("--suffix must match [A-Za-z0-9_]{1,24}")
    args.cells = cells
    return args


def _median(values: list) -> float | None:
    return statistics.median(values) if values else None


def phase_summary(mtp: dict | None, starts: list, *, tokens: list, prompt_tokens: int, ttft_s: float,
                  decode_s: float, peak_memory_gb: float | None = None) -> dict:
    """One decode phase as ``mst_report`` reads it; medians over full-depth cycles after cycle 0."""
    mtp = mtp or {}
    log = list(mtp.get("cycle_log") or [])
    depth = mtp.get("depth")
    steady = [c for c in log[1:] if c.get("k") == depth]
    n = len(tokens)
    out = {"n_tokens": n, "prompt_tokens": prompt_tokens, "ttft_s": ttft_s, "decode_s": decode_s,
           "tpot_ms": 1000.0 * decode_s / (n - 1) if n > 1 else None, "peak_memory_gb": peak_memory_gb,
           "tokens_sha": hashlib.sha256(json.dumps(tokens).encode()).hexdigest()[:16],
           "depth": depth, "cycles": mtp.get("cycles"), "tokens_per_cycle": mtp.get("tokens_per_cycle"),
           "accept_hist": mtp.get("accept_hist"), "steady_cycles": len(steady),
           "cycle_ms_median": _median([sum(c[k] for k in PHASE_KEYS) for c in steady])}
    out.update({f"{k}_median": _median([c[k] for c in steady]) for k in PHASE_KEYS})
    out.update({"starts_aligned": len(starts) == len(log), "starts": list(starts), "cycle_log": log})
    return out


def decode_phase(native, model, tok, ids: list, n_tokens: int) -> dict:
    """``native.generate`` with ``time.time()`` stamped at every draft proposal; the hook is always undone."""
    draft = getattr(model, "_et_mtp_draft", None)
    starts: list = []
    if draft is not None:
        shadowed = "propose" in vars(draft)
        original = draft.propose

        def stamped(*args, **kwargs):
            starts.append(time.time())
            return original(*args, **kwargs)
        draft.propose = stamped
    try:
        g = native.generate(model, tok, ids, n_tokens, prefill_step=PREFILL_STEP)
    finally:
        if draft is not None:
            if shadowed:
                draft.propose = original
            else:
                del draft.propose
    return phase_summary(getattr(g, "mtp", None), starts, tokens=list(g.tokens), prompt_tokens=g.prompt_tokens,
                         ttft_s=g.ttft_s, decode_s=g.decode_s, peak_memory_gb=g.peak_memory_gb)


def checkout_commit() -> str | None:
    """HEAD of the checkout ``enginetailor`` resolves to (found, not imported), or None."""
    import importlib.util
    spec = importlib.util.find_spec("enginetailor")
    if spec is None or not spec.origin:
        return None
    try:
        head = subprocess.run(["git", "-C", str(Path(spec.origin).resolve().parents[1]), "rev-parse", "HEAD"],
                              capture_output=True, text=True, timeout=60).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None
    return head or None


def probe(seconds: float = 3.0) -> dict:
    import mlx.core as mx
    a = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    b = mx.random.normal((2048, 2048)).astype(mx.bfloat16)
    v = mx.random.normal((1, 2048)).astype(mx.bfloat16)
    mx.eval(a, b, v)
    steps, started = 0, time.time()
    while time.time() - started < seconds:
        mx.eval(a @ b)
        mx.eval(v @ a)
        steps += 1
    return {"steps": steps, "start": started, "end": time.time(),
            "ops": ["matmul bf16 2048x2048x2048", "gemv bf16 1x2048x2048"]}


def main(argv=None) -> int:
    args = parse_args(argv)
    result: dict = {"commit": checkout_commit(), "pid": os.getpid(),
                    "started_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "driver": str(Path(__file__))}

    def save() -> None:
        temporary = args.out.with_name(args.out.name + ".tmp")
        temporary.write_text(json.dumps(result, indent=1, default=str) + "\n")
        os.replace(temporary, args.out)
    save()
    if args.probe:
        result["probe"] = probe()
        save()
        print("PROBE", json.dumps(result["probe"]), flush=True)
        return 0

    import mlx.core as mx
    from enginetailor.models.inkling2 import native
    started = time.perf_counter()
    model, tok, _ = native.load(args.model_dir)
    native.attach_draft(model, args.model_dir)
    result["load_s"] = time.perf_counter() - started
    result["runtime"] = {k: getattr(native, k) for k in dir(native) if k.startswith("RUNTIME_")}
    spec = json.loads(PROMPTS.read_text())
    result["prompts_sha256"] = hashlib.sha256(PROMPTS.read_bytes()).hexdigest()
    wanted = set(args.cells) | {"e1k"}
    prompts = {p["id"]: native.prompt_ids(tok, [{"role": "system", "content": spec["system"]},
                                                {"role": "user", "content": spec["instruction"] + p["text"]}])
               for p in spec["prompts"] if p["id"] in wanted}
    result["prompt_tokens"] = {k: len(v) for k, v in prompts.items()}
    result["phases"] = {}
    save()
    native.generate(model, tok, prompts["e1k"], 32, prefill_step=PREFILL_STEP)  # warm-up, not recorded
    mx.clear_cache()
    for cell in args.cells:
        name = f"{cell}_{args.suffix}"
        result["phases"][name] = decode_phase(native, model, tok, prompts[cell], args.tokens)
        mx.clear_cache()
        save()
        brief = {k: v for k, v in result["phases"][name].items() if k not in ("starts", "cycle_log")}
        print("PHASE", name, json.dumps(brief), flush=True)
    result["peak_memory_gb_process"] = mx.get_peak_memory() / 2 ** 30
    save()
    print("DONE", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
