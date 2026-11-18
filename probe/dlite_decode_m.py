#!/usr/bin/env python3
"""Real-shape audit of the production decode path (issue #551): which M do the target's
nn.Linear projections actually see?

The contract is `runs/dlite-m-switch-e2e-20261118/PLAN.md` (committed and pushed before
any device run). This probe changes no source: it loads the pinned model and draft,
installs a call counter on `mlx.nn.Linear.__call__`, runs the production
`Engine.generate` on two registered workload cases, and records the input row count M
(`prod(x.shape[:-1])`, i.e. what the matmul kernel sees after MLX folds a shared weight's
batch into M) of every projection call, tagged `prefill` / `verify` / `draft`.

    python3 probe/dlite_decode_m.py                 # plan; no MLX, no device
    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      <py> probe/dlite_decode_m.py --window --model DIR --draft DIR --archive DIR
    python3 probe/dlite_decode_m.py --summarize --archive DIR

The switch under test (runs/dlite-proj-gemm-knobs-20261118) uses the production `a`
kernel at M <= 15 and the transposed c4 direction at M >= 16. The decision rule in PLAN
section 2 is frozen: a single `verify`-phase target projection call with M >= 16 is
TRIGGERED; otherwise the switch is TRIGGER-FREE on the registered workload.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

CASES = ("code-zh-fix", "qwen35_4b-documents-2048")
NEW_TOKENS = 32
THRESHOLD = 16                  # the M switch selects c4 at M >= 16
EXPECTED_LINEAR_CALLS = 248     # 7.138 GB of 32-layer projections per target forward
PROCESS_TIMEOUT_S = 1800.0      # owner 2026-11-18 15:00 (附记 F): one widened window
WINDOW_BUDGET_S = 2700.0
WINDOW_SWAP_GROWTH_MB = 2048.0   # owner stop rule: growth > 2048 MB => stop and keep evidence
WINDOW_SWAP_USED_MB = 6144.0     # owner stop rule: total used > 6 GB => stop
HEARTBEAT_S = 30.0
RSS_CAP_MB = 12 * 1024.0
PREFLIGHT_SWAP_MB, PREFLIGHT_DISK_GB, PREFLIGHT_MAX_LOAD = 3000.0, 15.0, 4.0
DECODE_PHASES = ("verify",)


# ---------------------------------------------------------------------------
# Pure helpers (no MLX; exercised by tests/test_dlite_decode_m.py)
# ---------------------------------------------------------------------------

def call_m(shape):
    """Output rows M of a matmul: every leading dim is a row, the last dim is K."""
    shape = tuple(int(d) for d in shape)
    if len(shape) <= 1:
        return 1
    return int(math.prod(shape[:-1]))


def call_batch(shape):
    """Leading dims before the row dim; 1 means a plain (M, K) / (1, M, K) call."""
    shape = tuple(int(d) for d in shape)
    if len(shape) <= 2:
        return 1
    return int(math.prod(shape[:-2]))


def _hist(values):
    out = {}
    for value in values:
        key = str(int(value))
        out[key] = out.get(key, 0) + 1
    return dict(sorted(out.items(), key=lambda item: int(item[0])))


def summarize(calls, forwards, cases, threshold=THRESHOLD):
    """Per-phase M histogram plus the frozen TRIGGERED / TRIGGER-FREE verdict."""
    by_phase = {}
    for call in calls:
        by_phase.setdefault(call["phase"], []).append(call)
    phases = {}
    for phase, group in by_phase.items():
        ms = [c["m"] for c in group]
        phases[phase] = {"calls": len(group), "m": _hist(ms), "max_m": max(ms),
                         "calls_ge_threshold": sum(m >= threshold for m in ms)}
    verify = by_phase.get("verify", [])
    verify_ms = [c["m"] for c in verify]
    verify_forwards = [f for f in forwards if f["phase"] == "verify"]
    triggered_forwards = [f for f in verify_forwards if any(c["m"] >= threshold for c in calls
                                                           if c["phase"] == "verify"
                                                           and c.get("fwd") == f["fwd"])]
    trigger_calls = sum(m >= threshold for m in verify_ms)
    trigger = {"phase": "verify", "threshold": threshold, "calls": len(verify),
               "calls_ge_threshold": trigger_calls,
               "share_ge_threshold": (trigger_calls / len(verify)) if verify else None,
               "forwards": len(verify_forwards),
               "forwards_with_ge_threshold": len(triggered_forwards),
               "max_m": max(verify_ms) if verify_ms else None,
               "triggered": trigger_calls > 0}
    return {
        "schema": "enginetailor.dlite_decode_m.summary.v1",
        "threshold": threshold, "decode_phases": list(DECODE_PHASES),
        "phases": phases, "trigger": trigger,
        "verdict": "TRIGGERED" if trigger["triggered"] else "TRIGGER-FREE",
        "verify_forward_tokens": _hist([f["tokens"] for f in verify_forwards]),
        "verify_forward_linear_calls": _hist([f["linear_calls"] for f in verify_forwards]),
        "all_verify_forwards_expected": all(f["linear_calls"] == EXPECTED_LINEAR_CALLS
                                            for f in verify_forwards),
        "forwards": forwards, "cases": cases,
    }


def plan():
    return {"schema": "enginetailor.dlite_decode_m.plan.v1", "cases": list(CASES),
            "new_tokens": NEW_TOKENS, "threshold": THRESHOLD,
            "expected_linear_calls": EXPECTED_LINEAR_CALLS,
            "verdict_rule": "TRIGGERED iff any verify-phase nn.Linear call has M >= 16",
            "load_mode": "lazy+per-leaf (default); --eager-load reproduces the production eager load",
            "limits": {"process_s": PROCESS_TIMEOUT_S, "window_s": WINDOW_BUDGET_S,
                       "rss_mb": RSS_CAP_MB, "swap_mb": PREFLIGHT_SWAP_MB,
                       "swap_growth_mb": WINDOW_SWAP_GROWTH_MB,
                       "swap_used_mb": WINDOW_SWAP_USED_MB, "heartbeat_s": HEARTBEAT_S,
                       "disk_gb": PREFLIGHT_DISK_GB, "load": PREFLIGHT_MAX_LOAD}}


# ---------------------------------------------------------------------------
# Instrumentation (imports MLX only when a device process runs)
# ---------------------------------------------------------------------------

def install(engine):
    """Count every nn.Linear call on the production engine; return (state, restore)."""
    import mlx.nn as nn
    from enginetailor.models.qwen35_dlite.engine import Target, Draft, Engine

    state = {"phase": "other", "fwd": 0, "calls": [], "forwards": []}
    originals = {"call": nn.Linear.__call__, "prefill": Target.prefill, "forward": Target.forward,
                 "propose": Draft.propose, "generate": Engine.generate}

    def call(self, x):
        shape = tuple(x.shape)
        state["calls"].append({"phase": state["phase"], "m": call_m(shape),
                               "batch": call_batch(shape),
                               "fwd": state["fwd"] if state["phase"] in ("prefill", "verify") else None})
        return originals["call"](self, x)

    def prefill(self, *args, **kwargs):
        previous = state["phase"]
        state["phase"] = "prefill"
        try:
            return originals["prefill"](self, *args, **kwargs)
        finally:
            state["phase"] = previous

    def forward(self, *args, **kwargs):
        previous = state["phase"]
        phase = ("prefill" if previous == "prefill"
                 else "verify" if previous == "generate" else "other")
        if phase == "other":
            return originals["forward"](self, *args, **kwargs)
        state["fwd"] += 1
        forward_id = state["fwd"]
        start = len(state["calls"])
        state["phase"] = phase
        try:
            return originals["forward"](self, *args, **kwargs)
        finally:
            state["phase"] = previous
            tokens = args[0] if args else kwargs.get("toks")
            state["forwards"].append({"phase": phase, "fwd": forward_id,
                                      "tokens": int(tokens.size),
                                      "linear_calls": len(state["calls"]) - start})

    def propose(self, *args, **kwargs):
        previous = state["phase"]
        state["phase"] = "draft"
        try:
            return originals["propose"](self, *args, **kwargs)
        finally:
            state["phase"] = previous

    def generate(self, *args, **kwargs):
        previous = state["phase"]
        state["phase"] = "generate"
        try:
            return originals["generate"](self, *args, **kwargs)
        finally:
            state["phase"] = previous

    nn.Linear.__call__ = call
    Target.prefill, Target.forward = prefill, forward
    Draft.propose, Engine.generate = propose, generate

    def restore():
        nn.Linear.__call__ = originals["call"]
        Target.prefill, Target.forward = originals["prefill"], originals["forward"]
        Draft.propose, Engine.generate = originals["propose"], originals["generate"]

    return state, restore


# The tied embedding is the one 1.27 GB tensor; reading it inside the eager 8.4 GB
# `mx.eval` faults pages from the slow external volume while the GPU command buffer
# waits, which is the GPU watchdog failure 附记 B records. Prewarm its file pages and
# materialize every other parameter one tensor at a time so no command buffer waits
# on more than one tensor. The forward path is the production Engine.generate.
EMBED_KEY = "model.language_model.embed_tokens.weight"


def tensor_files(model_dir):
    """Safetensors shards only; AppleDouble `._*` companions share the suffix on APFS/exFAT."""
    return [path for path in sorted(Path(model_dir).glob("*.safetensors"))
            if not path.name.startswith("._")]


def tensor_span(path, key):
    """Byte offset/count/shape of one safetensors tensor, from the file's own JSON header."""
    with open(path, "rb") as handle:
        header_len = int.from_bytes(handle.read(8), "little")
        header = json.loads(handle.read(header_len))
    if key not in header:
        return None
    start, end = header[key]["data_offsets"]
    return {"offset": 8 + header_len + start, "bytes": end - start,
            "shape": list(header[key].get("shape", []))}


def prewarm_embedding(model_dir, chunk_bytes=64 * 2 ** 20):
    """Read the tied embedding's raw bytes once, so the per-leaf copy is cached.

    bf16 is not a numpy dtype, so this reads the tensor's byte span from the safetensors
    header instead of materializing it through a framework.
    """
    for path in tensor_files(model_dir):
        span = tensor_span(path, EMBED_KEY)
        if span is None:
            continue
        with open(path, "rb") as handle:
            handle.seek(span["offset"])
            remaining = span["bytes"]
            while remaining > 0:
                chunk = handle.read(min(chunk_bytes, remaining))
                if not chunk:
                    raise IOError(f"short read in {path.name}")
                remaining -= len(chunk)
        return {"path": path.name, "shape": span["shape"], "bytes": span["bytes"]}
    raise ValueError(f"{EMBED_KEY} not found under {model_dir}")


def load_engine(model_dir, draft_dir, eager=False):
    """Load the production Engine; return (engine, load receipt).

    `eager` is the production schedule (mlx-lm's default) and works when the weights are
    on a fast local disk. The audit's default is the lazy schedule plus per-tensor
    materialization, which keeps every GPU command buffer short on the external volume;
    the Engine object, weights, and `Engine.generate` path are unchanged.
    """
    import mlx.core as mx
    import enginetailor.models.qwen35_dlite.engine as engine_module
    from enginetailor.models.qwen35_dlite.engine import Engine, _leaves

    started = time.perf_counter()
    if eager:
        engine = Engine(model_dir, draft_dir)
        return engine, {"mode": "eager", "load_s": time.perf_counter() - started}
    embedding = prewarm_embedding(model_dir)
    original = engine_module.load

    def lazy_load(*args, **kwargs):
        kwargs.setdefault("lazy", True)
        return original(*args, **kwargs)

    engine_module.load = lazy_load
    try:
        engine = Engine(model_dir, draft_dir)
    finally:
        engine_module.load = original
    materialize_started = time.perf_counter()
    leaves = 0
    def materialize(name, value):
        nonlocal leaves
        try:
            mx.eval(value)
        except Exception as exc:  # name the tensor whose page-in outlived the watchdog
            raise RuntimeError(f"materialize {name} shape={value.shape}: {exc}") from exc
        leaves += 1
        if leaves % 100 == 0:
            print(json.dumps({"materialized": leaves, "elapsed_s": time.perf_counter() - started}), flush=True)

    for name, value in _leaves(engine.model.parameters()):
        materialize(name, value)
    for name, value in _leaves(engine.draft.w):
        materialize("draft." + name, value)
    materialize("draft.depth", engine.draft.depth)
    mx.synchronize()
    return engine, {"mode": "lazy+per-leaf", "embedding": embedding, "leaves": leaves,
                    "load_s": materialize_started - started,
                    "materialize_s": time.perf_counter() - materialize_started,
                    "total_load_s": time.perf_counter() - started}



def run_process(args):
    from enginetailor.models.qwen35_dlite import contract
    import mlx.core as mx

    model = Path(args.model).expanduser().resolve(strict=True)
    draft = Path(args.draft).expanduser().resolve(strict=True)
    started = time.time()
    identity = contract.model_identity(model, draft, full=True)
    data, workload_sha = contract.workload()
    by_id = {case["id"]: case for case in data["cases"]}
    selected = [by_id[case_id] for case_id in CASES]
    engine, load = load_engine(model, draft, eager=args.eager_load)
    state, restore = install(engine)
    cases = []
    try:
        for case in selected:
            call_start, forward_start = len(state["calls"]), len(state["forwards"])
            begin = time.perf_counter()
            generated = engine.generate(case["prompt_token_ids"], NEW_TOKENS, contract.EOS)
            mx.synchronize()
            cases.append({"id": case["id"], "prompt_tokens": len(case["prompt_token_ids"]),
                          "weight": case["weight"], "timing": case["timing"],
                          "generated_tokens": len(generated["token_ids"]),
                          "stats": generated["stats"], "wall_s": time.perf_counter() - begin,
                          "call_range": [call_start, len(state["calls"])],
                          "forward_range": [forward_start, len(state["forwards"])]})
            print(json.dumps({"case": case["id"], "rounds": generated["stats"]["rounds"],
                              "calls": len(state["calls"]) - call_start}), flush=True)
        peak = mx.get_peak_memory()
    finally:
        restore()
    receipt = {"schema": "enginetailor.dlite_decode_m.process.v1", "commit": _git_head(),
               "started_unix": started, "pid": os.getpid(), "python": sys.executable,
               "identity": identity, "workload_sha256": workload_sha,
               "cases": cases, "calls": state["calls"], "forwards": state["forwards"],
               "peak_memory_mb": peak / 2 ** 20, "load": load,
               "elapsed_s": time.time() - started}
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, sort_keys=True) + "\n")
    summary = summarize(state["calls"], state["forwards"], cases)
    print(json.dumps({"verdict": summary["verdict"], "trigger": summary["trigger"]}, indent=1))
    return 0


# ---------------------------------------------------------------------------
# Window driver (runs inside one outer lock_run; never takes a lock itself)
# ---------------------------------------------------------------------------

def _git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def run_window(args):
    from enginetailor.models.qwen35_dlite import window

    archive = Path(args.archive).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    before = window.host_facts()
    preflight = window.preflight(archive, disk_gb=PREFLIGHT_DISK_GB, swap_mb=PREFLIGHT_SWAP_MB,
                                 max_load=PREFLIGHT_MAX_LOAD)
    driver = {"schema": "enginetailor.dlite_decode_m.window.v1", "commit": _git_head(),
              "started_unix": time.time(), "python": sys.executable, "plan": plan(),
              "preflight": preflight, "host_before": before}
    if not preflight["ok"]:
        driver["outcome"] = "PREFLIGHT_FAIL"
        (archive / "window.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        print(json.dumps(preflight, indent=1, sort_keys=True))
        return 3
    if time.monotonic() - started > WINDOW_BUDGET_S - PROCESS_TIMEOUT_S:
        driver["outcome"] = "WINDOW_BUDGET"
        (archive / "window.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
        return 4
    env = {**os.environ, "PYTHONPATH": str(ROOT), "PYTHONNOUSERSITE": "1"}
    receipt_path = archive / "process.json"
    command = [sys.executable, str(Path(__file__).resolve()), "--process",
               "--model", str(args.model), "--draft", str(args.draft), "--out", str(receipt_path)]
    limits = window.Limits(timeout_s=PROCESS_TIMEOUT_S, rss_cap_mb=RSS_CAP_MB,
                           swap_used_cap_mb=WINDOW_SWAP_USED_MB,
                           swap_growth_cap_mb=WINDOW_SWAP_GROWTH_MB,
                           heartbeat_s=HEARTBEAT_S)
    guard = window.run_guarded(command, cwd=ROOT, env=env, label="decode-m",
                               log_dir=archive / "guard", limits=limits)
    driver["guard"] = guard
    driver["host_after"] = window.host_facts()
    receipt = json.loads(receipt_path.read_text()) if receipt_path.exists() else None
    driver["receipt"] = receipt_path.name if receipt else None
    driver["outcome"] = "DONE" if guard["returncode"] == 0 and receipt else "PROCESS_FAIL"
    (archive / "window.json").write_text(json.dumps(driver, indent=1, sort_keys=True) + "\n")
    if receipt is not None:
        summary = summarize(receipt["calls"], receipt["forwards"], receipt["cases"])
        summary["guard"] = {key: guard.get(key) for key in
                            ("returncode", "timed_out", "aborted_reason", "elapsed_s",
                             "max_sample_rss_mb", "swap_growth_mb", "thermal_max", "group_gone")}
        summary["host_before"], summary["host_after"] = before, driver["host_after"]
        (archive / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"outcome": driver["outcome"], "verdict": summary["verdict"],
                          "trigger": summary["trigger"], "guard": summary["guard"]}, indent=1))
    else:
        print(json.dumps({"outcome": driver["outcome"], "guard": driver["guard"]}, indent=1))
    return 0 if driver["outcome"] == "DONE" else 1


def summarize_archive(archive):
    archive = Path(archive).expanduser()
    receipt = json.loads((archive / "process.json").read_text())
    summary = summarize(receipt["calls"], receipt["forwards"], receipt["cases"])
    summary["identity"] = receipt["identity"]
    summary["workload_sha256"] = receipt["workload_sha256"]
    summary["commit"] = receipt["commit"]
    summary["peak_memory_mb"] = receipt["peak_memory_mb"]
    summary["load"] = receipt.get("load")
    summary["load_s"] = receipt.get("load_s")
    summary["elapsed_s"] = receipt["elapsed_s"]
    (archive / "summary.json").write_text(json.dumps(summary, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": summary["verdict"], "trigger": summary["trigger"],
                      "phases": summary["phases"]}, indent=1, sort_keys=True))
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true")
    parser.add_argument("--window", action="store_true")
    parser.add_argument("--process", action="store_true")
    parser.add_argument("--eager-load", action="store_true",
                        help="use mlx-lm's production eager load (needs weights on fast local disk)")
    parser.add_argument("--summarize", action="store_true")
    parser.add_argument("--model", default=os.environ.get("ENGINETAILOR_MODEL_DIR", ""))
    parser.add_argument("--draft", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR", ""))
    parser.add_argument("--archive", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=1, sort_keys=True))
        return 0
    if args.summarize:
        if args.archive is None:
            parser.error("--summarize needs --archive")
        return summarize_archive(args.archive)
    if args.process:
        if not args.model or not args.draft or args.out is None:
            parser.error("--process needs --model, --draft and --out")
        return run_process(args)
    if args.window:
        if not args.model or not args.draft or args.archive is None:
            parser.error("--window needs --model, --draft and --archive")
        return run_window(args)
    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
