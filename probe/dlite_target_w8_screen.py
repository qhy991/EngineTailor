#!/usr/bin/env python3
"""dlite target w8 screen (issue #525): int8-g64 the 32 target layers' Linears in-process.

The contract is `runs/dlite-target-w8-screen-20261118/META.md`, committed and pushed
before any device run (`device_runs: 0`). This probe only answers "is a w8 candidate
worth dispatching"; it is not admission and changes no engine source.

Arms (fixed by META §1): the production bf16 Engine is built first, then every
`nn.Linear` whose path starts with `language_model.model.layers.` is quantised with
`bits=8, group_size=64`, one layer at a time (`mx.eval` + `mx.clear_cache()` after
each layer), so the bf16 copy is freed as the int8 copy appears. Embedding, tied
lm_head, draft and norms are untouched.

Stages:
  S1     `gate.teacher_forced` + `gate.score` over the registered workload/oracle,
         threshold 0.98 overall and per language (not relaxed).
  S1ctl  every predicted id shifted by `(t + 1) % VOCAB`, same transform as
         `gate_final --negative-control`; `gate.score` must reject it.
  S2     `gate_final.speculative_consistency` over the same 26 cases (only when
         S1 passes and the remaining window budget can hold it).
  S3     `probe/dlite_verify_shape_grid.py`'s v(1,8) method: four fresh processes
         (bf16/w8/w8/bf16), ctx 512 and 4096, warm 5 + timed 30, anchor start/end,
         median/IQR, per-point swapout delta; ratio w8/bf16 <= 0.80 at both ctxs.

Run (both Metal locks are held by the outer lock_run, never by this probe):

    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      python -m enginetailor.models.qwen35_dlite.window --run --label w8-screen \\
        --timeout 1800 --rss-cap-mb 12288 --log-dir ARCHIVE/guard -- \\
      python3 probe/dlite_target_w8_screen.py --window \\
        --model ~/models/Qwen3.5-4B-851bf6e --draft ~/models/Qwen3.5-4B-DLite-bf98d74 \\
        --archive ARCHIVE --budget-s 1740

    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      python3 probe/dlite_target_w8_screen.py --s3-window --reader aligned --s3-blocks 4 \\
        --model STAGED --draft DIR --archive ARCHIVE --budget-s 1680

    # #591 segment 1: load-only shim gate, no Metal lock and no timing
    python3 probe/dlite_target_w8_screen.py --s3-dry-run --reader aligned --verify-sha256 \\
        --model ~/Agent4Kernel/stage-w8-s3 --archive ARCHIVE

`--plan` prints the registered plan without importing MLX. META §4's anchor-drift
rule is a timing-validity guard; this probe makes no timing claim, so it records
the host/preflight/swap/RSS facts and does not void numerics on timing drift.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import resource
import statistics
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

ROLE = "read-only device probe; no candidate, no engine source change"
BITS, GROUP = 8, 64
LAYER_PREFIX = "language_model.model.layers."
BUDGET_S = 1740.0                     # the owner's 30 min window, minus a 60 s stop margin
PREFLIGHT_DISK_GB = 15.0
PREFLIGHT_SWAP_MB = 3000.0
PREFLIGHT_MAX_LOAD = 4.0
RSS_CAP_MB = 12 * 1024.0
S2_ESTIMATE_S = 960.0                 # gate receipt: speculative consistency 1039.5 s (bf16); w8 should be faster
S3_CTXS = (512, 4096)                 # META §2 S3
S3_SCHEDULE = ("bf16", "w8", "w8", "bf16")
S3_BLOCKS = 1                         # one A/B/B/A block = the registered 2 processes/arm
S3_THRESHOLD = 0.80                   # w8/bf16 v(1,8) pass line, both ctxs
S3_PROCESS_TIMEOUT_S = 900.0
S3_DRY_TIMEOUT_S = 900.0
S3_MIN_REMAINING_S = 300.0
S3_CACHE_DELTA_MAX_GIB = 0.05         # aligned shim must add no shard page cache
S3_SWAP_DELTA_MAX_MB = 128.0          # #589 aligned arm was 0 MB
# The aggregate parameter sum is a diagnostic only: #589 measured it on the
# default stream, while a zero-device dry run sums on the CPU stream, whose bf16
# reduction differs by ~1e-5 relative for the same array (see META §2).
QUIET_LOAD1 = 2.0                     # quiet-host preflight: S3 was voided at load1 2.35
QUIET_TOP_CPU = 15.0                  # top non-self process recent CPU, percent
QUIET_FORBIDDEN = ("apxinf", "powermetrics", "ANECompiler", "ane-weave", "ef3_",
                   "mt-m4-bin", "gate_final", "bench", "mlx")
SELF_MARKERS = ("dlite_target_w8_screen.py", "orchestrate/lock_run.py")
HERE = Path(__file__).resolve()


def is_selected(path, module):
    """The META §1 predicate: a Linear under one of the 32 target layers, nothing else."""
    from mlx import nn
    return isinstance(module, nn.Linear) and path.startswith(LAYER_PREFIX)


def shift_predictions(predictions, vocab):
    """Same transform as `gate_final --negative-control`."""
    return {k: [(t + 1) % vocab for t in v] for k, v in predictions.items()}


def peak_rss_mb():
    value = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return value / (1024.0 * 1024.0) if sys.platform == "darwin" else value / 1024.0


def git_head():
    return subprocess.run(["git", "-C", str(ROOT), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()


def _leaf_linears(layer, nn):
    return [(p, m) for p, m in layer.named_modules() if isinstance(m, nn.Linear)]


def quantize_target(model, log=print):
    """Quantise every Linear in the 32 decoder layers, one layer at a time."""
    from mlx import nn
    import mlx.core as mx

    layers = model.language_model.model.layers
    modules = 0
    before_bytes = 0
    for index, layer in enumerate(layers):
        linears = _leaf_linears(layer, nn)
        modules += len(linears)
        for _, module in linears:
            bias = getattr(module, "bias", None)
            before_bytes += module.weight.nbytes + (bias.nbytes if bias is not None else 0)
        nn.quantize(layer, group_size=GROUP, bits=BITS)
        mx.eval(layer.parameters())
        mx.clear_cache()
        if index % 8 == 7:
            log(f"quantised layers through {index} ({modules} Linears)")

    after_bytes = quantized = 0
    for layer in layers:
        for _, module in layer.named_modules():
            if isinstance(module, nn.QuantizedLinear):
                quantized += 1
                after_bytes += module.weight.nbytes + module.scales.nbytes + module.biases.nbytes
                bias = getattr(module, "bias", None)
                if bias is not None:
                    after_bytes += bias.nbytes
    if quantized != modules:
        raise RuntimeError(f"quantised {quantized} of {modules} selected Linears")
    return {"bits": BITS, "group_size": GROUP, "selected_linears": modules,
            "quantized_linears": quantized, "bf16_bytes": before_bytes,
            "quantized_bytes": after_bytes,
            "bytes_ratio": after_bytes / before_bytes}


def _save(archive, receipt):
    path = archive / "receipt.json"
    path.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return path


def run_window(args):
    from enginetailor.models.qwen35_dlite import contract, gate, window
    import mlx.core as mx

    archive = Path(args.archive).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    receipt = {"schema": "enginetailor.dlite_target_w8_screen.v1",
               "meta": "runs/dlite-target-w8-screen-20261118/META.md",
               "role": ROLE, "commit": git_head(), "python": sys.executable,
               "host": {"uname": " ".join(os.uname()), "cpu_count": os.cpu_count()},
               "stages": {}}
    preflight = window.preflight(archive, disk_gb=args.preflight_disk_gb, swap_mb=PREFLIGHT_SWAP_MB,
                                 max_load=PREFLIGHT_MAX_LOAD)
    receipt["preflight"] = preflight
    receipt["versions"] = {"mlx": mx.__version__}
    try:
        import mlx_lm
        receipt["versions"]["mlx_lm"] = getattr(mlx_lm, "__version__", "unknown")
    except Exception:
        pass
    _save(archive, receipt)
    if not preflight["ok"]:
        receipt["outcome"] = "PREFLIGHT_FAIL"
        _save(archive, receipt)
        print(json.dumps(preflight, indent=1))
        return 3

    if args.identity:
        t0 = time.monotonic()
        receipt["identity"] = contract.model_identity(args.model, args.draft, full=bool(args.full_hash))
        receipt["stages"]["identity_s"] = time.monotonic() - t0
        _save(archive, receipt)

    data, workload_sha = contract.workload()
    oracle = json.loads((contract.TARGET_DIR / "reference/oracle.json").read_text())["cases"]
    receipt["bind"] = {"workload_sha256": workload_sha,
                       "oracle_sha256": contract.sha256(contract.TARGET_DIR / "reference/oracle.json")}

    from enginetailor.models.qwen35_dlite.engine import Engine

    swap0 = window.swapouts()
    t0 = time.monotonic()
    # The pinned snapshot is symlinked onto the T7 exFAT volume (~39 MB/s). #524 measured
    # that mlx_lm.load's mx.eval(model.parameters()) hits a Metal command-buffer timeout
    # when the GPU stream waits on that I/O; the same read/sanitize on the CPU stream
    # loads in ~216 s without a command buffer (runs/dlite-verify-shape-grid-20261118
    # §4). The weights land in unified memory; the forward below uses the GPU stream.
    with mx.stream(mx.cpu):
        engine = Engine(args.model, args.draft)
    receipt["stages"]["build_s"] = time.monotonic() - t0
    receipt["stages"]["build_note"] = "Engine built under mx.stream(mx.cpu) per #524 §4"
    receipt["stages"]["build_swapouts_delta"] = window.swapouts() - swap0
    receipt["stages"]["build_peak_rss_mb"] = peak_rss_mb()
    _save(archive, receipt)

    t0 = time.monotonic()
    receipt["quantization"] = quantize_target(engine.model, log=lambda s: print(s, flush=True))
    receipt["stages"]["quantize_s"] = time.monotonic() - t0
    receipt["stages"]["quantize_swapouts_delta"] = window.swapouts() - swap0
    receipt["stages"]["quantize_peak_rss_mb"] = peak_rss_mb()
    receipt["stages"]["quantize_mx_peak_mb"] = mx.get_peak_memory() / (1024.0 * 1024.0)
    _save(archive, receipt)

    # S1: registered numerical rule, unchanged.
    swap1 = window.swapouts()
    t0 = time.monotonic()
    predictions = gate.teacher_forced(engine, data["cases"], oracle)
    numeric = gate.score(oracle, predictions)
    receipt["s1"] = {"numeric": numeric, "seconds": time.monotonic() - t0,
                     "swapouts_delta": window.swapouts() - swap1,
                     "peak_rss_mb": peak_rss_mb(), "mx_peak_mb": mx.get_peak_memory() / (1024.0 * 1024.0)}
    _save(archive, receipt)
    print(json.dumps({k: numeric[k] for k in ("passed", "agreement", "matched", "total",
                                              "languages")}, sort_keys=True), flush=True)

    # S1 control: the score path must reject shifted predictions.
    shifted = shift_predictions(predictions, contract.VOCAB)
    control = gate.score(oracle, shifted)
    receipt["s1_control"] = {"shift": "(t + 1) % VOCAB", "score_passed": control["passed"],
                             "matched": control["matched"], "total": control["total"],
                             "control_pass": not control["passed"]}
    _save(archive, receipt)

    if not receipt["s1_control"]["control_pass"]:
        receipt["outcome"] = "S1_CONTROL_FAIL"
        _save(archive, receipt)
        return 2
    if not numeric["passed"]:
        receipt["outcome"] = "S1_FAIL_STOP"
        receipt["decisions"] = {"s1": "FAIL", "s2": "NOT_RUN (S1 precondition)", "s3": "NOT_RUN"}
        _save(archive, receipt)
        print("S1 FAIL: STOP per META §3", flush=True)
        return 2

    elapsed = time.monotonic() - started
    remaining = (args.budget_s or BUDGET_S) - elapsed
    if args.stages and "s2" not in args.stages.split(","):
        receipt["outcome"] = "S1_PASS_S2_SKIPPED"
        receipt["decisions"] = {"s1": "PASS", "s2": "SKIPPED (not requested)", "s3": "NOT_RUN"}
        _save(archive, receipt)
        return 0
    if remaining < S2_ESTIMATE_S:
        receipt["outcome"] = "S1_PASS_S2_SKIPPED"
        receipt["decisions"] = {"s1": "PASS",
                                "s2": f"SKIPPED (remaining {remaining:.0f}s < {S2_ESTIMATE_S:.0f}s)",
                                "s3": "NOT_RUN"}
        _save(archive, receipt)
        print("S1 PASS; S2 skipped for budget", flush=True)
        return 0

    from enginetailor.models.qwen35_dlite import gate_final

    swap2 = window.swapouts()
    t0 = time.monotonic()
    consistency = gate_final.speculative_consistency(engine, data["cases"])
    weights = {c["id"]: c["weight"] for c in data["cases"]}
    weighted_accept = sum(weights[r["id"]] * r["mean_accept"] for r in consistency["cases"]
                          if weights[r["id"]] > 0)
    receipt["s2"] = {"consistency": consistency, "weighted_mean_accept": weighted_accept,
                     "bf16_weighted_mean_accept": 3.4638,
                     "seconds": time.monotonic() - t0,
                     "swapouts_delta": window.swapouts() - swap2,
                     "peak_rss_mb": peak_rss_mb(), "mx_peak_mb": mx.get_peak_memory() / (1024.0 * 1024.0)}
    _save(archive, receipt)
    receipt["outcome"] = "S1_S2_PASS_S3_PENDING" if consistency["passed"] else "S2_FAIL_STOP"
    receipt["decisions"] = {"s1": "PASS", "s2": "PASS" if consistency["passed"] else "FAIL",
                            "s3": "NOT_RUN"}
    _save(archive, receipt)
    return 0 if consistency["passed"] else 2


# ---------------------------------------------------------------------------
# S3: verify(1,8) timing, reusing the #524 probe's method (same anchors, WARM/TIMED)
# ---------------------------------------------------------------------------

def _median_iqr(values):
    median = statistics.median(values)
    q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
    return median, q3 - q1


def run_s3_process(args):
    """One fresh arm process: load target, optionally quantize, time v(1,8) at both ctxs.

    B=1 only: build the verify cache for one sequence, then 5 warm + 30 timed reps of the
    production `Target.forward([ctx:ctx+8])`, median, and an anchor series before/after.
    The #524 method's timing is kept; its batch-cache/refs setup is not needed by S3 and
    was what pushed the 16 GB host into swap on the staged model.
    """
    from enginetailor.models.qwen35_dlite import contract, window
    from enginetailor.models.qwen35_dlite.engine import Target, _GdnTaps, _restore, _snapshot
    import mlx.core as mx
    from mlx_lm import load

    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    reader = getattr(args, "reader", "stock")
    receipt = {"schema": "enginetailor.dlite_target_w8_screen.s3.process.v1",
               "arm": args.arm, "reader": reader, "commit": git_head(), "python": sys.executable,
               "mlx": mx.__version__}
    started = time.monotonic()
    # Same CPU-stream load as #524 §4 (T7 exFAT + Metal command-buffer timeout).
    # The page-aligned F_NOCACHE shim is applied at this call layer only; the
    # library's mx.load is untouched (#589).
    from probe.nocache_reader import patch_mx_load
    with mx.stream(mx.cpu), patch_mx_load(mx, reader == "aligned") as shim:
        model, _ = load(str(Path(args.model).expanduser()))
        mx.eval(model.parameters())
    receipt["load_s"] = time.monotonic() - started
    receipt["reader_calls"] = shim.calls
    if args.arm == "w8":
        receipt["quantization"] = quantize_target(model, log=lambda s: print(s, flush=True))
    ids = json.loads((Path(args.draft).expanduser() / "config.json").read_text())["dlite_config"]["target_layer_ids"]
    data, workload_sha = contract.workload()
    receipt["workload_sha256"] = workload_sha
    target = Target(model, ids)
    taps = _GdnTaps(target.layers)
    rows = []
    for ctx in S3_CTXS:
        eligible = sorted((c for c in data["cases"] if len(c["prompt_token_ids"]) >= ctx + 32),
                          key=lambda c: c["id"])
        if not eligible:
            raise ValueError(f"ctx {ctx}: no case holds ctx + 32 tokens")
        case, prompt = eligible[0], eligible[0]["prompt_token_ids"]
        cache = target.make_cache()
        target.prefill(mx.array(prompt[:ctx], dtype=mx.int32), cache, capture=False)
        mx.eval([x for c in cache for x in c.state if isinstance(x, mx.array)])
        snap = _snapshot(cache)
        toks = mx.array(prompt[ctx:ctx + 8], dtype=mx.int32)
        mx.eval(toks)

        def series(reps):
            values = []
            for _ in range(reps):
                mx.synchronize()
                t0 = time.perf_counter()
                logits, chs = target.forward(toks, cache, capture=True)
                mx.eval(mx.argmax(logits, axis=-1), chs)
                mx.synchronize()
                values.append((time.perf_counter() - t0) * 1e3)
                _restore(cache, snap, 8)
            return values

        anchor_start = series(5)
        before = window.swapouts()
        point = series(35)[5:]
        after = window.swapouts()
        anchor_end = series(5)
        median, iqr = _median_iqr(point)
        start_median, _ = _median_iqr(anchor_start)
        end_median, _ = _median_iqr(anchor_end)
        rows.append({"ctx": ctx, "case": case["id"], "median_ms": median, "iqr_ms": iqr,
                     "anchor_start_ms": start_median, "anchor_end_ms": end_median,
                     "anchor_drift": abs(end_median - start_median) / start_median,
                     "swapouts_delta": None if None in (before, after) else after - before,
                     "series_ms": point})
        del cache
        mx.clear_cache()
        print(json.dumps({"ctx": ctx, "case": case["id"], "median_ms": round(median, 3)}), flush=True)
    receipt["ctxs"] = rows
    receipt["peak_rss_mb"] = peak_rss_mb()
    receipt["mx_peak_mb"] = mx.get_peak_memory() / (1024.0 * 1024.0)
    receipt["elapsed_s"] = time.monotonic() - started
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    return 0


def run_s3_dry_process(args):
    """One fresh load-only process: staged weights, peak RSS, cache delta; no timing.

    This is the #591 segment-1 gate before any device window. `--reader aligned`
    routes every `mx.load(path)` of the staged target through the page-aligned
    F_NOCACHE reader; `--reader stock` is the comparison arm. No token is
    generated and no Metal lock is taken (load and checksum run on the CPU stream).
    """
    from enginetailor.models.qwen35_dlite import contract
    from probe.nocache_reader import resident_gib, sha256_aligned, swap_mb, vm_stat

    stage = Path(args.model).expanduser().resolve()
    names = tuple(contract.MODEL_FILES)
    missing = [n for n in names if not (stage / n).is_file()]
    if missing:
        raise SystemExit(f"missing staged files under {stage}: {missing}")
    before = {"residency_gib": {n: resident_gib([stage / n]) for n in names},
              "vm": vm_stat(), "swap_mb": swap_mb()}
    before["cache_gib"] = round(sum(before["residency_gib"].values()), 4)

    hashes = None
    if args.verify_sha256:
        t0 = time.monotonic()
        got = {n: sha256_aligned(stage / n) for n in names}
        hashes = {"seconds": round(time.monotonic() - t0, 3),
                  "ok": got == dict(contract.MODEL_FILES),
                  "sha256": got}

    import mlx.core as mx
    from mlx_lm import load
    from probe.nocache_reader import patch_mx_load

    reader = args.reader
    started = time.monotonic()
    with mx.stream(mx.cpu), patch_mx_load(mx, reader == "aligned") as shim:
        model, _ = load(str(stage))
        mx.eval(model.parameters())
    elapsed = time.monotonic() - started
    mx_peak = mx.get_peak_memory()
    with mx.stream(mx.cpu):
        from mlx.utils import tree_flatten
        flat = tree_flatten(model.parameters())
        sums = [float(mx.sum(v).item()) for _, v in flat]

    after = {"residency_gib": {n: resident_gib([stage / n]) for n in names},
             "vm": vm_stat(), "swap_mb": swap_mb()}
    after["cache_gib"] = round(sum(after["residency_gib"].values()), 4)
    swap_delta = (None if before["swap_mb"] is None or after["swap_mb"] is None
                  else round(after["swap_mb"] - before["swap_mb"], 1))
    receipt = {
        "schema": "enginetailor.dlite_target_w8_screen.s3.dry.process.v1",
        "commit": git_head(), "python": sys.executable, "mlx": mx.__version__,
        "stage": str(stage), "reader": reader, "reader_calls": shim.calls,
        "load_s": round(elapsed, 3), "tensors": len(flat),
        "checksum_all": round(sum(sums), 4),
        "checksum_first8": round(sum(sums[:8]), 6),
        "peak_rss_mb": round(peak_rss_mb(), 1),
        "rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / (1024.0 * 1024.0), 1),
        "mx_peak_mb": round(mx_peak / (1024.0 * 1024.0), 1),
        "cache_before_gib": before["cache_gib"], "cache_after_gib": after["cache_gib"],
        "cache_delta_gib": round(after["cache_gib"] - before["cache_gib"], 4),
        "residency_before_gib": before["residency_gib"],
        "residency_after_gib": after["residency_gib"],
        "swap_before_mb": before["swap_mb"], "swap_after_mb": after["swap_mb"],
        "swap_delta_mb": swap_delta,
        "vm_before": before["vm"], "vm_after": after["vm"],
        "hashes": hashes,
    }
    out = Path(args.out).expanduser()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print("PROBE " + json.dumps({k: receipt[k] for k in
                                 ("reader", "reader_calls", "load_s", "peak_rss_mb",
                                  "cache_delta_gib", "swap_delta_mb", "checksum_all")},
                                sort_keys=True), flush=True)
    return 0


def _dry_verdict(record, guard, reader):
    """Why the load-only dry run may or may not unlock the S3 device window."""
    reasons = []
    if guard.get("aborted_reason") or guard.get("returncode") != 0:
        reasons.append(f"guard: {guard.get('aborted_reason') or 'returncode ' + str(guard.get('returncode'))}")
    if not record:
        return False, reasons + ["no receipt"]
    if record.get("reader") != reader:
        reasons.append(f"reader {record.get('reader')} != {reader}")
    if reader == "aligned" and record.get("reader_calls", 0) < 2:
        reasons.append(f"aligned shim intercepted {record.get('reader_calls', 0)} loads, expected 2 shards")
    delta = record.get("cache_delta_gib")
    if delta is None or delta > S3_CACHE_DELTA_MAX_GIB:
        reasons.append(f"cache delta {delta} GiB > {S3_CACHE_DELTA_MAX_GIB} GiB")
    if record.get("peak_rss_mb", 0) > RSS_CAP_MB:
        reasons.append(f"peak RSS {record.get('peak_rss_mb')} MB > {RSS_CAP_MB:.0f} MB cap")
    swap_delta = record.get("swap_delta_mb")
    if swap_delta is not None and swap_delta > S3_SWAP_DELTA_MAX_MB:
        reasons.append(f"swap delta {swap_delta} MB > {S3_SWAP_DELTA_MAX_MB} MB")
    hashes = record.get("hashes")
    if reader == "aligned" and not hashes:
        reasons.append("six-file sha256 not verified (pass --verify-sha256)")
    elif hashes is not None and not hashes.get("ok"):
        reasons.append("shim-read sha256 differs from contract.MODEL_FILES")
    return not reasons, reasons


def run_s3_dry_run(args):
    """Run one load-only child under the window guard; no timing, no device window."""
    from enginetailor.models.qwen35_dlite import window

    archive = Path(args.archive).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    model = str(Path(args.model).expanduser().resolve())
    receipt = {"schema": "enginetailor.dlite_target_w8_screen.s3.dry.v1",
               "meta": "runs/shim-s3-20261120/META.md",
               "commit": git_head(), "reader": args.reader, "stage": model,
               "thresholds": {"cache_delta_gib": S3_CACHE_DELTA_MAX_GIB,
                              "swap_delta_mb": S3_SWAP_DELTA_MAX_MB,
                              "rss_cap_mb": RSS_CAP_MB,
                              "reader_calls": 2,
                              "six_file_sha256": True}}
    preflight = window.preflight(archive, disk_gb=args.preflight_disk_gb, swap_mb=PREFLIGHT_SWAP_MB,
                                 max_load=PREFLIGHT_MAX_LOAD)
    receipt["preflight"] = preflight
    out = archive / "s3-dry-process.json"
    cmd = [sys.executable, str(HERE), "--s3-dry-process", "--model", model,
           "--out", str(out), "--reader", args.reader]
    if args.verify_sha256:
        cmd.append("--verify-sha256")
    guard = window.run_guarded(cmd, cwd=ROOT, env={**os.environ, "PYTHONPATH": str(ROOT)},
                               label="s3-dry", log_dir=archive / "guard",
                               limits=window.Limits(timeout_s=args.dry_timeout, rss_cap_mb=RSS_CAP_MB),
                               phase="load")
    record = json.loads(out.read_text()) if out.exists() else None
    ok, reasons = _dry_verdict(record, guard, args.reader)
    receipt.update({"guard": guard, "process": record, "verdict": "PASS" if ok else "FAIL",
                    "reasons": reasons})
    (archive / "s3-dry-run.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps({"verdict": receipt["verdict"], "reasons": reasons,
                      "process": None if record is None else
                      {k: record.get(k) for k in ("reader", "reader_calls", "load_s",
                                                  "peak_rss_mb", "cache_delta_gib",
                                                  "swap_delta_mb", "checksum_all")}},
                     indent=1, sort_keys=True), flush=True)
    if ok:
        return 0
    return 3 if guard.get("aborted_reason") else 4


def _s3_void_reasons(entry):
    guard = entry["guard"]
    if guard.get("aborted_reason") or guard.get("returncode") != 0:
        return [f"guard: {guard.get('aborted_reason') or 'returncode ' + str(guard.get('returncode'))}"]
    receipt = entry.get("receipt")
    if not receipt:
        return ["no receipt"]
    reasons = []
    for row in receipt["ctxs"]:
        if row["anchor_drift"] > 0.03:
            reasons.append(f"ctx{row['ctx']} anchor drift {row['anchor_drift']:.4f}")
        if row["swapouts_delta"] not in (0, None):
            reasons.append(f"ctx{row['ctx']} swapouts delta {row['swapouts_delta']}")
    return reasons


def _ps_rows():
    """(pid, recent_cpu_percent, args) for every process; macOS ps gives a recent decay."""
    out = subprocess.run(["ps", "-axo", "pid=,pcpu=,args="], capture_output=True, text=True).stdout
    rows = []
    for line in out.splitlines():
        parts = line.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            rows.append((int(parts[0]), float(parts[1]), parts[2]))
        except ValueError:
            continue
    return rows


def quiet_reasons(facts, rows, free_gb, *, load1_max=QUIET_LOAD1, top_cpu_max=QUIET_TOP_CPU,
                   disk_max=PREFLIGHT_DISK_GB):
    """Why this host must not start the S3 window; empty list means quiet enough."""
    reasons = []
    if facts.get("thermal"):
        reasons.append(f"thermal pressure {facts['thermal']} > 0")
    if facts.get("load1") is not None and facts["load1"] > load1_max:
        reasons.append(f"load1 {facts['load1']:.2f} > {load1_max:.2f}")
    if facts.get("swap_used_mb") is not None and facts["swap_used_mb"] > PREFLIGHT_SWAP_MB:
        reasons.append(f"swap used {facts['swap_used_mb']:.0f} MB > {PREFLIGHT_SWAP_MB:.0f} MB")
    if free_gb is not None and free_gb < disk_max:
        reasons.append(f"free disk {free_gb:.1f} GiB < {disk_max:.1f} GiB")
    others = [(pid, cpu, cmd) for pid, cpu, cmd in rows
              if not any(marker in cmd for marker in SELF_MARKERS)]
    if others:
        pid, cpu, cmd = max(others, key=lambda row: row[1])
        if cpu > top_cpu_max:
            reasons.append(f"top process CPU {cpu:.1f}% > {top_cpu_max:.1f}%: {cmd[:80]}")
    for pattern in QUIET_FORBIDDEN:
        # ANECompilerService is a resident system XPC service once ANE has been used;
        # only an actively compiling instance competes with a measurement.
        floor = 1.0 if pattern == "ANECompiler" else 0.0
        hit = next(((pid, cpu, cmd) for pid, cpu, cmd in others
                    if pattern in cmd and cpu > floor), None)
        if hit:
            reasons.append(f"forbidden lane '{pattern}' pid {hit[0]} CPU {hit[1]:.1f}%: {hit[2][:80]}")
    return reasons


def host_quiet(args, preflight):
    facts = preflight.get("facts") or {}
    rows = _ps_rows()
    reasons = quiet_reasons(facts, rows, preflight.get("disk_free_gb"),
                            load1_max=args.quiet_load1, top_cpu_max=args.quiet_top_cpu,
                            disk_max=args.preflight_disk_gb)
    top = None
    for pid, cpu, cmd in rows:
        if any(marker in cmd for marker in SELF_MARKERS):
            continue
        if top is None or cpu > top[1]:
            top = (pid, cpu, cmd)
    return {"ok": not reasons, "reasons": reasons, "facts": facts,
            "disk_free_gb": preflight.get("disk_free_gb"), "top": top,
            "thresholds": {"load1": args.quiet_load1, "top_cpu": args.quiet_top_cpu,
                           "disk_gb": PREFLIGHT_DISK_GB}}


def _mean_cv(values):
    mean = statistics.mean(values)
    cv = statistics.stdev(values) / mean if len(values) > 1 and mean else None
    return mean, cv


def _s3_block_stats(arms, processes_per_arm):
    """Ratio plus its design resolution from same-arm process CV (#574 R95)."""
    bf16, w8 = arms["bf16"], arms["w8"]
    if len(bf16) != processes_per_arm or len(w8) != processes_per_arm:
        return {"missing": {"bf16": len(bf16), "w8": len(w8)}}
    bf16_ms, bf16_cv = _mean_cv(bf16)
    w8_ms, w8_cv = _mean_cv(w8)
    ratio = w8_ms / bf16_ms
    r95 = (1.96 * math.sqrt(bf16_cv ** 2 / len(bf16) + w8_cv ** 2 / len(w8))
           if bf16_cv is not None and w8_cv is not None else None)
    half = None if r95 is None else ratio * r95
    low = None if half is None else ratio - half
    high = None if half is None else ratio + half
    return {"bf16_ms": bf16_ms, "w8_ms": w8_ms, "ratio": ratio,
            "bf16_cv": bf16_cv, "w8_cv": w8_cv, "r95": r95,
            "ci95": [low, high], "margin": S3_THRESHOLD - ratio,
            "pass": ratio <= S3_THRESHOLD,
            "decided": half is not None and (high < S3_THRESHOLD or low > S3_THRESHOLD),
            "aa_usable": bf16_cv is not None and bf16_cv <= 0.02}


def run_s3_window(args):
    """K A/B/B/A blocks of fresh processes under one outer lock_run; ratio per ctx."""
    from enginetailor.models.qwen35_dlite import window

    blocks = max(1, int(args.s3_blocks))
    schedule = tuple(S3_SCHEDULE) * blocks
    per_arm = 2 * blocks
    archive = Path(args.archive).expanduser()
    archive.mkdir(parents=True, exist_ok=True)
    receipt = {"schema": "enginetailor.dlite_target_w8_screen.s3.window.v1",
               "meta": "runs/shim-s3-20261120/META.md",
               "commit": git_head(), "schedule": list(schedule), "blocks": blocks,
               "processes_per_arm": per_arm, "reader": args.reader,
               "ctxs": list(S3_CTXS), "threshold": S3_THRESHOLD}
    preflight = window.preflight(archive, disk_gb=args.preflight_disk_gb, swap_mb=PREFLIGHT_SWAP_MB,
                                 max_load=PREFLIGHT_MAX_LOAD)
    receipt["preflight"] = preflight
    quiet = host_quiet(args, preflight)
    receipt["host_quiet"] = quiet
    if not quiet["ok"]:
        receipt["decision"] = "BLOCKED_ON_HOST_QUIET"
        (archive / "s3.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
        print(json.dumps({"decision": receipt["decision"], "reasons": quiet["reasons"]}, indent=1))
        return 3
    limits = window.Limits(timeout_s=args.process_timeout, rss_cap_mb=RSS_CAP_MB)
    env = {**os.environ, "PYTHONPATH": str(ROOT)}
    started = time.monotonic()
    entries = []
    model = str(Path(args.model).expanduser().resolve())
    draft = str(Path(args.draft).expanduser().resolve())
    for index, arm in enumerate(schedule, 1):
        if args.budget_s and time.monotonic() - started > args.budget_s - S3_MIN_REMAINING_S:
            entries.append({"index": index, "arm": arm, "skipped": "window budget"})
            continue
        label = f"s3-{index}-{arm}"
        for attempt in ("", "-rerun"):
            out = archive / f"{label}{attempt}.json"
            cmd = [sys.executable, str(HERE), "--s3-process", "--arm", arm,
                   "--model", model, "--draft", draft, "--out", str(out),
                   "--reader", args.reader]
            guard = window.run_guarded(cmd, cwd=ROOT, env=env, label=label + attempt,
                                       log_dir=archive / "guard", limits=limits, phase="run")
            record = json.loads(out.read_text()) if out.exists() else None
            entry = {"index": index, "arm": arm, "label": label + attempt,
                     "guard": guard, "receipt": record}
            entry["void"] = _s3_void_reasons(entry)
            entries.append(entry)
            (archive / "s3.json").write_text(json.dumps({**receipt, "processes": entries},
                                                         indent=1, sort_keys=True) + "\n")
            print(json.dumps({"label": entry["label"], "void": entry["void"],
                              "elapsed_s": guard.get("elapsed_s")}), flush=True)
            if not entry["void"]:
                break
    by_ctx = {}
    for position, ctx in enumerate(S3_CTXS):
        arms = {"bf16": [], "w8": []}
        for entry in entries:
            if entry.get("skipped") or entry.get("void") or not entry.get("receipt"):
                continue
            arms[entry["arm"]].append(entry["receipt"]["ctxs"][position]["median_ms"])
        by_ctx[str(ctx)] = _s3_block_stats(arms, per_arm)
    complete = all("ratio" in value for value in by_ctx.values())
    registered = complete and all(value["pass"] for value in by_ctx.values())
    resolved = complete and all(value["decided"] and value["aa_usable"]
                                for value in by_ctx.values())
    if not complete:
        decision = "S3_INCOMPLETE"
    elif resolved:
        decision = "S3_PASS" if registered else "S3_FAIL"
    else:
        decision = "S3_UNDECIDED"
    receipt.update({"processes": entries, "by_ctx": by_ctx, "registered_pass": registered,
                    "resolved_at_r95": resolved, "decision": decision,
                    "elapsed_s": time.monotonic() - started})
    (archive / "s3.json").write_text(json.dumps(receipt, indent=1, sort_keys=True) + "\n")
    print(json.dumps(by_ctx, indent=1, sort_keys=True), flush=True)
    return 2 if decision == "S3_FAIL" else 0


def plan():
    return {"meta": "runs/shim-s3-20261120/META.md",
            "arms": {"bf16": "production", "w8": {"bits": BITS, "group_size": GROUP,
                                                  "path_prefix": LAYER_PREFIX}},
            "stages": ["s1", "s1_control", "s2", "s3"],
            "thresholds": {"teacher_forced": 0.98, "per_language": True,
                           "speculative_consistency": 0.98, "s3_ratio": S3_THRESHOLD},
            "s3": {"schedule": list(S3_SCHEDULE), "blocks": S3_BLOCKS,
                   "processes_per_arm": 2 * S3_BLOCKS, "ctxs": list(S3_CTXS),
                   "reader": ["stock", "aligned"],
                   "dry_run": {"gate": "load only, no timing, no Metal lock",
                               "cache_delta_gib_max": S3_CACHE_DELTA_MAX_GIB,
                               "swap_delta_mb_max": S3_SWAP_DELTA_MAX_MB,
                               "six_file_sha256": True},
                   "method": "v(1,8) B=1 only; warm 5 + timed 30, median, anchor start/end (same timing as #524)",
                   "resolution": "R95 = 1.96*sqrt(cv_bf16^2/k_bf16 + cv_w8^2/k_w8); undecided when the line is inside the CI",
                   "host_quiet": {"load1_max": QUIET_LOAD1, "top_cpu_max": QUIET_TOP_CPU,
                                  "disk_gb": PREFLIGHT_DISK_GB, "forbidden": list(QUIET_FORBIDDEN)}},
            "limits": {"budget_s": BUDGET_S, "preflight_disk_gb": PREFLIGHT_DISK_GB,
                       "preflight_swap_mb": PREFLIGHT_SWAP_MB, "preflight_load1": PREFLIGHT_MAX_LOAD,
                       "rss_cap_mb": RSS_CAP_MB}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true", help="print the registered plan; no MLX")
    parser.add_argument("--window", action="store_true", help="run S1/S2 inside one outer lock_run")
    parser.add_argument("--s3-window", action="store_true",
                        help="run the four-process v(1,8) timing inside one outer lock_run")
    parser.add_argument("--s3-process", action="store_true", help="one fresh S3 arm process")
    parser.add_argument("--s3-dry-run", action="store_true",
                        help="load-only staged-weight dry run under the window guard; no timing")
    parser.add_argument("--s3-dry-process", action="store_true", help="one load-only dry-run child")
    parser.add_argument("--s3-blocks", type=int, default=S3_BLOCKS,
                        help="A/B/B/A blocks in an S3 window; 2 processes per arm per block")
    parser.add_argument("--reader", choices=("stock", "aligned"), default="stock",
                        help="aligned routes mx.load(path) through the F_NOCACHE shim")
    parser.add_argument("--verify-sha256", action="store_true",
                        help="dry run: sha256 the six staged files through the shim")
    parser.add_argument("--dry-timeout", type=float, default=S3_DRY_TIMEOUT_S)
    parser.add_argument("--arm", choices=("bf16", "w8"))
    parser.add_argument("--out", default="")
    parser.add_argument("--process-timeout", type=float, default=S3_PROCESS_TIMEOUT_S)
    parser.add_argument("--preflight-disk-gb", type=float, default=PREFLIGHT_DISK_GB,
                        help="S3 window preflight disk floor; staged-model runs record their own value")
    parser.add_argument("--quiet-load1", type=float, default=QUIET_LOAD1)
    parser.add_argument("--quiet-top-cpu", type=float, default=QUIET_TOP_CPU)
    parser.add_argument("--model", default=os.environ.get("ENGINETAILOR_MODEL_DIR", ""))
    parser.add_argument("--draft", default=os.environ.get("ENGINETAILOR_DSPARK_DRAFT_DIR", ""))
    parser.add_argument("--archive", default="")
    parser.add_argument("--budget-s", type=float, default=BUDGET_S)
    parser.add_argument("--stages", default="s1,s1_control,s2")
    parser.add_argument("--identity", action="store_true", default=True)
    parser.add_argument("--full-hash", action="store_true")
    args = parser.parse_args(argv)
    if args.plan:
        print(json.dumps(plan(), indent=1, sort_keys=True))
        return 0
    if args.s3_dry_run:
        if not args.model or not args.archive:
            parser.error("--s3-dry-run requires --model and --archive")
        return run_s3_dry_run(args)
    if args.s3_dry_process:
        if not args.model or not args.out:
            parser.error("--s3-dry-process requires --model and --out")
        return run_s3_dry_process(args)
    if args.s3_window:
        if not args.model or not args.draft or not args.archive:
            parser.error("--s3-window requires --model, --draft and --archive")
        return run_s3_window(args)
    if args.s3_process:
        if not args.model or not args.draft or not args.out or not args.arm:
            parser.error("--s3-process requires --model, --draft, --arm and --out")
        return run_s3_process(args)
    if not args.window:
        parser.error("use --plan, --window, --s3-window, --s3-process, --s3-dry-run or --s3-dry-process")
    if not args.model or not args.draft or not args.archive:
        parser.error("--window requires --model, --draft and --archive")
    model, draft = Path(args.model).expanduser(), Path(args.draft).expanduser()
    if not model.is_dir() or not draft.is_dir():
        parser.error("pinned model and draft snapshots are required")
    return run_window(args)


if __name__ == "__main__":
    raise SystemExit(main())
