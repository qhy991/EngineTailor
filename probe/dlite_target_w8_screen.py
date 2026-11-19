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

Run (both Metal locks are held by the outer lock_run, never by this probe):

    python3 orchestrate/lock_run.py --lock ~/.cache/enginetailor/metal-measure.lock \\
        --lock /tmp/enginetailor-metal.lock --acquire-order argument --acquire-timeout 600 -- \\
      python -m enginetailor.models.qwen35_dlite.window --run --label w8-screen \\
        --timeout 1800 --rss-cap-mb 12288 --log-dir ARCHIVE/guard -- \\
      python3 probe/dlite_target_w8_screen.py --window \\
        --model ~/models/Qwen3.5-4B-851bf6e --draft ~/models/Qwen3.5-4B-DLite-bf98d74 \\
        --archive ARCHIVE --budget-s 1740

`--plan` prints the registered plan without importing MLX. META §4's anchor-drift
rule is a timing-validity guard; this probe makes no timing claim, so it records
the host/preflight/swap/RSS facts and does not void numerics on timing drift.
"""
from __future__ import annotations

import argparse
import json
import os
import resource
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
    preflight = window.preflight(archive, disk_gb=PREFLIGHT_DISK_GB, swap_mb=PREFLIGHT_SWAP_MB,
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


def plan():
    return {"meta": "runs/dlite-target-w8-screen-20261118/META.md",
            "arms": {"bf16": "production", "w8": {"bits": BITS, "group_size": GROUP,
                                                  "path_prefix": LAYER_PREFIX}},
            "stages": ["s1", "s1_control", "s2"],
            "thresholds": {"teacher_forced": 0.98, "per_language": True,
                           "speculative_consistency": 0.98},
            "limits": {"budget_s": BUDGET_S, "preflight_disk_gb": PREFLIGHT_DISK_GB,
                       "preflight_swap_mb": PREFLIGHT_SWAP_MB, "preflight_load1": PREFLIGHT_MAX_LOAD,
                       "rss_cap_mb": RSS_CAP_MB},
            "not_implemented": ["s3 (verify(1,8) timing; #524 method, separate window)"]}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--plan", action="store_true", help="print the registered plan; no MLX")
    parser.add_argument("--window", action="store_true", help="run inside one outer lock_run")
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
    if not args.window:
        parser.error("use --plan, or --window with --model/--draft/--archive")
    if not args.model or not args.draft or not args.archive:
        parser.error("--window requires --model, --draft and --archive")
    model, draft = Path(args.model).expanduser(), Path(args.draft).expanduser()
    if not model.is_dir() or not draft.is_dir():
        parser.error("pinned model and draft snapshots are required")
    return run_window(args)


if __name__ == "__main__":
    raise SystemExit(main())
