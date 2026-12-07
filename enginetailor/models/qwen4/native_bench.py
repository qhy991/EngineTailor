# SPDX-License-Identifier: Apache-2.0
"""In-process benchmark harness for the native Qwen4-35B-A3B-FP8 lane.

Measures the exact same frozen workload as ``enginetailor.models.qwen4.bench``:
e1k (1024), e4k (4096), e16k (16384), batch 1, greedy, 128 output tokens,
EOS ignored, fresh cache per visit, weights resident & warm. Reports ``suite_tpot_ms``
directly comparable to the pinned oMLX 0.8.2 baseline (13.543 ms).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import re
import statistics
import subprocess
import sys
import time
from pathlib import Path

from enginetailor.models.qwen4 import contracts, native
from enginetailor.models.qwen4.runner import agreement


def _maybe_reexec_py311() -> None:
    if sys.version_info >= (3, 11):
        try:
            import mlx.core  # noqa: F401
            return
        except ImportError:
            pass
    env_info = native.python_env()
    repo = str(Path(__file__).resolve().parents[3])
    env = dict(os.environ)
    env["PYTHONHOME"] = env_info['PYTHONHOME']
    env["PYTHONPATH"] = f"{repo}:{env_info['resources']}:{env_info['site_packages']}"
    os.execve(env_info['python'], [env_info['python'], "-m", "enginetailor.models.qwen4.native_bench", *sys.argv[1:]], env)


def run_benchmark(
    *,
    blocks: int = 3,
    cases: tuple[str, ...] | None = None,
    warmup: int = 1,
    pipelined: bool | None = None,
    out_path: Path | None = None,
) -> dict:
    capture = contracts.load_capture()
    windows = contracts.build_windows(capture)
    if cases:
        windows = [w for w in windows if w['id'] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    t_load0 = time.perf_counter()
    lm, tokenizer, config = native.load(model_dir)
    load_s = time.perf_counter() - t_load0

    tokenized = {}
    for w in windows:
        ids = native.prompt_ids(tokenizer, config, native.build_messages(str(w["text"])))
        assert len(ids) == int(w['tokens']), f"{w['id']} len {len(ids)} != {w['tokens']}"
        tokenized[w['id']] = ids

    # Warmup on shortest window so Metal pipelines & caches are warm.
    first_id = windows[0]["id"]
    for _ in range(warmup):
        native.generate(lm, tokenizer, tokenized[first_id], 16, pipelined=pipelined)

    block_records = []
    per_case_tpots: dict[str, list[float]] = {w['id']: [] for w in windows}
    per_case_ttfts: dict[str, list[float]] = {w['id']: [] for w in windows}
    per_case_top1: dict[str, list[float]] = {w['id']: [] for w in windows}
    max_peak_gb = 0.0

    for b in range(blocks):
        b_cases = {}
        for w in windows:
            wid = w['id']
            gen = native.generate(lm, tokenizer, tokenized[wid], contracts.MAX_TOKENS, pipelined=pipelined)
            ref = capture["windows"][wid]["reference"]
            ag = agreement(ref, gen.pieces)
            top1 = 100.0 * ag["matches"] / ag["positions"]
            per_case_tpots[wid].append(gen.tpot_ms)
            per_case_ttfts[wid].append(gen.ttft_s)
            per_case_top1[wid].append(top1)
            max_peak_gb = max(max_peak_gb, gen.peak_memory_gb)
            b_cases[wid] = {
                "tpot_ms": round(gen.tpot_ms, 4),
                "ttft_s": round(gen.ttft_s, 4),
                "decode_s": round(gen.decode_s, 4),
                "top1_percent": round(top1, 3),
                "peak_memory_gb": round(gen.peak_memory_gb, 2),
            }
        # Match bench.py definition: suite_tpot_ms = mean of the 3 case TPOTs per block,
        # then median across blocks.
        block_suite = statistics.mean(b_cases[w['id']]["tpot_ms"] for w in windows)
        block_records.append({"block": b, "suite_tpot_ms": round(block_suite, 4), "cases": b_cases})
        print(
            f"[block {b+1}/{blocks}] suite_tpot_ms={block_suite:.3f} ms | "
            + " ".join(
                f"{w['id']}={b_cases[w['id']]['tpot_ms']:.3f}ms(top1={b_cases[w['id']]['top1_percent']:.1f}%)"
                for w in windows
            ),
            flush=True,
        )

    block_suites = [r["suite_tpot_ms"] for r in block_records]
    suite_med = statistics.median(block_suites)
    omlx_baseline = 13.543
    gain_vs_omlx = (omlx_baseline - suite_med) / omlx_baseline * 100.0
    half = max(1, len(block_suites) // 2)
    drift_pct = (
        abs(statistics.median(block_suites[half:]) - statistics.median(block_suites[:half]))
        / statistics.median(block_suites[:half])
        * 100.0
        if len(block_suites) >= 2
        else 0.0
    )

    summary = {
        "engine": "qwen4-native",
        "load_s": round(load_s, 3),
        "blocks": blocks,
        "suite_tpot_ms": round(suite_med, 3),
        "omlx_baseline_tpot_ms": omlx_baseline,
        "gain_vs_omlx_percent": round(gain_vs_omlx, 2),
        "half_to_half_drift_percent": round(drift_pct, 3),
        "max_peak_memory_gb": round(max_peak_gb, 2),
        "per_case_median_tpot_ms": {
            wid: round(statistics.median(vals), 3) for wid, vals in per_case_tpots.items()
        },
        "per_case_median_ttft_s": {
            wid: round(statistics.median(vals), 3) for wid, vals in per_case_ttfts.items()
        },
        "per_case_min_top1_percent": {
            wid: round(min(vals), 3) for wid, vals in per_case_top1.items()
        },
        "block_samples": block_records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "block_samples"}, indent=2), flush=True)
    return summary



ARM_MODES = (
    "fast_decode",
    "hc_msl",
    "hc_megakernel",
    "mxfp8_swiglu",
    "moe_down_combine",
    "down_combine_confirm",
    "tip_reprofile",
    "dense_quant",
    "dense_quant_full",
    "dense_quant_q4",
    "lmhead_certified",
    "hc_quant",
    "router_w8",
    "fast_argmax",
    "router_w8_argmax",
)

_ARM_SWITCH_NAMES = {
    "fast_decode": "fast_decode.ENABLED",
    "hc_msl": "fast_decode.HC_MSL_ENABLED",
    "hc_megakernel": "fast_decode.HC_MEGAKERNEL_ENABLED",
    "mxfp8_swiglu": "fast_decode.MXFP8_SWIGLU_ENABLED",
    "moe_down_combine": "fast_decode.MOE_DOWN_COMBINE_ENABLED",
    "down_combine_confirm": "fast_decode.MOE_DOWN_COMBINE_ENABLED",
    "tip_reprofile": "fast_decode.TIP_REPROFILE_ENABLED",
    "dense_quant": "fast_decode.DENSE_QUANT_MODE",
    "hc_quant": "fast_decode.HC_QUANT_ENABLED",
    "dense_quant_full": "fast_decode.DENSE_QUANT_MODE",
    "dense_quant_q4": "fast_decode.DENSE_QUANT_MODE",
    "lmhead_certified": "fast_decode.LMHEAD_CERTIFIED_ENABLED",
    "router_w8": "fast_decode.ROUTER_W8_ENABLED",
    "fast_argmax": "fast_decode.FAST_ARGMAX_ENABLED",
    "router_w8_argmax": "fast_decode.ROUTER_W8_ENABLED+fast_decode.FAST_ARGMAX_ENABLED",
}


def _read_swap_used_mb() -> float | None:
    """Return macOS ``vm.swapusage`` used MiB, or None if unavailable."""
    try:
        out = subprocess.check_output(
            ["sysctl", "-n", "vm.swapusage"], text=True, stderr=subprocess.DEVNULL
        )
    except Exception:
        return None
    m = re.search(r"used\s*=\s*([0-9.]+)([KMG])", out)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2)
    if unit == "G":
        return val * 1024.0
    if unit == "K":
        return val / 1024.0
    return val


def _flag_env(name: str) -> bool:
    """The task-local flag's environment value, so ``_restore_arms`` is idempotent."""
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return False
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def _apply_arm_switch(fast_decode, arm_mode: str, optimized: bool) -> None:
    """Flip the single runtime switch that separates this A/B's two arms.

    ``fast_decode`` (default): the whole fast-decode lane on/off
    (``fast_decode.ENABLED``). ``hc_msl``: ONLY Rung 2b's one-Metal-launch HC
    residual write (``fast_decode.HC_MSL_ENABLED``) with later rungs held False.
    ``hc_megakernel``: ONLY Rung 2c's bit-exact HC megakernel
    (``fast_decode.HC_MEGAKERNEL_ENABLED``) against accepted tip 8d613532.
    ``mxfp8_swiglu``: ONLY Rung 3b's bit-exact MXFP8 gate_up gather + SwiGLU
    epilogue fusion (``fast_decode.MXFP8_SWIGLU_ENABLED``) against accepted tip
    c32b13eb. ``moe_down_combine``: ONLY Rung 3c's bit-exact MXFP8 down_proj +
    shared expert + combine fusion (``fast_decode.MOE_DOWN_COMBINE_ENABLED``)
    against accepted tip 41f75e14 (``ENABLED=True, HC_MSL_ENABLED=True,
    HC_MEGAKERNEL_ENABLED=True, MXFP8_SWIGLU_ENABLED=True``); every other rung
    stays installed and ON in both arms, so the paired delta prices that switch
    alone.
    """
    if arm_mode == "fast_decode":
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = optimized
    elif arm_mode == "hc_msl":
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = False
        fast_decode.MXFP8_SWIGLU_ENABLED = False
        fast_decode.MOE_DOWN_COMBINE_ENABLED = False
        fast_decode.TIP_REPROFILE_ENABLED = False
        fast_decode.HC_MSL_ENABLED = optimized
    elif arm_mode == "hc_megakernel":
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = False
        fast_decode.MOE_DOWN_COMBINE_ENABLED = False
        fast_decode.TIP_REPROFILE_ENABLED = False
        fast_decode.HC_MEGAKERNEL_ENABLED = optimized
    elif arm_mode == "mxfp8_swiglu":
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = False
        fast_decode.TIP_REPROFILE_ENABLED = False
        fast_decode.MXFP8_SWIGLU_ENABLED = optimized
    elif arm_mode in ("moe_down_combine", "down_combine_confirm"):
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = False
        fast_decode.MOE_DOWN_COMBINE_ENABLED = optimized
    elif arm_mode == "tip_reprofile":
        fast_decode.DENSE_QUANT_MODE = "off"
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = optimized
    elif arm_mode == "dense_quant":
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        fast_decode.set_dense_quant_mode("w8" if optimized else "off")
    elif arm_mode == "dense_quant_full":
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        fast_decode.set_dense_quant_mode("w8_full" if optimized else "off")
    elif arm_mode == "dense_quant_q4":
        # TASK qwen4-native-quant-mixed-q4-s4. The ONLY switch this A/B flips is
        # ``QWEN4_DENSE_QUANT``: the baseline arm is the LANDED ``w8_full`` opt-in
        # arm (NOT default-off, and NOT the legacy fast_decode.ENABLED toggle), the
        # optimized arm is the mixed-bitwidth ``q4_mixed`` lane. Every other rung
        # -- HC MSL, HC megakernel, MXFP8 SwiGLU, MoE down-combine, tip reprofile,
        # and the default-ON certified lm_head screen -- stays installed and ON in
        # BOTH arms, so the paired delta prices the per-role bitwidth alone.
        #
        # ``set_dense_quant_mode`` lazily builds each arm's quantized copies on first
        # use, so both weight sets end up resident in one process; the harness's
        # peak/swap guards are what bound that.
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        if optimized:
            # The mixed variant comes from QWEN4_DENSE_QUANT_VARIANT when it names
            # one of _MIXED_QUANT_ROLES; otherwise the mixed lane's own default.
            _mixed_var = os.environ.get("QWEN4_DENSE_QUANT_VARIANT", "").strip()
            fast_decode.set_dense_quant_mode(
                "q4_mixed",
                variant=_mixed_var if _mixed_var else None,
            )
        else:
            # The baseline arm is the LANDED w8_full lane, which has its own variant
            # table (cat_g128 et al). Pin its default explicitly so an ambient
            # QWEN4_DENSE_QUANT_VARIANT naming a MIXED role cannot leak into the
            # baseline and turn this A/B into a comparison of two mixed arms.
            fast_decode.set_dense_quant_mode("w8_full", variant="cat_g128")
    elif arm_mode == "lmhead_certified":
        # TASK qwen4-native-lmhead-certified-exact. The ONLY switch this A/B flips is
        # ``QWEN4_OPT_LMHEAD_CERTIFIED``; every other rung stays installed and ON in both
        # arms, and ``QWEN4_DENSE_QUANT`` stays at its default off in both. The screen's
        # q8 copy is built once at load (the flag is read at install time), so both arms
        # share one weight-resident process.
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        fast_decode.set_dense_quant_mode("off")
        fast_decode.LMHEAD_CERTIFIED_ENABLED = optimized
    elif arm_mode == "hc_quant":
        # TASK qwen4-quant-hc-polish. The ONLY switch this A/B flips is
        # ``fast_decode.HC_QUANT_ENABLED``: the baseline arm is the LANDED
        # ``q6proj_q4lm`` mixed arm (the task's declared baseline, NOT
        # default-off) with its HC projections on the BF16 megakernel, and the
        # optimized arm reads the SAME 81 sites' projections as packed affine
        # weights inside the same megakernel. Every other rung -- HC MSL, HC
        # megakernel, MXFP8 SwiGLU, MoE down-combine, tip reprofile -- stays
        # installed and ON in BOTH arms, so the paired delta prices the HC
        # weight bitwidth alone.
        #
        # ``prepare_hc_quant`` is idempotent and the BF16 ``nn.Linear`` weights
        # are never replaced, so both arms share one weight-resident process and
        # flipping the flag back restores the exact BF16 arm.
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        fast_decode.set_dense_quant_mode("q4_mixed", variant="q6proj_q4lm")
        fast_decode.set_hc_quant(optimized)
    elif arm_mode in ("router_w8", "fast_argmax", "router_w8_argmax"):
        # TASK qwen4-router-w8-argmax. The baseline arm is the LANDED opt-in arm at
        # this base -- ``q4_mixed:q6proj_q4lm`` + ``QWEN4_OPT_HC_QUANT`` (5.850 ms),
        # NOT default-off -- and the optimized arm flips ONLY this task's levers on
        # top of it. Every other rung stays installed and ON in BOTH arms, so the
        # paired delta prices the lever(s) alone.
        #
        # ``router_w8``          -> the router's place in the shared-expert W8 group
        #                           (``split_router_bf16`` -> ``cat4_w8``); bitwidths
        #                           of every role unchanged.
        # ``fast_argmax``        -> the opt-in parallel argmax over the Q4 head's
        #                           logits; no quantization change at all.
        # ``router_w8_argmax``   -> both, i.e. the composed candidate this task
        #                           proposes. Reported per-lever, never summed from
        #                           separate screens: the per-lever arms above are
        #                           what make the composition readable.
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        fast_decode.set_dense_quant_mode(
            "q4_mixed",
            variant="q6proj_q4lm",
            router_w8=bool(optimized) if arm_mode in ("router_w8", "router_w8_argmax") else False,
        )
        fast_decode.set_hc_quant(True)
        fast_decode.set_fast_argmax(bool(optimized) if arm_mode in ("fast_argmax", "router_w8_argmax") else False)
    else:
        raise ValueError(f"unknown arm_mode {arm_mode!r}; expected one of {ARM_MODES}")


def _restore_arms(fast_decode) -> None:
    fast_decode.ENABLED = True
    fast_decode.HC_MSL_ENABLED = True
    fast_decode.HC_MEGAKERNEL_ENABLED = True
    fast_decode.MXFP8_SWIGLU_ENABLED = True
    fast_decode.MOE_DOWN_COMBINE_ENABLED = True
    fast_decode.TIP_REPROFILE_ENABLED = True
    fast_decode.DENSE_QUANT_MODE = "off"
    fast_decode.LMHEAD_CERTIFIED_ENABLED = _flag_env("QWEN4_OPT_LMHEAD_CERTIFIED")
    # TASK qwen4-quant-hc-polish: the HC quant lane is opt-in and must be OFF
    # whenever the harness hands control back.
    fast_decode.HC_QUANT_ENABLED = False
    # TASK qwen4-router-w8-argmax: both levers are opt-in and must be OFF whenever
    # the harness hands control back, so nothing this task adds can leak into a
    # later arm or into the default path.
    fast_decode.ROUTER_W8_ENABLED = _flag_env("QWEN4_OPT_ROUTER_W8")
    fast_decode.FAST_ARGMAX_ENABLED = _flag_env("QWEN4_OPT_FAST_ARGMAX")


def run_paired_ab(
    *,
    blocks: int = 5,
    cases: tuple[str, ...] | None = None,
    warmup: int = 1,
    pipelined: bool | None = None,
    arm_mode: str = "fast_decode",
    out_path: Path | None = None,
) -> dict:
    """In-process interleaved AB/BA benchmark toggling one runtime arm switch."""
    if arm_mode not in ARM_MODES:
        raise ValueError(f"unknown arm_mode {arm_mode!r}; expected one of {ARM_MODES}")
    capture = contracts.load_capture()
    windows = contracts.build_windows(capture)
    if cases:
        windows = [w for w in windows if w["id"] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    t_load0 = time.perf_counter()
    lm, tokenizer, config = native.load(model_dir)
    load_s = time.perf_counter() - t_load0

    from mlx_vlm.models.qwen4_exp import fast_decode

    if arm_mode == "lmhead_certified":
        # TASK qwen4-native-lmhead-certified-exact. Build the screen's q8 copy + error
        # bound ONCE here so both arms of the interleaved A/B share one weight-resident
        # process; the flag itself gates only whether the head USES it, and the
        # baseline arm measures exactly today's default-off behaviour.
        fast_decode.LMHEAD_CERTIFIED_ENABLED = True
        info = fast_decode.prepare_lm_head_certified(lm)
        fast_decode.LMHEAD_CERTIFIED_ENABLED = False
        print(f"[lmhead_certified] prepared screen: {info}", flush=True)

    tokenized = {}
    for w in windows:
        ids = native.prompt_ids(tokenizer, config, native.build_messages(str(w["text"])))
        assert len(ids) == int(w["tokens"]), f"{w['id']} len {len(ids)} != {w['tokens']}"
        tokenized[w["id"]] = ids

    # Warm up both arms so Metal shaders & allocators are warm before block 0.
    first_id = windows[0]["id"]
    for _ in range(warmup):
        for flag in (False, True):
            _apply_arm_switch(fast_decode, arm_mode, flag)
            native.generate(lm, tokenizer, tokenized[first_id], 16, pipelined=pipelined)

    fast_decode.reset_stats()
    swap_before_mb = _read_swap_used_mb()
    block_records = []
    arm_suites: dict[str, list[float]] = {"baseline": [], "optimized": []}
    arm_case_tpots: dict[str, dict[str, list[float]]] = {
        "baseline": {w["id"]: [] for w in windows},
        "optimized": {w["id"]: [] for w in windows},
    }
    arm_case_top1: dict[str, dict[str, list[float]]] = {
        "baseline": {w["id"]: [] for w in windows},
        "optimized": {w["id"]: [] for w in windows},
    }
    max_peak_gb = {"baseline": 0.0, "optimized": 0.0}
    # TASK qwen4-router-w8-argmax: the STATS snapshot of the arm that ran LAST in
    # each block, so the raw JSON shows which shared-expert / argmax path each arm
    # actually executed. A counter read, never a source-level eligibility reading
    # (stage 5's manager inferred the wrong executing path that way).
    arm_stats: dict[str, list[dict[str, int]]] = {"baseline": [], "optimized": []}
    # The realized cross-threadgroup boundary a parallel argmax introduces is
    # priced separately, never netted into the suite delta: this records each
    # arm's own argmax dispatch count so the per-lever arms stay readable.
    arm_argmax_calls: dict[str, list[int]] = {"baseline": [], "optimized": []}

    for b in range(blocks):
        order = ("baseline", "optimized") if (b % 2 == 0) else ("optimized", "baseline")
        arm_results = {}
        for arm in order:
            _apply_arm_switch(fast_decode, arm_mode, arm == "optimized")
            fast_decode.reset_stats()
            c_map = {}
            for w in windows:
                wid = w["id"]
                gen = native.generate(
                    lm, tokenizer, tokenized[wid], contracts.MAX_TOKENS, pipelined=pipelined
                )
                ref = capture["windows"][wid]["reference"]
                ag = agreement(ref, gen.pieces)
                top1 = 100.0 * ag["matches"] / ag["positions"]
                arm_case_tpots[arm][wid].append(gen.tpot_ms)
                arm_case_top1[arm][wid].append(top1)
                max_peak_gb[arm] = max(max_peak_gb[arm], gen.peak_memory_gb)
                c_map[wid] = {
                    "tpot_ms": round(gen.tpot_ms, 4),
                    "ttft_s": round(gen.ttft_s, 4),
                    "top1_percent": round(top1, 3),
                    "peak_memory_gb": round(gen.peak_memory_gb, 2),
                }
            suite = statistics.mean(c_map[w["id"]]["tpot_ms"] for w in windows)
            arm_suites[arm].append(suite)
            arm_stats[arm].append(dict(fast_decode.STATS))
            arm_argmax_calls[arm].append(int(fast_decode.STATS.get("fast_argmax_calls", 0)))
            arm_results[arm] = {
                "suite_tpot_ms": round(suite, 4),
                "cases": c_map,
                "fast_decode_stats": dict(fast_decode.STATS),
                "shared_expert_prep": (
                    lm.model.layers[0].mlp.__dict__.get("_q4_w8_moe") or (None,)
                )[0],
            }

        base_s = arm_results["baseline"]["suite_tpot_ms"]
        opt_s = arm_results["optimized"]["suite_tpot_ms"]
        delta_ms = base_s - opt_s
        gain_pct = delta_ms / base_s * 100.0
        block_records.append(
            {
                "block": b,
                "order": list(order),
                "baseline": arm_results["baseline"],
                "optimized": arm_results["optimized"],
                "delta_ms": round(delta_ms, 4),
                "gain_percent": round(gain_pct, 2),
            }
        )
        print(
            f"[pair {b+1}/{blocks} {order[0][0].upper()}{order[1][0].upper()}] "
            f"base={base_s:.3f}ms opt={opt_s:.3f}ms delta=-{delta_ms:.3f}ms ({gain_pct:+.2f}%) | "
            + " ".join(
                f"{w['id']}={arm_results['optimized']['cases'][w['id']]['tpot_ms']:.3f}ms"
                f"(top1={arm_results['optimized']['cases'][w['id']]['top1_percent']:.1f}%)"
                for w in windows
            ),
            flush=True,
        )

    _restore_arms(fast_decode)
    swap_after_mb = _read_swap_used_mb()
    swap_growth_mb = (
        round(swap_after_mb - swap_before_mb, 2)
        if swap_before_mb is not None and swap_after_mb is not None
        else None
    )
    base_med = statistics.median(arm_suites["baseline"])
    opt_med = statistics.median(arm_suites["optimized"])
    paired_deltas = [r["delta_ms"] for r in block_records]
    paired_gains = [r["gain_percent"] for r in block_records]
    omlx_baseline = 13.543

    def _drift_pct(vals: list[float]) -> float:
        if len(vals) < 2:
            return 0.0
        half = max(1, len(vals) // 2)
        first = statistics.median(vals[:half])
        second = statistics.median(vals[half:])
        return abs(second - first) / first * 100.0 if first else 0.0

    summary = {
        "engine": "qwen4-native-paired-ab",
        "arm_mode": arm_mode,
        "arm_switch": _ARM_SWITCH_NAMES[arm_mode],
        "load_s": round(load_s, 3),
        "blocks": blocks,
        "baseline_suite_tpot_ms": round(base_med, 3),
        "optimized_suite_tpot_ms": round(opt_med, 3),
        "paired_median_delta_ms": round(statistics.median(paired_deltas), 3),
        "paired_median_gain_percent": round(statistics.median(paired_gains), 2),
        "blocks_won": sum(1 for d in paired_deltas if d > 0),
        "baseline_half_to_half_drift_percent": round(_drift_pct(arm_suites["baseline"]), 3),
        "optimized_half_to_half_drift_percent": round(_drift_pct(arm_suites["optimized"]), 3),
        "swap_used_before_mb": swap_before_mb,
        "swap_used_after_mb": swap_after_mb,
        "swap_growth_mb": swap_growth_mb,
        "omlx_baseline_tpot_ms": omlx_baseline,
        "gain_vs_omlx_percent": round((omlx_baseline - opt_med) / omlx_baseline * 100.0, 2),
        "max_peak_memory_gb": {k: round(v, 2) for k, v in max_peak_gb.items()},
        "per_case_median_tpot_ms": {
            arm: {wid: round(statistics.median(vals), 3) for wid, vals in arm_case_tpots[arm].items()}
            for arm in ("baseline", "optimized")
        },
        "per_case_min_top1_percent": {
            arm: {wid: round(min(vals), 3) for wid, vals in arm_case_top1[arm].items()}
            for arm in ("baseline", "optimized")
        },
        # TASK qwen4-router-w8-argmax: per-arm executing-path evidence.
        "arm_path_evidence": {
            "shared_expert_prep_per_block": {
                arm: [r[arm]["shared_expert_prep"] for r in block_records]
                for arm in ("baseline", "optimized")
            },
            "seam2_kernel_calls_per_block": {
                arm: [s.get("moe_down_shared_w8_calls", 0) for s in arm_stats[arm]]
                for arm in ("baseline", "optimized")
            },
            "router_w8_calls_per_block": {
                arm: [s.get("shared_expert_router_w8_calls", 0) for s in arm_stats[arm]]
                for arm in ("baseline", "optimized")
            },
            "fast_argmax_calls_per_block": arm_argmax_calls,
            "lm_head_certified_calls_per_block": {
                arm: [s.get("lm_head_certified_calls", 0) for s in arm_stats[arm]]
                for arm in ("baseline", "optimized")
            },
        },
        "fast_decode_stats": dict(fast_decode.STATS),
        "dense_quant_info": (
            fast_decode.dense_quant_info()
            if arm_mode in (
                "dense_quant", "dense_quant_full", "dense_quant_q4",
                "router_w8", "fast_argmax", "router_w8_argmax",
            )
            else {}
        ),
        # TASK qwen4-router-w8-argmax: the levers' own counters, so the raw JSON
        # shows which path each arm actually executed (never a source reading).
        "lever_flags_at_end": {
            "router_w8": bool(fast_decode.ROUTER_W8_ENABLED),
            "fast_argmax": bool(fast_decode.FAST_ARGMAX_ENABLED),
            "hc_quant": bool(fast_decode.HC_QUANT_ENABLED),
            "lmhead_certified": bool(fast_decode.LMHEAD_CERTIFIED_ENABLED),
        },
        "block_samples": block_records,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in summary.items() if k != "block_samples"}, indent=2), flush=True)
    return summary


# ---------------------------------------------------------------------------
# Layer-A / Layer-B semantic parity (free-running, NOT teacher-forced)
# ---------------------------------------------------------------------------

NEEDLE = "The security vault access code recorded in the transport manifest is BLUE-FALCON-7391."
NEEDLE_CODE = "BLUE-FALCON-7391"
NEEDLE_QUESTION = (
    "Using only the document above, answer in one line: what is the security "
    "vault access code recorded in the transport manifest? Reply with the code alone."
)


def _insert_needle(text: str, needle: str, depth: float = 0.5) -> str:
    cut = int(len(text) * depth)
    return text[:cut] + "\n\n" + needle + "\n\n" + text[cut:]


def _local_tail(tokenizer, config, text: str, local_tokens: int) -> str:
    """Shortest character suffix whose single user turn tokenizes to >= local_tokens."""

    def count(passage: str) -> int:
        return len(native.prompt_ids(tokenizer, config, native.build_messages(passage)))

    lo, hi = 0, len(text)
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if count(text[mid:]) >= local_tokens:
            lo = mid
        else:
            hi = mid - 1
    return text[lo:]


def run_semantic_parity(
    *,
    tokens: int = 192,
    local_tokens: int = 2048,
    arm_mode: str = "hc_megakernel",
    out_path: Path | None = None,
) -> dict:
    """Layer-A real-prompt parity + Layer-B needle retrieval, both arms.

    Free-running greedy generation (NOT teacher-forced) over real EXPERIENCE.md
    windows and over a ~50%-depth needle prompt. The two arms differ only in
    the selected ``arm_mode`` switch and must emit the SAME free-running token
    stream. Layer B also runs the local-tail control (last ``local_tokens`` of
    the needle prompt), which must not contain the needle, so a silent HC
    write/normalisation change that broke long-context retrieval would show on
    the full window while the control stayed answerless.
    """
    if arm_mode not in ARM_MODES:
        raise ValueError(f"unknown arm_mode {arm_mode!r}; expected one of {ARM_MODES}")
    capture = contracts.load_capture()
    windows = {w["id"]: w for w in contracts.build_windows(capture)}
    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    lm, tokenizer, config = native.load(model_dir)

    from mlx_vlm.models.qwen4_exp import fast_decode

    def _free(text: str, n: int, arm_opt: bool) -> dict:
        _apply_arm_switch(fast_decode, arm_mode, arm_opt)
        ids = native.prompt_ids(tokenizer, config, native.build_messages(text))
        gen = native.generate(lm, tokenizer, ids, n)
        return {
            "prompt_tokens": gen.prompt_tokens,
            "completion_tokens": len(gen.tokens),
            "tokens": gen.tokens,
            "text": gen.text,
        }

    def _pair(text: str, n: int) -> dict:
        base = _free(text, n, False)
        opt = _free(text, n, True)
        shorter = min(len(base["tokens"]), len(opt["tokens"]))
        matches = sum(1 for a, b in zip(base["tokens"], opt["tokens"]) if a == b)
        return {
            "prompt_tokens": base["prompt_tokens"],
            "completion_tokens": base["completion_tokens"],
            "identical": base["tokens"] == opt["tokens"],
            "agreement_percent": round(100.0 * matches / shorter, 3) if shorter else 0.0,
            "baseline_text": base["text"],
            "optimized_text": opt["text"],
        }

    layer_a = {wid: _pair(str(windows[wid]["text"]), tokens) for wid in ("e1k", "e4k", "e16k")}

    text16 = str(windows["e16k"]["text"])
    needle_text = _insert_needle(text16, NEEDLE) + "\n\n" + NEEDLE_QUESTION
    tail_text = _local_tail(tokenizer, config, needle_text, local_tokens)

    layer_b_full = _pair(needle_text, tokens)
    layer_b_tail = _pair(tail_text, tokens)
    layer_b_full["needle_in_prompt"] = NEEDLE in needle_text
    layer_b_full["baseline_answered"] = NEEDLE_CODE in layer_b_full["baseline_text"]
    layer_b_full["optimized_answered"] = NEEDLE_CODE in layer_b_full["optimized_text"]
    layer_b_tail["needle_in_prompt"] = NEEDLE in tail_text
    layer_b_tail["baseline_answered"] = NEEDLE_CODE in layer_b_tail["baseline_text"]
    layer_b_tail["optimized_answered"] = NEEDLE_CODE in layer_b_tail["optimized_text"]
    layer_b_tail["prompt_chars"] = len(tail_text)

    _restore_arms(fast_decode)

    all_records = list(layer_a.values()) + [layer_b_full, layer_b_tail]
    summary = {
        "engine": "qwen4-native-semantic-parity",
        "arm_mode": arm_mode,
        "arm_switch": _ARM_SWITCH_NAMES[arm_mode],
        "dense_quant_info": (
            fast_decode.dense_quant_info()
            if arm_mode in ("dense_quant", "dense_quant_full", "dense_quant_q4")
            else {}
        ),
        "tokens_per_case": tokens,
        "layer_a_free_running_parity": layer_a,
        "layer_b_needle": {"full_window": layer_b_full, "local_tail_control": layer_b_tail},
        "all_arms_identical": all(rec["identical"] for rec in all_records),
        "local_tail_is_needle_free": NEEDLE not in tail_text,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({
        "all_arms_identical": summary["all_arms_identical"],
        "local_tail_is_needle_free": summary["local_tail_is_needle_free"],
        "layer_a_identical": {k: v["identical"] for k, v in layer_a.items()},
        "needle_full_answered": (layer_b_full["baseline_answered"], layer_b_full["optimized_answered"]),
        "needle_tail_answered": (layer_b_tail["baseline_answered"], layer_b_tail["optimized_answered"]),
    }, indent=2), flush=True)
    return summary



# ---------------------------------------------------------------------------
# Teacher-forced top-1 / KL / PPL evaluation (TASK qwen4-native-quant-mixed-q4-s4)
#
# Inlined here rather than kept as a sibling module because the task's compiled
# source_change_paths names native_bench.py and not a new file; worker_handoff
# enforces that allowlist (the stage-3 lm_head task hit the same constraint).
#
# The free-running greedy top-1 that ``run_paired_ab`` reports is NOT the governing
# quality measure for a lossy opt-in arm: once one early wording token differs the
# whole continuation diverges, so free-running agreement collapses even when the
# arm is fine. The governing measures are teacher-forced agreement against the
# frozen capture plus KL/PPL against the default-off reference, both computed at
# the SAME 384 frozen positions.
#
# Teacher forcing here means the reference token sequence from qwen4-capture.json
# is fed as the input at every position, so the arm's prediction at position ``i``
# is conditioned on the reference prefix, never on its own output. That isolates
# per-position error from divergence amplification (recipe
# ``teacher-forced-tokens-do-not-freeze-stage-conditioning`` records why the two
# must not be conflated).
#
# The reference distribution is the ``off`` arm's own logits at the same position,
# so KL is measured against the unmodified default path rather than a stored
# artifact; the default path is bit-exact 384/384, so this is the same thing as the
# capture and costs no extra disk.
# ---------------------------------------------------------------------------


def _reference_ids(capture: dict, wid: str, tokenizer) -> list[int]:
    """The frozen reference continuation for one window, as token ids."""
    ref = capture["windows"][wid]["reference"]
    return [int(tokenizer.encode(piece, add_special_tokens=False)[0]) for piece in ref]


def _teacher_forced_logits(lm, prompt_ids: list[int], ref_ids: list[int]) -> list:
    """Per-position logits with the reference token fed at every step.

    The cache advances exactly as it would in free-running decode; only the token
    consumed at each step is the reference rather than the model's own argmax.
    """
    import mlx.core as mx

    native.ensure_vendor_registered()
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, QSAKVCache

    cache = lm.make_cache()
    prompt = mx.array([list(prompt_ids)])
    n_prompt = prompt.shape[1]
    pos = 0
    while (n_prompt - 1) - pos > 0:
        end = min(pos + 8192, n_prompt - 1)
        lm(prompt[:, pos:end], cache=cache, skip_logits=True)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        pos = end
    if os.environ.get("QWEN4_BATCH_CACHE", "1").strip().lower() not in {"0", "false", "no", "off"}:
        cache = [
            BatchQSAKVCache.merge([c]) if isinstance(c, QSAKVCache) else c for c in cache
        ]

    out = []
    tok = None
    for step, ref_tok in enumerate(ref_ids):
        if step == 0:
            logits = native._extract_logits(lm(prompt[:, -1:], cache=cache))
        else:
            logits = native._extract_logits(lm(mx.array([[tok]]), cache=cache))
        mx.eval(logits)
        out.append(logits[0, -1, :].astype(mx.float32))
        # Feed the REFERENCE token, not the model's own choice.
        tok = int(ref_tok)
    return out


def _kl_and_ppl(ref_logits: list, cand_logits: list, ref_ids: list[int]) -> dict:
    """Mean/max KL(cand||ref) and the candidate's PPL on the reference tokens."""
    import mlx.core as mx

    total_kl = 0.0
    max_kl = 0.0
    nll = 0.0
    n = 0
    for rl, cl, tok in zip(ref_logits, cand_logits, ref_ids):
        rl32 = rl.astype(mx.float32)
        cl32 = cl.astype(mx.float32)
        # mx.log_softmax does not exist in MLX 0.32.4; log_softmax(x) = x - logsumexp(x).
        logp_ref = rl32 - mx.logsumexp(rl32, axis=-1, keepdims=True)
        logp_cand = cl32 - mx.logsumexp(cl32, axis=-1, keepdims=True)
        p_ref = mx.exp(logp_ref)
        kl = float(mx.sum(p_ref * (logp_ref - logp_cand)).item())
        kl = max(0.0, kl)
        total_kl += kl
        max_kl = max(max_kl, kl)
        nll += -float(logp_cand[tok].item())
        n += 1
    import math

    return {
        "mean_kl": round(total_kl / n, 6) if n else 0.0,
        "max_kl": round(max_kl, 6),
        "ppl": round(math.exp(nll / n), 5) if n else float("nan"),
        "positions": n,
    }


def run_tf_eval(
    *,
    modes: list[tuple[str, str | None]],
    cases: tuple[str, ...] | None = None,
    out_path: Path | None = None,
) -> dict:
    """Teacher-forced top-1 / KL / PPL for each ``(mode, variant)`` against ``off``."""
    import mlx.core as mx

    native.ensure_vendor_registered()
    from mlx_vlm.models.qwen4_exp import fast_decode

    capture = contracts.load_capture()
    windows = contracts.build_windows(capture)
    if cases:
        windows = [w for w in windows if w["id"] in cases]

    model_dir = Path(os.environ.get("ENGINETAILOR_MODEL_DIR", str(Path.home() / "qwen4-modeldir")))
    lm, tokenizer, config = native.load(model_dir)

    tokenized = {}
    refs = {}
    for w in windows:
        wid = w["id"]
        tokenized[wid] = native.prompt_ids(tokenizer, config, native.build_messages(str(w["text"])))
        refs[wid] = _reference_ids(capture, wid, tokenizer)

    def _run(mode: str, variant: str | None) -> dict:
        fast_decode.ENABLED = True
        fast_decode.HC_MSL_ENABLED = True
        fast_decode.HC_MEGAKERNEL_ENABLED = True
        fast_decode.MXFP8_SWIGLU_ENABLED = True
        fast_decode.MOE_DOWN_COMBINE_ENABLED = True
        fast_decode.TIP_REPROFILE_ENABLED = True
        # TASK qwen4-quant-hc-polish: an optional ``+hc_quant`` suffix on the
        # variant turns the opt-in quantized HC megakernel on for this arm, so
        # the COMPOSED arm (q4_mixed:q6proj_q4lm + HC quant) is priced on the
        # same 384 frozen positions as every other arm instead of being inferred
        # from a separate screen. The suffix is stripped before the variant
        # reaches the dense-quant role table.
        hc_quant_on = variant is not None and variant.endswith("+hc_quant")
        dense_variant = variant[: -len("+hc_quant")] if hc_quant_on else variant
        fast_decode.set_dense_quant_mode(mode, variant=dense_variant)
        fast_decode.set_hc_quant(hc_quant_on)
        per_window = {}
        logits_by_window = {}
        for w in windows:
            wid = w["id"]
            lg = _teacher_forced_logits(lm, tokenized[wid], refs[wid])
            logits_by_window[wid] = lg
            matches = sum(
                1
                for l, tok in zip(lg, refs[wid])
                if int(mx.argmax(l).item()) == tok
            )
            per_window[wid] = {
                "matches": matches,
                "positions": len(refs[wid]),
                "top1_percent": round(100.0 * matches / len(refs[wid]), 3),
            }
        return {"per_window": per_window, "logits": logits_by_window}

    # Reference arm first: default-off, which is bit-exact 384/384.
    base = _run("off", "cat_g128")
    results: dict[str, dict] = {}
    for mode, variant in modes:
        key = mode if variant is None else f"{mode}_{variant}"
        cand = base if mode == "off" else _run(mode, variant)
        if mode == "off":
            # ``off`` is the reference itself; re-running it would only add noise.
            fast_decode.set_hc_quant(False)
        total_m = sum(v["matches"] for v in cand["per_window"].values())
        total_p = sum(v["positions"] for v in cand["per_window"].values())
        kls, ppls = [], []
        per_window = {}
        for w in windows:
            wid = w["id"]
            st = _kl_and_ppl(base["logits"][wid], cand["logits"][wid], refs[wid])
            per_window[wid] = {**cand["per_window"][wid], **st}
            kls.append(st)
        agg = _kl_and_ppl(
            [l for w in windows for l in base["logits"][w["id"]]],
            [l for w in windows for l in cand["logits"][w["id"]]],
            [t for w in windows for t in refs[w["id"]]],
        )
        results[key] = {
            "mode": mode,
            "variant": variant or "cat_g128",
            "hc_quant": bool(variant is not None and variant.endswith("+hc_quant")),
            "total_matches": total_m,
            "total_positions": total_p,
            "top1_percent": round(100.0 * total_m / total_p, 3),
            "mean_kl": agg["mean_kl"],
            "max_kl": agg["max_kl"],
            "ppl": agg["ppl"],
            "per_window": per_window,
        }
        print(
            f"[tf] {key}: top1={results[key]['top1_percent']:.3f}% "
            f"({total_m}/{total_p}) mean_kl={agg['mean_kl']:.6f} ppl={agg['ppl']:.5f}",
            flush=True,
        )

    fast_decode.set_dense_quant_mode("off", variant="cat_g128")
    fast_decode.set_hc_quant(False)
    summary = {
        "engine": "qwen4-native-tf-eval",
        "protocol": "teacher-forced on the frozen 384 capture positions; KL vs default-off",
        "reference_arm": "off",
        "windows": [w["id"] for w in windows],
        "results": results,
    }
    if out_path is not None:
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "per_window"}
                      for k, v in results.items()}, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    _maybe_reexec_py311()
    ap = argparse.ArgumentParser(description="In-process Qwen4 native benchmark")
    ap.add_argument("--blocks", type=int, default=3)
    ap.add_argument("--cases", default=None)
    ap.add_argument("--warmup", type=int, default=1)
    ap.add_argument("--no-pipeline", action="store_true")
    ap.add_argument("--paired-ab", action="store_true")
    ap.add_argument(
        "--semantic-parity",
        action="store_true",
        help="Layer-A real-prompt free-running parity + Layer-B needle retrieval, both arms",
    )
    ap.add_argument(
        "--arm-mode",
        choices=ARM_MODES,
        default="fast_decode",
        help="runtime switch flipped by --paired-ab / --semantic-parity: "
        "'fast_decode' toggles the whole fast-decode lane; 'hc_msl' toggles ONLY "
        "Rung 2b QWEN4_OPT_HC_MSL; 'hc_megakernel' toggles ONLY Rung 2c "
        "QWEN4_OPT_HC_MEGAKERNEL against accepted tip 8d613532; 'mxfp8_swiglu' "
        "toggles ONLY Rung 3b QWEN4_OPT_MXFP8_SWIGLU against accepted tip c32b13eb; "
        "'moe_down_combine' / 'down_combine_confirm' toggles ONLY Rung 3c "
        "QWEN4_OPT_MOE_DOWN_COMBINE against accepted tip 41f75e14; "
        "'dense_quant' toggles ONLY QWEN4_DENSE_QUANT (off vs w8) against accepted tip f5ec41d5; "
        "'dense_quant_q4' toggles ONLY QWEN4_DENSE_QUANT (w8_full vs q4_mixed); "
        "'hc_quant' toggles ONLY QWEN4_OPT_HC_QUANT inside the Rung 2c HC megakernel, "
        "with both arms on the landed q4_mixed:q6proj_q4lm lane "
        "(TASK qwen4-quant-hc-polish); "
        "'router_w8' / 'fast_argmax' / 'router_w8_argmax' toggle ONLY this task's "
        "opt-in levers on top of that same landed q4_mixed:q6proj_q4lm + hc_quant arm "
        "(TASK qwen4-router-w8-argmax): the router's place in the shared-expert W8 "
        "group, the parallel argmax, or both.",
    )
    ap.add_argument(
        "--tf-eval",
        action="store_true",
        help="teacher-forced top-1 / KL / PPL at the frozen 384 capture positions, "
        "referenced against the default-off arm (TASK qwen4-native-quant-mixed-q4-s4)",
    )
    ap.add_argument(
        "--tf-mode",
        action="append",
        default=None,
        help="MODE or MODE:VARIANT, repeatable with --tf-eval. "
        "Default: off, w8_full:cat_g128, q4_mixed:q6proj_q4lm.",
    )
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args(argv)
    cases = tuple(p.strip() for p in args.cases.split(",") if p.strip()) if args.cases else None
    pipelined = False if args.no_pipeline else None
    if args.tf_eval:
        specs = args.tf_mode or ["off", "w8_full:cat_g128", "q4_mixed:q6proj_q4lm"]
        modes = []
        for spec in specs:
            if ":" in spec:
                mode, variant = spec.split(":", 1)
                modes.append((mode, variant))
            else:
                modes.append((spec, None))
        run_tf_eval(modes=modes, cases=cases, out_path=args.out)
    elif args.semantic_parity:
        sem_mode = args.arm_mode if "--arm-mode" in (argv if argv is not None else sys.argv[1:]) else "hc_megakernel"
        run_semantic_parity(arm_mode=sem_mode, out_path=args.out)
    elif args.paired_ab:
        run_paired_ab(
            blocks=args.blocks,
            cases=cases,
            warmup=args.warmup,
            pipelined=pipelined,
            arm_mode=args.arm_mode,
            out_path=args.out,
        )
    else:
        run_benchmark(blocks=args.blocks, cases=cases, warmup=args.warmup, pipelined=pipelined, out_path=args.out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
