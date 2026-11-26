"""Rung 2 (RUNTIME_P_MIX_TAIL_RMS): exactness verification + pre-registered paired prefill protocol.

TASK native-prefill-glue-r2-c §2.3:
- One process under the lock, model + draft loaded once, MTP on;
- Exactness: synthetic edge shapes (D=2304 vec4 and D=2306 scalar fallback, N=1/3, MULTI_W
  False/True, contiguous and strided views, bf16/fp16) + per-call array_equal on real prefill
  chunks (e1k c0, e10k c0/c2/c4, e100k c0/c24/c49 covering mix_pre_sw, mix_pre_fu, mix_post) +
  whole-prefill logits/KV/conv-state array_equal + decode/verify zero-hit check;
- Paired protocol: 5 pairs AB BA AB BA AB of e100k TTFT, e10k TTFT, e1k TTFT + e1k TPOT/256,
  one request each per arm, mx.clear_cache() between;
- Pass rule: 100% array_equal; 0 decode/verify hits; every e100k pair positive (5/5) and median > 0;
  e1k TTFT within +2%; e1k TPOT/256 not worse by > 0.5%; tokens identical in every pair.
"""
from __future__ import annotations

import datetime as dt
import gc
import json
import statistics
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

from enginetailor.models.inkling2 import native
from enginetailor.models.inkling2.vendor import kernels, model_impl

PROMPTS_PATH = Path("enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json")
MODEL_DIR = Path("/Users/infini-studio/ApxInf-Model/Inkling-2-Mini")
OUT_JSON = Path("runs/native-prefill-glue-r2-c/r2/r2_results.json")


def thermal_level() -> int:
    try:
        out = subprocess.check_output(
            ["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], text=True
        ).strip()
        return int(out.split()[-1])
    except Exception:
        return -1


def vm_swapouts() -> int:
    try:
        out = subprocess.check_output(["vm_stat"], text=True)
        for line in out.splitlines():
            if "Swapouts:" in line:
                return int(line.split(":")[1].strip().rstrip("."))
        return -1
    except Exception:
        return -1


def run_synthetic_exactness() -> dict:
    mx.random.seed(43)
    results = []
    all_ok = True
    eps = 1e-6
    for d in (2304, 2306):
        for rows in (17, 64, 1023, 2048):
            for dtype_name, out_dtype in (("bfloat16", mx.bfloat16), ("float16", mx.float16)):
                w0 = (mx.random.uniform(0.5, 1.5, (d,))).astype(mx.bfloat16)
                w1 = (mx.random.uniform(0.5, 1.5, (d,))).astype(mx.bfloat16)
                w2 = (mx.random.uniform(0.5, 1.5, (d,))).astype(mx.bfloat16)
                # Build real-like strided buffers: msg_buf [1, L, 4, D], x_buf [1, L, 3, D]
                msg_buf = mx.random.normal((1, rows, 4, d)).astype(mx.float32) * 2.0
                x_buf = mx.random.normal((1, rows, 3, d)).astype(mx.float32) * 2.0
                mx.eval(w0, w1, w2, msg_buf, x_buf)

                cases = [
                    # N=3 sliding (contiguous x, strided msg, shared w0)
                    ("n3_shared_strided", mx.stack([x_buf[:, :, 0]] * 3), msg_buf[:, :, :3].transpose(2, 0, 1, 3), w0, None, None),
                    # N=3 full (strided x view, strided msg, multi w0/w1/w2)
                    ("n3_multi_strided", x_buf[:, :, :3].transpose(2, 0, 1, 3), msg_buf[:, :, :3].transpose(2, 0, 1, 3), w0, w1, w2),
                    # N=1 post (strided x, strided msg, shared w0)
                    ("n1_post_strided", x_buf[None, :, :, 0], msg_buf[None, :, :, 3], w0, None, None),
                ]
                for cname, x_in, m_in, cw0, cw1, cw2 in cases:
                    n = x_in.shape[0]
                    gates = mx.random.normal((n, rows, 2 * d)).astype(mx.float32) * 2.0
                    mx.eval(gates)
                    assert kernels.prefill_mix_tail_rms_supported(x_in, m_in, cw0, cw1, cw2)
                    cand = kernels.prefill_mix_tail_rms(gates, x_in, m_in, cw0, eps, out_dtype, cw1, cw2)
                    tail = kernels.prefill_mix_tail(gates, x_in, m_in)
                    if cw1 is None:
                        ref = kernels.rms_norm_fused(tail, cw0, eps, out_dtype)
                    else:
                        ref = mx.stack([
                            kernels.rms_norm_fused(tail[0], cw0, eps, out_dtype),
                            kernels.rms_norm_fused(tail[1], cw1, eps, out_dtype),
                            kernels.rms_norm_fused(tail[2], cw2, eps, out_dtype),
                        ])
                    eq = bool(mx.array_equal(ref, cand).item())
                    all_ok = all_ok and eq
                    results.append({
                        "d": d,
                        "rows": rows,
                        "dtype": dtype_name,
                        "case": cname,
                        "array_equal": eq,
                    })
                    if not eq:
                        print(f"SYNTHETIC FAIL: d={d} rows={rows} dtype={dtype_name} case={cname}", flush=True)
    mx.clear_cache()
    return {"all_equal": all_ok, "checked": len(results), "cases": results}


def run_real_exactness(model, prompt_ids: dict[str, list[int]]) -> dict:
    """Verify per-call array_equal on real prefill chunks (e1k c0, e10k c0/c2/c4, e100k c0/c24/c49)
    AND whole-prefill final logits / last-64 KV / all 576 conv states array_equal on e1k, e10k, e100k,
    plus zero-hit isolation on decode (L=1) and exact MTP verify (L=3)."""
    call_stats = {
        "mix_pre_sw_checked": 0, "mix_pre_sw_equal": 0,
        "mix_pre_fu_checked": 0, "mix_pre_fu_equal": 0,
        "mix_post_checked": 0, "mix_post_equal": 0,
    }
    orig_fn = kernels.prefill_mix_tail_rms
    active_check = [False]

    def checked_fn(gates, x, message, w0, eps, out_dtype, w1=None, w2=None):
        out = orig_fn(gates, x, message, w0, eps, out_dtype, w1, w2)
        if active_check[0]:
            tail = kernels.prefill_mix_tail(gates, x, message)
            if w1 is not None:
                ref = mx.stack([
                    kernels.rms_norm_fused(tail[0], w0, eps, out_dtype),
                    kernels.rms_norm_fused(tail[1], w1, eps, out_dtype),
                    kernels.rms_norm_fused(tail[2], w2, eps, out_dtype),
                ])
                kind = "mix_pre_fu"
            elif x.shape[0] == 3:
                ref = kernels.rms_norm_fused(tail, w0, eps, out_dtype)
                kind = "mix_pre_sw"
            else:
                ref = kernels.rms_norm_fused(tail, w0, eps, out_dtype)
                kind = "mix_post"
            eq = bool(mx.array_equal(ref, out).item())
            call_stats[f"{kind}_checked"] += 1
            call_stats[f"{kind}_equal"] += int(eq)
            if not eq:
                raise RuntimeError(f"Real per-call array_equal FAILED for {kind}")
        return out

    kernels.prefill_mix_tail_rms = checked_fn
    try:
        model_impl.RUNTIME_P_MIX_TAIL_RMS = True
        chunk_checks = []
        for pid, target_chunks in (("e1k", {0}), ("e10k", {0, 2, 4}), ("e100k", {0, 24, 49})):
            ids = prompt_ids[pid]
            prompt = mx.array([ids])
            n_prompt = prompt.shape[1]
            cache = model.make_cache()
            native._reserve_kv_capacity(model, cache, n_prompt + 16)
            cidx = 0
            for i in range(0, n_prompt - 1, 2048):
                j = min(i + 2048, n_prompt - 1)
                active_check[0] = cidx in target_chunks
                model(prompt[:, i:j], cache=cache)
                mx.eval([c.state for c in cache])
                if active_check[0]:
                    chunk_checks.append(f"{pid}_c{cidx}_L{j - i}")
                cidx += 1
            del cache
            mx.clear_cache()
            gc.collect()
    finally:
        kernels.prefill_mix_tail_rms = orig_fn

    # Whole-prefill switch OFF vs ON array_equal on e1k, e10k, e100k
    whole_checks = {}
    for pid in ("e1k", "e10k", "e100k"):
        ids = prompt_ids[pid]
        prompt = mx.array([ids])
        n_prompt = prompt.shape[1]
        snap = {}
        for arm, flag in (("off", False), ("on", True)):
            model_impl.RUNTIME_P_MIX_TAIL_RMS = flag
            cache = model.make_cache()
            native._reserve_kv_capacity(model, cache, n_prompt + 16)
            for i in range(0, n_prompt - 1, 2048):
                j = min(i + 2048, n_prompt - 1)
                model(prompt[:, i:j], cache=cache)
                mx.eval([c.state for c in cache])
            logits = model(prompt[:, -1:], cache=cache)
            mx.eval(logits)
            kv_last = cache[-1][0].keys[:, :, :n_prompt, :][:, :, -64:, :]
            v_last = cache[-1][0].values[:, :, :n_prompt, :][:, :, -64:, :]
            convs = []
            for c in cache:
                for slot in range(4):
                    item = c[1][slot]
                    if item is None:
                        continue
                    if isinstance(item, (tuple, list)):
                        convs.extend(x for x in item if x is not None)
                    else:
                        convs.append(item)
            mx.eval(kv_last, v_last, *convs)
            snap[arm] = (logits, kv_last, v_last, convs)
            del cache
            mx.clear_cache()
            gc.collect()
        eq_logits = bool(mx.array_equal(snap["off"][0], snap["on"][0]).item())
        eq_k = bool(mx.array_equal(snap["off"][1], snap["on"][1]).item())
        eq_v = bool(mx.array_equal(snap["off"][2], snap["on"][2]).item())
        eq_conv = all(
            bool(mx.array_equal(a, b).item())
            for a, b in zip(snap["off"][3], snap["on"][3])
        )
        whole_checks[pid] = {
            "logits_equal": eq_logits,
            "last_kv_k_equal": eq_k,
            "last_kv_v_equal": eq_v,
            "all_conv_states_equal": eq_conv,
            "conv_arrays_checked": len(snap["off"][3]),
            "all_equal": eq_logits and eq_k and eq_v and eq_conv,
        }
        del snap
        mx.clear_cache()
        gc.collect()

    # Decode (L=1) + exact MTP verify (L=3) zero-hit check
    decode_calls = [0]

    def counting_fn(*args, **kwargs):
        decode_calls[0] += 1
        return orig_fn(*args, **kwargs)

    model_impl.RUNTIME_P_MIX_TAIL_RMS = True
    ids = prompt_ids["e1k"]
    prompt = mx.array([ids])
    cache = model.make_cache()
    native._reserve_kv_capacity(model, cache, len(ids) + 32)
    model(prompt[:, :-1], cache=cache)
    mx.eval([c.state for c in cache])
    kernels.prefill_mix_tail_rms = counting_fn
    try:
        l1 = model(prompt[:, -1:], cache=cache)
        mx.eval(l1)
        taps = list(model._et_mtp_draft.target_layer_ids)
        v3 = model(mx.array([[10, 20, 30]], dtype=mx.int32), cache=cache, capture_layer_ids=taps, verify="exact")
        mx.eval(v3.logits)
    finally:
        kernels.prefill_mix_tail_rms = orig_fn
        del cache
        mx.clear_cache()

    per_call_ok = (
        call_stats["mix_pre_sw_checked"] == call_stats["mix_pre_sw_equal"]
        and call_stats["mix_pre_fu_checked"] == call_stats["mix_pre_fu_equal"]
        and call_stats["mix_post_checked"] == call_stats["mix_post_equal"]
        and call_stats["mix_pre_sw_checked"] > 0
        and call_stats["mix_pre_fu_checked"] > 0
        and call_stats["mix_post_checked"] > 0
    )
    return {
        "chunks_per_call_checked": chunk_checks,
        "per_call_stats": call_stats,
        "per_call_all_equal": per_call_ok,
        "whole_prefill_checks": whole_checks,
        "whole_prefill_all_equal": all(v["all_equal"] for v in whole_checks.values()),
        "decode_and_verify_tail_rms_calls": decode_calls[0],
    }


def run_paired(model, tokenizer, prompt_ids: dict[str, list[int]]) -> dict:
    order = [("A", "B"), ("B", "A"), ("A", "B"), ("B", "A"), ("A", "B")]

    # Untimed warm-up per arm
    for arm, flag in (("A", False), ("B", True)):
        model_impl.RUNTIME_P_MIX_TAIL_RMS = flag
        _ = native.generate(model, tokenizer, prompt_ids["e1k"], 16, prefill_step=2048)
        mx.clear_cache()
        gc.collect()

    out = {}
    for pid, max_toks in (("e1k", 256), ("e10k", 16), ("e100k", 16)):
        ids = prompt_ids[pid]
        pairs_data = []
        ref_tokens = None
        all_tokens_match = True
        for p_idx, pair in enumerate(order):
            rec = {"pair": p_idx, "order": "".join(pair)}
            for arm in pair:
                flag = arm == "B"
                model_impl.RUNTIME_P_MIX_TAIL_RMS = flag
                th0 = thermal_level()
                sw0 = vm_swapouts()
                g = native.generate(model, tokenizer, ids, max_toks, prefill_step=2048)
                th1 = thermal_level()
                sw1 = vm_swapouts()
                if ref_tokens is None:
                    ref_tokens = list(g.tokens)
                tok_ok = list(g.tokens) == ref_tokens
                all_tokens_match = all_tokens_match and tok_ok
                rec[arm] = {
                    "ttft_s": g.ttft_s,
                    "tpot_ms": g.tpot_ms,
                    "decode_s": g.decode_s,
                    "peak_memory_gb": g.peak_memory_gb,
                    "thermal": [th0, th1],
                    "swapouts_delta": (sw1 - sw0) if (sw0 >= 0 and sw1 >= 0) else None,
                    "tokens_match": tok_ok,
                }
                mx.clear_cache()
                gc.collect()
            delta_ttft_s = rec["A"]["ttft_s"] - rec["B"]["ttft_s"]
            gain_ttft_pct = 100.0 * delta_ttft_s / rec["A"]["ttft_s"]
            rec["delta_ttft_s"] = delta_ttft_s
            rec["gain_ttft_pct"] = gain_ttft_pct
            if max_toks >= 256:
                delta_tpot_ms = rec["A"]["tpot_ms"] - rec["B"]["tpot_ms"]
                rec["delta_tpot_ms"] = delta_tpot_ms
                rec["gain_tpot_pct"] = 100.0 * delta_tpot_ms / rec["A"]["tpot_ms"]
            pairs_data.append(rec)
            print(
                f"[{pid:5s} p{p_idx} {rec['order']}] A={rec['A']['ttft_s']:.4f}s "
                f"B={rec['B']['ttft_s']:.4f}s delta={delta_ttft_s:+.4f}s ({gain_ttft_pct:+.2f}%) "
                f"peakA={rec['A']['peak_memory_gb']:.2f}G peakB={rec['B']['peak_memory_gb']:.2f}G "
                f"tpotA={rec['A']['tpot_ms']:.3f}ms tpotB={rec['B']['tpot_ms']:.3f}ms "
                f"th={rec['A']['thermal']}/{rec['B']['thermal']} tok_ok={rec['A']['tokens_match'] and rec['B']['tokens_match']}",
                flush=True,
            )
        a_ttfts = [p["A"]["ttft_s"] for p in pairs_data]
        b_ttfts = [p["B"]["ttft_s"] for p in pairs_data]
        deltas = [p["delta_ttft_s"] for p in pairs_data]
        gains = [p["gain_ttft_pct"] for p in pairs_data]
        summary = {
            "max_tokens": max_toks,
            "a_ttft_med_s": statistics.median(a_ttfts),
            "b_ttft_med_s": statistics.median(b_ttfts),
            "delta_ttft_med_s": statistics.median(deltas),
            "gain_ttft_med_pct": statistics.median(gains),
            "positive_pairs": sum(1 for d in deltas if d > 0),
            "total_pairs": len(deltas),
            "a_peak_max_gb": max(p["A"]["peak_memory_gb"] for p in pairs_data),
            "b_peak_max_gb": max(p["B"]["peak_memory_gb"] for p in pairs_data),
            "all_tokens_match": all_tokens_match,
        }
        if max_toks >= 256:
            a_tpots = [p["A"]["tpot_ms"] for p in pairs_data]
            b_tpots = [p["B"]["tpot_ms"] for p in pairs_data]
            summary["a_tpot_med_ms"] = statistics.median(a_tpots)
            summary["b_tpot_med_ms"] = statistics.median(b_tpots)
            summary["tpot_change_pct"] = 100.0 * (summary["b_tpot_med_ms"] / summary["a_tpot_med_ms"] - 1.0)
        out[pid] = {"summary": summary, "pairs": pairs_data}
    model_impl.RUNTIME_P_MIX_TAIL_RMS = True
    return out


def main() -> int:
    t_start = time.perf_counter()
    print("=== R2: Synthetic exactness ===", flush=True)
    syn = run_synthetic_exactness()
    print(f"Synthetic exactness: all_equal={syn['all_equal']} ({syn['checked']} cases)", flush=True)
    if not syn["all_equal"]:
        raise SystemExit("Synthetic exactness FAILED")

    print("=== R2: Loading model + draft (MTP on) ===", flush=True)
    model, tokenizer, _ = native.load(MODEL_DIR)
    spec = json.loads(PROMPTS_PATH.read_text())
    prompt_ids = {}
    for p in spec["prompts"]:
        msgs = [
            {"role": "system", "content": spec["system"]},
            {"role": "user", "content": spec["instruction"] + p["text"]},
        ]
        ids = native.prompt_ids(tokenizer, msgs)
        assert len(ids) == p["tokens"], f"{p['id']}: {len(ids)} != {p['tokens']}"
        prompt_ids[p["id"]] = ids

    print("=== R2: Real prefill exactness (e1k, e10k, e100k) ===", flush=True)
    real_ex = run_real_exactness(model, prompt_ids)
    print(json.dumps(real_ex, indent=2), flush=True)
    if not (
        real_ex["per_call_all_equal"]
        and real_ex["whole_prefill_all_equal"]
        and real_ex["decode_and_verify_tail_rms_calls"] == 0
    ):
        raise SystemExit("Real exactness or decode/verify isolation FAILED")

    print("=== R2: Pre-registered paired prefill protocol (AB BA AB BA AB) ===", flush=True)
    paired = run_paired(model, tokenizer, prompt_ids)

    e100k_s = paired["e100k"]["summary"]
    e10k_s = paired["e10k"]["summary"]
    e1k_s = paired["e1k"]["summary"]
    pass_e100k = e100k_s["positive_pairs"] == 5 and e100k_s["delta_ttft_med_s"] > 0
    pass_e1k_ttft = (e1k_s["b_ttft_med_s"] / e1k_s["a_ttft_med_s"] - 1.0) <= 0.02
    pass_e1k_tpot = e1k_s["tpot_change_pct"] <= 0.5
    pass_tokens = e100k_s["all_tokens_match"] and e10k_s["all_tokens_match"] and e1k_s["all_tokens_match"]
    overall_pass = pass_e100k and pass_e1k_ttft and pass_e1k_tpot and pass_tokens

    result = {
        "schema": "enginetailor.r2-mix-tail-rms.v1",
        "slug": "native-prefill-glue-r2-c",
        "rung": "R2",
        "switch": "RUNTIME_P_MIX_TAIL_RMS",
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "wall_s": round(time.perf_counter() - t_start, 2),
        "synthetic_exactness": syn,
        "real_exactness": real_ex,
        "paired": paired,
        "verdict_checks": {
            "e100k_all_5_positive_and_med_gt_0": pass_e100k,
            "e1k_ttft_within_2pct": pass_e1k_ttft,
            "e1k_tpot_within_0_5pct": pass_e1k_tpot,
            "all_tokens_identical": pass_tokens,
            "overall_pass": overall_pass,
        },
    }
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(result, indent=2))
    print("\n=== R2 SUMMARY ===", flush=True)
    print(f"e100k TTFT: {e100k_s['a_ttft_med_s']:.4f} -> {e100k_s['b_ttft_med_s']:.4f} s "
          f"(delta {e100k_s['delta_ttft_med_s']:+.4f} s, {e100k_s['gain_ttft_med_pct']:+.2f}%, "
          f"{e100k_s['positive_pairs']}/5 positive)", flush=True)
    print(f"e10k  TTFT: {e10k_s['a_ttft_med_s']:.4f} -> {e10k_s['b_ttft_med_s']:.4f} s "
          f"(delta {e10k_s['delta_ttft_med_s']:+.4f} s, {e10k_s['gain_ttft_med_pct']:+.2f}%, "
          f"{e10k_s['positive_pairs']}/5 positive)", flush=True)
    print(f"e1k   TTFT: {e1k_s['a_ttft_med_s']:.4f} -> {e1k_s['b_ttft_med_s']:.4f} s "
          f"(delta {e1k_s['delta_ttft_med_s']:+.4f} s, {e1k_s['gain_ttft_med_pct']:+.2f}%)", flush=True)
    print(f"e1k   TPOT: {e1k_s['a_tpot_med_ms']:.3f} -> {e1k_s['b_tpot_med_ms']:.3f} ms "
          f"({e1k_s['tpot_change_pct']:+.3f}%)", flush=True)
    print(f"OVERALL PASS: {overall_pass}", flush=True)
    return 0 if overall_pass else 1


if __name__ == "__main__":
    sys.exit(main())
