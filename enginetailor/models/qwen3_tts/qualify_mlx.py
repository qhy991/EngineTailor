"""Qwen3-TTS MLX quality gate in the Clef style (proposed 2026-10-18; not a registered acceptance authority).

Arms (one model per process; run under both Metal locks):
  stock   the engine's default explicit-parity MLX path (BF16): the accepted implementation
  fp32    the FP32 oracle: the same mlx-audio code without the BF16 parity seams, FP32 activations throughout. The
          Talker/Predictor checkpoint is BF16, so BF16 weights promoted to FP32 in every op equal FP32 weights exactly
          (embeddings are the only BF16 outputs and are cast); the codec decoder is reloaded from its F32 checkpoint
  k944    stock with the M4 Predictor MLP frontier 944fd18d at the five Predictor MLPs
          (experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py, SHA-256 checked)

Modes:
  e2e      the eight fixed Vivian utterances end to end (seeds 42-49): codes, first tokens, float32 waveform, EOS reason
  teacher  every case teacher-forced on frozen stock codes: Talker logits per step, Predictor logits per frame and
           codebook (1-15), and the codec waveform of those identical codes

Rule (`judge`, NumPy only; per case and stage; decision = top-1 of softmax(logits), Talker with the generator's
suppression mask):
  R1 budget relative to stock (1.05x): mean and p99 of the candidate's probability drift from the FP32 oracle
     (max_k |p_k - p_oracle,k| per decision) <= 1.05 x stock's, per case and stage; codec waveform relative L2 vs the
     FP32 codec <= 1.05 x stock's when the candidate changes the codec
  R2 margin rule: a decision at stock margin m may change (candidate top-1 != stock top-1) only where m / 2 <=
     1.05 x D, D = stock's drift scale in that case and stage (the p99 of its drift from the oracle; Clef's 2 % threshold
     was likewise set above the accepted implementation's own flips); a change toward the oracle always qualifies;
     every change must also have |p_cand - p_stock|_max >= m / 2 (consistency of the reported probabilities). The
     per-decision variant (m / 2 <= 1.05 x stock's drift at that decision) is recorded as a diagnostic
  R3 end to end: natural EOS on all eight, codes in [0, 2048), finite, nonzero, unclipped waveform; codes equal to
     the frozen stock originals = exact; otherwise the first differing frame per case is reported and the audio
     review is required before admission (not decidable here)
Stock is judged by R3 and the R2 consistency check; if stock fails, the gate stops with the numbers (no rule relaxed).

    python -m enginetailor.models.qwen3_tts.qualify_mlx collect --arm stock --mode e2e --out DIR  [--snapshot ...]
    python -m enginetailor.models.qwen3_tts.qualify_mlx collect --arm fp32 --mode teacher --originals DIR --out DIR
    python -m enginetailor.models.qwen3_tts.qualify_mlx judge --originals DIR --oracle DIR --stock DIR --candidate DIR \\
        [--candidate-e2e DIR] --out FILE
"""
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
KERNEL = ROOT / "experiments/qwen3_tts_m4_e2e/kernel_944fd18d.py"
KERNEL_SHA256 = "944fd18dd4d1723763aead7927cfde505c1c0ae8e513e49e74657613d2364892"
TARGET = ROOT / "targets/qwen3-tts-12hz-1b7-customvoice-m1pro-metal-b1"
BUDGET = 1.05
SWAPOUT_FLAG_PAGES = 500_000
EOS, VOCAB_CODES = 2150, 2048


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def host_state():
    vm = subprocess.run(["/usr/bin/vm_stat"], capture_output=True, text=True).stdout
    swap = subprocess.run(["/usr/sbin/sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout
    m = re.search(r"used = ([\d.]+)([MG])", swap)
    return {"epoch": time.time(), "load": list(os.getloadavg()), "swapouts": int(re.search(r"Swapouts:\s+(\d+)", vm).group(1)),
            "swap_used_mb": float(m[1]) * (1024 if m[2] == "G" else 1) if m else None}


# --- device side -----------------------------------------------------------------------------------------------
def load_arm(arm, snapshot, manifest, upstream):
    import mlx.core as mx
    import mlx.nn as nn
    from .mlx.weights import load, strict_load
    from .mlx.kernels import apply_reference_seams
    model, meta = load(snapshot, manifest, upstream)
    if arm in ("stock", "k944"):
        meta["reference_seams"] = apply_reference_seams(model)
    if arm == "k944":
        meta["candidate"] = install_944(model)
    if arm == "fp32":
        embedding_call = nn.Embedding.__call__
        nn.Embedding.__call__ = lambda self, x: embedding_call(self, x).astype(mx.float32)
        from mlx_audio.tts.models.qwen3_tts.speech_tokenizer import Qwen3TTSSpeechTokenizer
        raw = mx.load(str(Path(snapshot) / "speech_tokenizer/model.safetensors"))
        used = {k: v for k, v in raw.items() if k.startswith("decoder.")}
        strict_load(model.speech_tokenizer, Qwen3TTSSpeechTokenizer.sanitize(used), "waveform decoder (F32 oracle)")
        meta["oracle"] = {"talker_predictor": "BF16 checkpoint weights promoted to FP32 in every op (FP32 activations; embeddings cast)",
                          "codec": "decoder reloaded from its F32 checkpoint", "seams": "none (BF16 rounding boundaries do not apply)"}
    return model, meta


def install_944(model):
    import importlib.util
    from collections import Counter
    from types import SimpleNamespace
    import mlx.core as mx
    import mlx.nn as nn
    if sha256(KERNEL) != KERNEL_SHA256:
        raise RuntimeError("kernel_944fd18d.py differs from 944fd18d")
    spec = importlib.util.spec_from_file_location("final_predictor_mlp", KERNEL)
    kernel = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(kernel)
    modules = dict(model.named_modules())
    names = [n for n in modules if n.startswith("talker.code_predictor.") and n.endswith(".mlp")]
    if len(names) != 5:
        raise RuntimeError(f"Expected five Predictor MLPs, found {names}")

    class FinalMLP(nn.Module):           # final_trial.py FinalMLP: M=1 prepared row4 kernel, M=2 run(), else reference
        def __init__(self, reference):
            super().__init__()
            self.reference = reference
            weights = (reference.gate_proj.weight, reference.up_proj.weight, reference.down_proj.weight)
            probe = mx.zeros((1, 1, 1024), dtype=mx.bfloat16)
            m1, prepared, keywords = kernel.prepare_benchmark(probe, *weights)
            if keywords or prepared[0] is not probe:
                raise ValueError("Unexpected prepared-call ABI")
            self._state = SimpleNamespace(m1=m1, m1_args=prepared[1:], weights=weights, calls=Counter())

        def __call__(self, x):
            s = self._state
            if x.dtype == mx.bfloat16 and x.shape == (1, 1, 1024):
                s.calls["M1"] += 1
                return s.m1(x, *s.m1_args)
            if x.dtype == mx.bfloat16 and x.shape == (1, 2, 1024):
                s.calls["M2"] += 1
                return kernel.run(x, *s.weights)
            s.calls[f"fallback{tuple(x.shape)}"] += 1
            return self.reference(x)
    from mlx.utils import tree_unflatten
    model.update_modules(tree_unflatten([(n, FinalMLP(modules[n])) for n in names]))
    return {"kernel": str(KERNEL.relative_to(ROOT)), "sha256": KERNEL_SHA256, "sites": names}


class GpuSampler:
    """ioreg IOAccelerator "Device Utilization %" every 0.25 s (no sudo; the desktop's own share is in the idle sample)."""

    def __init__(self):
        import threading
        self.samples, self._stop, self._lock = [], threading.Event(), threading.Lock()
        self._t = threading.Thread(target=self._run, daemon=True)

    @staticmethod
    def read():
        out = subprocess.run(["/usr/sbin/ioreg", "-r", "-c", "IOAccelerator", "-d", "1"], capture_output=True, text=True).stdout
        m = re.search(r'"Device Utilization %"=(\d+)', out)
        return int(m.group(1)) if m else None

    def _run(self):
        while not self._stop.is_set():
            v = self.read()
            with self._lock:
                self.samples.append((time.time(), v))
            self._stop.wait(0.25)

    def start(self):
        self._t.start()
        return self

    def window(self, t0, t1):
        with self._lock:
            xs = [v for t, v in self.samples if t0 <= t <= t1 and v is not None]
        return {"mean_pct": sum(xs) / len(xs) if xs else None, "n": len(xs)}

    def stop(self):
        self._stop.set()
        self._t.join(timeout=2)


def capture_unit_inputs(model, frames):
    """Record the inputs of the five Predictor MLPs (post-norm activations, M = 1 and M = 2) for the first `frames`
    frames: the unit cases of the Graft adapter. Returns (recorder dict, restore function)."""
    import mlx.core as mx
    import numpy as np
    modules = dict(model.named_modules())
    names = [n for n in modules if n.startswith("talker.code_predictor.") and n.endswith(".mlp")]
    rec = {n: [] for n in names}
    state = {"calls": 0, "limit": frames * 15 * len(names)}
    originals = {n: modules[n] for n in names}
    from mlx.utils import tree_unflatten
    import mlx.nn as nn

    class Wrap(nn.Module):
        def __init__(self, orig, name):
            super().__init__()
            self.orig, self._name = orig, name

        def __call__(self, x):
            if state["calls"] < state["limit"]:
                rec[self._name].append(np.array(x.astype(mx.float32)))
                state["calls"] += 1
            return self.orig(x)
    model.update_modules(tree_unflatten([(n, Wrap(modules[n], n)) for n in names]))

    def restore():
        model.update_modules(tree_unflatten([(n, originals[n]) for n in names]))
    return rec, state, restore


def collect(args):
    import mlx.core as mx
    import numpy as np
    from .contract import read_suite
    from .mlx.generate import generate, prepare
    mx.set_default_device(mx.gpu)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=False)
    suite = read_suite(args.suite)
    before = host_state()
    t0 = time.perf_counter()
    model, meta = load_arm(args.arm, args.snapshot, args.checkpoint_manifest, args.upstream_manifest)
    mx.synchronize()
    load_s = time.perf_counter() - t0
    cases = [c for c in suite["cases"] if args.case in ("all", c["id"])]
    if args.arm == "fp32":
        embeds, _ = prepare(model, cases[0])
        _, hidden = model.talker(embeds, cache=model.talker.make_cache())
        if embeds.dtype != mx.float32 or hidden.dtype != mx.float32:
            raise RuntimeError(f"oracle is not FP32: embeds {embeds.dtype}, hidden {hidden.dtype}")
        meta["oracle"]["dtype_audit"] = {"embeds": str(embeds.dtype), "talker_hidden": str(hidden.dtype)}
    gpu = None
    if args.sample_gpu:
        idle = GpuSampler().start()
        time.sleep(5)
        idle.stop()
        gpu = GpuSampler().start()
        meta["gpu_idle_before_run"] = idle.window(0, time.time() + 1)
    rows = []
    for case in cases:
        rec = None
        if args.capture_unit:
            rec, rec_state, restore = capture_unit_inputs(model, args.capture_unit)
        teacher = None
        if args.mode == "teacher":
            codes = np.load(Path(args.originals) / case["id"] / "codes.npy")
            teacher = np.concatenate([codes, np.full((1, 16), EOS, dtype=codes.dtype)]).astype(np.int32)
        mx.synchronize()
        start, h0 = time.perf_counter(), host_state()
        e0 = time.time()
        r = generate(model, case, suite["generation"], profile=args.profile, teacher=teacher, capture_logits=args.mode == "teacher")
        mx.synchronize()
        wall = time.perf_counter() - start
        d = out / case["id"]
        d.mkdir()
        if rec is not None:
            restore()
            np.savez(d / "unit_inputs.npz", **{f"{n.split('.')[-2]}_{i}": x for n, xs in rec.items() for i, x in enumerate(xs)})
        codes = np.array(r["codes"])[0].astype(np.int32)
        np.save(d / "codes.npy", codes)
        np.save(d / "waveform.npy", r["audio_host"].astype(np.float32))
        if args.mode == "teacher":
            np.save(d / "talker_logits.npy", np.array(mx.concatenate(r["talker_logits"], axis=0)).astype(np.float32))
            np.save(d / "predictor_logits.npy", np.array(mx.concatenate(r["predictor_logits"], axis=0)).astype(np.float32))
        md = r["metadata"]
        row = {"case": case["id"], "finish_reason": md["finish_reason"], "frames": md["codec_frames"], "tokens": r["tokens"],
               "wall_s": wall, "audio_s": md["duration_seconds"], "phase_seconds": md["phase_seconds"], "peak_mlx_bytes": md["peak_mlx_bytes"],
               "host_before": h0, "host_after": host_state()}
        row["swapouts"] = row["host_after"]["swapouts"] - h0["swapouts"]
        if gpu is not None:
            row["gpu_busy"] = gpu.window(e0, time.time())
        import resource
        row["max_rss_bytes"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        (d / "result.json").write_text(json.dumps(row, indent=1, ensure_ascii=False))
        rows.append(row)
        print(json.dumps({k: row[k] for k in ("case", "finish_reason", "frames", "wall_s", "swapouts")}), flush=True)
    if args.arm == "k944":
        meta["candidate"]["calls"] = {n: dict(m._state.calls) for n, m in dict(model.named_modules()).items() if hasattr(m, "_state")}
    if gpu is not None:
        gpu.stop()
    after = host_state()
    run = {"arm": args.arm, "profile": args.profile, "mode": args.mode, "load_s": load_s, "host_before": before, "host_after": after,
           "swapouts": after["swapouts"] - before["swapouts"], "originals": args.originals, "cases": rows,
           "chip": subprocess.run(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.strip(),
           "source_sha256": {p.name: sha256(p) for p in sorted(Path(__file__).parent.glob("*.py"))},
           "provenance": {k: meta[k] for k in ("upstream_revision", "execution_precision", "reference_seams", "candidate", "oracle", "gpu_idle_before_run") if k in meta}}
    run["swapout_flagged"] = run["swapouts"] > SWAPOUT_FLAG_PAGES
    run["contended"] = max(before["load"][0], after["load"][0]) > 4.0
    (out / "run.json").write_text(json.dumps(run, indent=1, ensure_ascii=False, default=str))


# --- judge (CPU, NumPy) -------------------------------------------------------------------------------------------
def softmax(z):
    import numpy as np
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def talker_mask(n_steps, vocab=3072):
    import numpy as np
    mask = np.zeros((n_steps, vocab), dtype=bool)
    mask[:, vocab - 1024:] = True
    mask[:, EOS] = False
    mask[:min(2, n_steps), EOS] = True
    return mask


def probs(logits, mask=None):
    import numpy as np
    z = logits.astype(np.float64)
    if mask is not None:
        z = np.where(mask, -np.inf, z)
    return softmax(z)


def decisions(po, ps, pc):
    """Per-decision stock and candidate labels, stock margin, drifts (max abs probability difference)."""
    import numpy as np
    top2 = np.sort(ps, axis=-1)[:, -2:]
    o2 = np.sort(po, axis=-1)[:, -2:]
    return {"oracle": po.argmax(-1), "stock": ps.argmax(-1), "cand": pc.argmax(-1), "m_stock": top2[:, 1] - top2[:, 0],
            "m_oracle": o2[:, 1] - o2[:, 0],
            "e_stock": np.abs(ps - po).max(-1), "e_cand": np.abs(pc - po).max(-1), "d_cand_stock": np.abs(pc - ps).max(-1)}


def judge_stage(d, budget=BUDGET):
    import numpy as np
    changed = d["cand"] != d["stock"]
    # drift scale of the accepted implementation in this case and stage: the p99 of stock's drift from the oracle
    D = float(np.percentile(d["e_stock"], 99))
    allowed = (d["m_stock"] / 2 <= budget * D) | (d["cand"] == d["oracle"])
    confident = np.flatnonzero(changed & ~allowed)
    per_decision = np.flatnonzero(changed & (d["m_stock"] / 2 > budget * d["e_stock"]) & (d["cand"] != d["oracle"]))
    inconsistent = np.flatnonzero(changed & (d["d_cand_stock"] < d["m_stock"] / 2 - 1e-12))
    # arithmetic check: stock can disagree with the oracle only where its drift reaches half its own margin
    s_inconsistent = np.flatnonzero((d["stock"] != d["oracle"]) & (d["e_stock"] < d["m_stock"] / 2 - 1e-12))
    st = lambda e: {"mean": float(e.mean()), "p99": float(np.percentile(e, 99)), "max": float(e.max())}
    es, ec = st(d["e_stock"]), st(d["e_cand"])
    over = {k: ec[k] / es[k] for k in ("mean", "p99") if es[k] > 0 and ec[k] > budget * es[k]}
    return {"decisions": int(len(changed)), "stock_top1_vs_oracle": float(np.mean(d["stock"] == d["oracle"])),
            "cand_top1_vs_oracle": float(np.mean(d["cand"] == d["oracle"])), "changed_vs_stock": int(changed.sum()),
            "changed_toward_oracle": int((changed & (d["cand"] == d["oracle"])).sum()), "confident_changes": confident.tolist(),
            "inconsistent_changes": inconsistent.tolist(), "drift_scale_p99": D, "confident_margin": 2 * budget * D,
            "diagnostic_per_decision_changes": per_decision.tolist(),
            "stock_disagrees_oracle": int((d["stock"] != d["oracle"]).sum()),
            "stock_disagree_max_oracle_margin": float(max([0.0] + [float(x) for x in d["m_oracle"][d["stock"] != d["oracle"]]])) if "m_oracle" in d else None,
            "stock_drift": es, "cand_drift": ec, "drift_over_budget": over,
            "stock_inconsistent": s_inconsistent.tolist(),
            "passed": not confident.size and not inconsistent.size and not over}


def e2e_check(folder):
    import numpy as np
    out = {}
    for d in sorted(p for p in Path(folder).iterdir() if p.is_dir()):
        r = json.loads((d / "result.json").read_text())
        codes, wav = np.load(d / "codes.npy"), np.load(d / "waveform.npy")
        out[d.name] = {"natural_eos": r["finish_reason"] == "eos", "frames": r["frames"], "codes_in_range": bool(((codes >= 0) & (codes < VOCAB_CODES)).all()),
                       "finite": bool(np.isfinite(wav).all()), "nonzero": bool(np.abs(wav).max() > 0), "unclipped": bool(np.abs(wav).max() < 1.0),
                       "codes": codes, "tokens": r["tokens"]}
        out[d.name]["valid"] = all(out[d.name][k] for k in ("natural_eos", "codes_in_range", "finite", "nonzero", "unclipped"))
    return out


def judge(args):
    import numpy as np
    origin = e2e_check(args.originals)
    stock_ok = all(v["valid"] for v in origin.values()) and len(origin) == 8
    report = {"rule": __doc__.split("Rule (`judge`")[1].split("\n    python")[0], "budget": BUDGET,
              "stock_e2e": {k: {x: v[x] for x in ("natural_eos", "frames", "valid")} for k, v in origin.items()}, "stock_e2e_valid": stock_ok,
              "cases": {}, "codec": {}}
    for case in sorted(origin):
        row = {}
        for stage, f in (("talker", "talker_logits.npy"), ("predictor", "predictor_logits.npy")):
            lo, ls, lc = (np.load(Path(x) / case / f) for x in (args.oracle, args.stock, args.candidate))
            mask = talker_mask(len(lo), lo.shape[1]) if stage == "talker" else None
            row[stage] = judge_stage(decisions(probs(lo, mask), probs(ls, mask), probs(lc, mask)))
        wo, ws, wc = (np.load(Path(x) / case / "waveform.npy").astype(np.float64) for x in (args.oracle, args.stock, args.candidate))
        rel = lambda a: float(np.linalg.norm(a - wo) / (np.linalg.norm(wo) + 1e-30))
        report["codec"][case] = {"stock_rel_l2": rel(ws), "cand_rel_l2": rel(wc), "cand_equals_stock": bool(np.array_equal(ws, wc)),
                                 "passed": bool(np.array_equal(ws, wc) or rel(wc) <= BUDGET * rel(ws))}
        report["cases"][case] = row
    if args.candidate_e2e:
        cand = e2e_check(args.candidate_e2e)
        report["candidate_e2e"] = {}
        for k, v in cand.items():
            o = origin[k]
            same = v["codes"].shape == o["codes"].shape and bool(np.array_equal(v["codes"], o["codes"]))
            first = None
            if not same:
                n = min(len(v["codes"]), len(o["codes"]))
                diff = np.flatnonzero((v["codes"][:n] != o["codes"][:n]).any(-1))
                first = int(diff[0]) if diff.size else n
            report["candidate_e2e"][k] = {"valid": v["valid"], "natural_eos": v["natural_eos"], "frames": v["frames"], "stock_frames": o["frames"],
                                          "codes_equal_stock": same, "first_differing_frame": first}
        report["candidate_exact"] = all(x["codes_equal_stock"] for x in report["candidate_e2e"].values())
        report["candidate_e2e_valid"] = all(x["valid"] for x in report["candidate_e2e"].values())
    teacher_ok = all(s["passed"] for c in report["cases"].values() for s in c.values()) and all(c["passed"] for c in report["codec"].values())
    report["stock_consistent"] = all(not s["stock_inconsistent"] for c in report["cases"].values() for s in c.values())
    report["verdict"] = ("stock fails: stop" if not (stock_ok and report["stock_consistent"]) else
                         "candidate fails" if not teacher_ok or not report.get("candidate_e2e_valid", True) else
                         "passed (exact)" if report.get("candidate_exact") else
                         "passed numerics; codes differ from stock: audio review required" if "candidate_e2e" in report else "passed teacher-forced numerics")
    Path(args.out).write_text(json.dumps(report, indent=1, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o)))
    print(json.dumps({"verdict": report["verdict"], "stock_e2e_valid": stock_ok}))


def main():
    import argparse
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect")
    c.add_argument("--arm", choices=["stock", "fp32", "k944"], required=True)
    c.add_argument("--mode", choices=["e2e", "teacher"], required=True)
    c.add_argument("--originals")
    c.add_argument("--out", required=True)
    c.add_argument("--case", default="all")
    c.add_argument("--profile", action="store_true", help="synchronized phase timing (generate(profile=True))")
    c.add_argument("--capture-unit", type=int, default=0, help="save the Predictor MLP inputs of the first N frames per case")
    c.add_argument("--sample-gpu", action="store_true", help="sample ioreg GPU utilization during each case")
    c.add_argument("--suite", default=str(Path(__file__).parent / "testdata/utterances.json"))
    c.add_argument("--snapshot", required=True)
    c.add_argument("--checkpoint-manifest", default=str(TARGET / "checkpoint-manifest.json"))
    c.add_argument("--upstream-manifest", default=str(TARGET / "mlx-upstream-manifest.json"))
    j = sub.add_parser("judge")
    for k in ("--originals", "--oracle", "--stock", "--candidate", "--out"):
        j.add_argument(k, required=True)
    j.add_argument("--candidate-e2e")
    a = p.parse_args()
    collect(a) if a.cmd == "collect" else judge(a)


if __name__ == "__main__":
    main()
