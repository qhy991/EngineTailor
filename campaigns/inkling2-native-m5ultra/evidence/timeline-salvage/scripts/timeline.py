# SPDX-License-Identifier: Apache-2.0
"""TASK native-stage2-timeline-a: in-process timeline + roofline of the Stage-2 tip (e02a1307).

VERDICT (xctrace variant): BLOCKED in the worker seatbelt -- every `xctrace record` aborts
(`XRAugmentationManager resetAnalysisCoreForPreflight` assertion; "Cannot find template matching name"
for built-in templates), so this script runs with tracing disabled. MODE=prod: production env;
MODE=gpu1cb: MLX_MAX_OPS_PER_BUFFER / MLX_MAX_MB_PER_BUFFER = 1e6 set by the runner, so each eval is one
command buffer: async_eval = host encode, the following wait = GPU time.

Diagnostic only, no source change. One model process (tip default path, MTP on, depth 2):
  1. roofline micro-benchmarks (untraced): bf16 copy + sum >= 4 GiB, bf16 matmul, prefill-shaped
     routed-expert gather_qmm (real layer weights), SDPA at the e100k chunk shape; best of 5.
  2. byte / FLOP accounting from the loaded model's shapes and dtypes.
  3. phases, each once untraced then once traced (xctrace --attach <own pid>, Metal System Trace):
       a) e1k request, 256 tokens; trace starts at the first draft proposal (decode only);
       b) e100k request, 128 tokens; prefill untraced, trace starts at the first proposal;
       c) e100k prefill chunks: chunk 47 untraced, chunk 48 (S = 98304..100351) traced,
          chunk 49 untraced (overhead by interpolation).
Usage: timeline.py OUT_JSON MODEL_DIR TRACE_DIR
"""
from __future__ import annotations

import json
import os
import signal
import statistics as st
import subprocess
import sys
import threading
import time
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))

import mlx.core as mx  # noqa: E402
import mlx.nn as nn  # noqa: E402
from mlx.utils import tree_flatten  # noqa: E402

from enginetailor.models.inkling2 import native  # noqa: E402

OUT = Path(sys.argv[1])
MODEL_DIR = sys.argv[2]
TRACE_DIR = Path(sys.argv[3])
MODE = sys.argv[4] if len(sys.argv) > 4 else "prod"
# gpu1cb: a whole 1023-row prefill chunk in one command buffer fails (kIOGPUCommandBufferCallbackErrorOutOfMemory,
# first attempt, inproc-gpu1cb.log); prefill there uses 256-row chunks. Decode/verify cycles are unchanged.
PSTEP = 256 if MODE == "gpu1cb" else 2048
DEV = "/Applications/Xcode.app/Contents/Developer"
XCTRACE = DEV + "/usr/bin/xctrace"
TEMPLATE = ("/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/"
            "Contents/Templates/Metal System Trace.tracetemplate")
pc = time.perf_counter
RES: dict = {"pid": os.getpid(), "commit": "e02a1307ba8f5c3a05f3eb4457152f2e6608d42a", "mode": None,
             "env_buffer": {k: os.environ.get(k) for k in ("MLX_MAX_OPS_PER_BUFFER", "MLX_MAX_MB_PER_BUFFER")}}


def save():
    OUT.write_text(json.dumps(RES, indent=1))


def host_state():
    swap = subprocess.run(["sysctl", "-n", "vm.swapusage"], capture_output=True, text=True).stdout.strip()
    th = subprocess.run(["notifyutil", "-g", "com.apple.system.thermalpressurelevel"], capture_output=True,
                        text=True).stdout.strip()
    return {"swap": swap, "thermal": th, "t_wall": time.time()}


# ----------------------------------------------------------------------------- tracing
class Trace:
    def __init__(self, name, limit_s):
        self.name = name
        self.path = TRACE_DIR / f"{name}.trace"
        env = {k: v for k, v in os.environ.items() if k not in ("PYTHONHOME", "PYTHONPATH")}
        env["DEVELOPER_DIR"] = DEV
        self.cmd = [XCTRACE, "record", "--template", TEMPLATE, "--time-limit", f"{limit_s}s",
                    "--output", str(self.path), "--attach", str(os.getpid())]
        self.lines: list[str] = []
        self.started = threading.Event()
        t0 = time.time()
        self.p = subprocess.Popen(self.cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, env=env,
                                  bufsize=1)
        threading.Thread(target=self._read, daemon=True).start()
        ok = self.started.wait(25.0)
        time.sleep(2.0)
        self.t_record_start_wall = time.time()
        self.info = {"name": name, "cmd": self.cmd[:-1] + ["<pid>"], "start_marker_seen": ok,
                     "spawn_to_live_s": round(time.time() - t0, 3), "alive": self.p.poll() is None}
        print("TRACE start", json.dumps(self.info), flush=True)

    def _read(self):
        for line in self.p.stdout:
            self.lines.append(line.rstrip())
            if "Ctrl-C" in line or "to stop" in line.lower():
                self.started.set()
        self.started.set()

    def stop(self):
        t0 = time.time()
        self.info["t_phase_end_wall"] = t0
        if self.p.poll() is None:
            self.p.send_signal(signal.SIGINT)
        try:
            rc = self.p.wait(timeout=600)
        except subprocess.TimeoutExpired:
            self.p.kill()
            rc = "killed"
        self.info.update({"rc": rc, "finalize_s": round(time.time() - t0, 3), "stdout": self.lines[-12:],
                          "bytes": _du(self.path)})
        print("TRACE stop", json.dumps(self.info), flush=True)
        return self.info


def _du(p: Path):
    if not p.exists():
        return None
    if p.is_file():
        return p.stat().st_size
    return sum(f.stat().st_size for f in p.rglob("*") if f.is_file())


# ----------------------------------------------------------------------------- roofline
def best_of(fn, n=5, inner=1):
    mx.eval(fn())
    ts = []
    for _ in range(n):
        outs = [fn() for _ in range(inner)]
        mx.synchronize()
        t0 = pc()
        mx.eval(outs)
        mx.synchronize()
        ts.append((pc() - t0) / inner)
    return min(ts), st.median(ts)


def roofline(model):
    r = {}
    x = mx.ones((65536, 32768), mx.bfloat16)  # 2^31 elements = 4 GiB of bf16 (1-D length overflows int32)
    mx.eval(x)
    tb, tm = best_of(lambda: -x)
    r["copy_neg_bf16_4GiB"] = {"bytes_moved": 2 * x.nbytes, "best_s": tb, "median_s": tm,
                               "GBps_best": 2 * x.nbytes / tb / 1e9}
    tb, tm = best_of(lambda: mx.sum(x))
    r["sum_bf16_4GiB"] = {"bytes_moved": x.nbytes, "best_s": tb, "median_s": tm, "GBps_best": x.nbytes / tb / 1e9}
    xf = x
    tb, tm = best_of(lambda: mx.sum(xf, axis=-1))
    r["rowsum_bf16_4GiB"] = {"bytes_moved": xf.nbytes, "best_s": tb, "median_s": tm,
                             "GBps_best": xf.nbytes / tb / 1e9}
    del x, xf
    mx.clear_cache()
    # bf16 matmul, prefill-shaped (M = 2048 chunk rows, K = 2304 hidden, N = 3072 q-proj width) and a big one
    for (m, k, nn_) in ((2048, 2304, 3072), (2048, 2304, 9216), (8192, 8192, 8192)):
        a = mx.random.normal((m, k)).astype(mx.bfloat16)
        b = mx.random.normal((k, nn_)).astype(mx.bfloat16)
        mx.eval(a, b)
        tb, tm = best_of(lambda: a @ b, inner=10)
        r[f"matmul_bf16_{m}x{k}x{nn_}"] = {"flops": 2 * m * k * nn_, "best_s": tb, "median_s": tm,
                                          "TFLOPs_best": 2 * m * k * nn_ / tb / 1e12}
    # prefill-shaped routed experts, real weights (layer 0 = nvfp4, layer 20 = mxfp8): 2048 rows x 8 experts
    args = model.args.text
    H, I, E, K = args.hidden_size, args.intermediate_size, args.n_routed_experts, args.num_experts_per_tok
    for li in (0, 20):
        ex = model.layers[li].mlp.experts
        xx = (mx.random.normal((2048, H)) * 0.1).astype(mx.bfloat16)
        inds = mx.argsort(mx.random.uniform(shape=(2048, E)), axis=-1)[:, :K].astype(mx.uint32)
        w = mx.full((2048, K), 1.0 / K, mx.bfloat16)
        mx.eval(xx, inds, w)
        tb, tm = best_of(lambda: ex(xx, inds, w), inner=5)
        fl = 2048 * K * 6 * H * I
        r[f"experts_prefill_2048x8_layer{li}_{ex.w13.mode}"] = {"flops": fl, "best_s": tb, "median_s": tm,
                                                               "TFLOPs_best": fl / tb / 1e12}
    # SDPA at the e100k chunk shape (stand-in for the NAX prefill attention kernel: no rel-bias / sink)
    q = (mx.random.normal((1, 24, 2048, 128)) * 0.1).astype(mx.bfloat16)
    kk = (mx.random.normal((1, 8, 100352, 128)) * 0.1).astype(mx.bfloat16)
    vv = (mx.random.normal((1, 8, 100352, 128)) * 0.1).astype(mx.bfloat16)
    mx.eval(q, kk, vv)
    tb, tm = best_of(lambda: mx.fast.scaled_dot_product_attention(q, kk, vv, scale=128 ** -0.5), inner=3)
    fl = 4 * 24 * 2048 * 100352 * 128
    r["sdpa_q2048_kv100352_h24_kv8_d128"] = {"flops": fl, "best_s": tb, "median_s": tm,
                                             "TFLOPs_best": fl / tb / 1e12}
    del q, kk, vv
    mx.clear_cache()
    return r


def nbytes_tree(mod):
    return sum(v.nbytes for _, v in tree_flatten(mod.parameters()))


def accounting(model):
    args = model.args.text
    sched = list(model.model._schedule)
    vpl = Counter(i for i, _ in sched)
    H, I, E, K = args.hidden_size, args.intermediate_size, args.n_routed_experts, args.num_experts_per_tok
    acc = {"visits": len(sched), "visits_per_layer": dict(vpl), "layers": []}
    dense_tok = experts_tok = experts_all = 0
    dense_flop_tok = 0
    n_full = n_sliding = 0
    for i, layer in enumerate(model.layers):
        params = tree_flatten(layer.parameters())
        dense = sum(v.nbytes for k, v in params if not k.startswith("mlp.experts"))
        # matmul-shaped dense params (2-D, not experts): FLOPs per token = 2 * elements
        dense_el = sum(v.size for k, v in params if not k.startswith("mlp.experts") and v.ndim == 2)
        ex = layer.mlp.experts
        bpe = 0
        for proj in (ex.w13, ex.w2):
            for _, v in tree_flatten(proj.parameters()):
                if v.ndim >= 1 and v.shape[0] == E:
                    bpe += v.nbytes // E
        sliding = args.is_sliding(i)
        acc["layers"].append({"layer": i, "visits": vpl[i], "dense_bytes": dense, "expert_bytes_each": bpe,
                              "fmt": ex.w13.mode, "sliding": sliding})
        dense_tok += vpl[i] * dense
        dense_flop_tok += vpl[i] * 2 * dense_el
        experts_tok += vpl[i] * K * bpe
        experts_all += vpl[i] * E * bpe
        if sliding:
            n_sliding += vpl[i]
        else:
            n_full += vpl[i]
    lm = model.lm_head
    lm_bytes = nbytes_tree(lm)
    draft = getattr(model, "_et_mtp_draft", None)
    draft_bytes = 0
    if draft is not None:
        seen = set()
        for v in vars(draft).values():
            if isinstance(v, nn.Module) and id(v) not in seen and v is not model and v is not model.model:
                seen.add(id(v))
                draft_bytes += nbytes_tree(v)
    kv_tok = 2 * args.num_key_value_heads * args.head_dim * 2  # K + V, bf16, per visit per cached position
    acc.update({"dense_bytes_per_token_pass": dense_tok, "dense_matmul_flops_per_token": dense_flop_tok,
                "expert_bytes_per_token_8of128": experts_tok, "expert_bytes_all_experts_all_visits": experts_all,
                "lm_head_bytes": lm_bytes, "draft_module_bytes": draft_bytes, "kv_bytes_per_pos_per_visit": kv_tok,
                "full_attention_visits": n_full, "sliding_visits": n_sliding,
                "sliding_window": args.sliding_window_size,
                "expert_flops_per_token": len(sched) * K * 6 * H * I,
                "lm_head_flops_per_row": 2 * H * args.vocab_size})
    return acc


# ----------------------------------------------------------------------------- phases
def decode_phase(model, tok, ids, n_tokens, trace_name, limit_s):
    draft = model._et_mtp_draft
    orig = draft.propose
    holder = {"trace": None, "first": True}

    def hooked(state, anchor, **kw):
        if holder["first"]:
            holder["first"] = False
            holder["t_first_propose"] = pc()
            if trace_name:
                holder["trace"] = Trace(trace_name, limit_s)
            holder["t_after_start"] = pc()
        return orig(state, anchor, **kw)

    draft.propose = hooked
    try:
        t0 = pc()
        g = native.generate(model, tok, ids, n_tokens, prefill_step=PSTEP)
        t1 = pc()
    finally:
        del draft.propose
    info = holder["trace"].stop() if holder["trace"] else None
    cl = g.mtp["cycle_log"]
    full = [c for c in cl if c["k"] == g.mtp["depth"]]
    steady = full[1:]  # cycle 0's build includes the trace start pause
    cyc = [c["build_ms"] + c["encode_ms"] + c["wait_ms"] + c["host_ms"] for c in steady]
    pause = holder.get("t_after_start", 0) - holder.get("t_first_propose", 0)
    out = {"prompt_tokens": g.prompt_tokens, "n_tokens": len(g.tokens), "ttft_s": g.ttft_s,
           "decode_s_minus_pause": g.decode_s - pause, "trace_start_pause_s": pause,
           "tpot_ms_minus_pause": 1000 * (g.decode_s - pause) / (len(g.tokens) - 1),
           "cycles": g.mtp["cycles"], "tokens_per_cycle": g.mtp["tokens_per_cycle"],
           "accept_hist": g.mtp["accept_hist"], "steady_cycles": len(steady),
           "cycle_ms_median": st.median(cyc), "cycle_ms_mean": st.mean(cyc),
           "cycles_wall_sum_ms_all": sum(c["build_ms"] + c["encode_ms"] + c["wait_ms"] + c["host_ms"] for c in cl)
           - 1000 * pause,
           **{f"{k}_median": st.median(c[k] for c in steady) for k in ("build_ms", "encode_ms", "wait_ms", "host_ms")},
           "request_wall_s": t1 - t0, "peak_memory_gb": g.peak_memory_gb, "text_head": g.text[:160],
           "tokens_sha": __import__("hashlib").sha256(json.dumps(g.tokens).encode()).hexdigest()[:16],
           "trace": info}
    return out


def prefill_chunk_phase(model, ids, trace_name, limit_s):
    prompt = mx.array([list(ids)])
    n = prompt.shape[1]
    step = 2048
    cache = model.make_cache()
    native._reserve_kv_capacity(model, cache, n + 128)
    walls = []
    out = {"chunks": []}
    for ci, i in enumerate(range(0, n - 1, step)):
        j = min(i + step, n - 1)
        chunk = prompt[:, i:j]
        tr = None
        if ci == 48 and trace_name:
            mx.synchronize()
            tr = Trace(trace_name, limit_s)
        mx.synchronize()
        t0 = pc()
        model(chunk, cache=cache)
        tb = pc()
        mx.async_eval([c.state for c in cache])
        te = pc()
        mx.synchronize()
        w = pc() - t0
        out.setdefault("split", []).append({"i": ci, "build_s": tb - t0, "async_eval_s": te - tb, "wait_s": pc() - te})
        if tr is not None:
            out["trace"] = tr.stop()
        walls.append(w)
        out["chunks"].append({"i": ci, "start": i, "rows": j - i, "wall_s": w})
    out["chunk47_s"], out["chunk48_traced_s"], out["chunk49_s"] = walls[47], walls[48], walls[49]
    out["chunk49_rows"] = out["chunks"][49]["rows"]
    out["total_prefill_s"] = sum(walls)
    del cache
    mx.clear_cache()
    return out


def main():
    RES["mode"] = MODE
    RES["host_start"] = host_state()
    t0 = pc()
    model, tok, _ = native.load(MODEL_DIR)
    native.attach_draft(model, MODEL_DIR)
    RES["load_s"] = pc() - t0
    RES["runtime"] = {k: getattr(native, k) for k in dir(native) if k.startswith("RUNTIME_")}
    spec = json.loads((ROOT / "enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json").read_text())
    prompts = {p["id"]: native.prompt_ids(tok, [{"role": "system", "content": spec["system"]},
                                                {"role": "user", "content": spec["instruction"] + p["text"]}])
               for p in spec["prompts"]}
    RES["prompt_tokens"] = {k: len(v) for k, v in prompts.items()}
    RES["accounting"] = accounting(model)
    save()
    print("ACCOUNTING", json.dumps({k: v for k, v in RES["accounting"].items() if k != "layers"}), flush=True)
    # warm-up (untimed)
    native.generate(model, tok, prompts["e1k"], 32, prefill_step=PSTEP)
    mx.clear_cache()
    if MODE == "prod":
        RES["roofline"] = roofline(model)
        print("ROOFLINE", json.dumps(RES["roofline"]), flush=True)
        save()
    native.generate(model, tok, prompts["e1k"], 64, prefill_step=PSTEP)
    mx.clear_cache()
    ph = RES.setdefault("phases", {})
    # (a) e1k decode 256
    ph["a_e1k_untraced"] = decode_phase(model, tok, prompts["e1k"], 256, None, 0)
    mx.clear_cache()
    ph["a_e1k_repeat"] = decode_phase(model, tok, prompts["e1k"], 256, None, 0)
    mx.clear_cache()
    print("A", json.dumps({k: {kk: vv for kk, vv in v.items() if kk != "trace"} for k, v in ph.items()}), flush=True)
    save()
    # (b) e100k decode 128
    ph["b_e100k_untraced"] = decode_phase(model, tok, prompts["e100k"], 128, None, 0)
    mx.clear_cache()
    RES["host_mid"] = host_state()
    mx.clear_cache()
    save()
    # (c) e100k prefill chunk 48 (S = 98304..100351)
    if MODE == "prod":
        ph["c_e100k_prefill_chunk"] = prefill_chunk_phase(model, prompts["e100k"], None, 0)
    RES["host_end"] = host_state()
    RES["peak_memory_gb_process"] = mx.get_peak_memory() / 2 ** 30
    save()
    print("DONE", flush=True)


if __name__ == "__main__":
    main()
