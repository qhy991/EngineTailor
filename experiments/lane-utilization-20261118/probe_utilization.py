#!/usr/bin/env python3
"""第 117 轮 / #521 — qwen3-06b 与 qwen-image21 VAE decode 的 MLX 利用率普查。

Pre-registration: experiments/lane-utilization-20261118/PLAN.md (committed before
any measurement).  Denominators are the already-measured #488 M4 ceilings and
are NOT re-measured here.  The script reuses #488's timing / section / scoring
helpers so the accounting stays identical.

Run under both Metal locks from the repo root:

    python -m orchestrate.lock_run \
      --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock -- \
      /Users/haiyan-mini/Agent4Kernel/clef-m4-env/bin/python \
      experiments/lane-utilization-20261118/probe_utilization.py \
      --out /tmp/lane117/census.json --budget-s 1500

`--device cpu` is for harness validation only; it skips the lock/GPU precheck and
its numbers are not utilization results.  `census.json` is written outside Git.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path

import mlx.core as mx

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from orchestrate.lock_run import inherited_lock_fds  # noqa: E402

PLAN = "experiments/lane-utilization-20261118/PLAN.md"
OLD = ROOT / "experiments/mlx-op-utilization-20261117/probe_ops.py"
LOCKS = (
    "/tmp/enginetailor-metal.lock",
    str(Path("~/.cache/enginetailor/metal-measure.lock").expanduser()),
)

# #488 measured ceilings on this exact M4 / macOS 27.0.1 / MLX 0.32.3 host.
# PLAN section 1: do not re-measure while the machine identity is unchanged.
CEILINGS = {
    "compute_matmul_bf16": [
        {"shape": [4096, 4096, 4096], "tflops": 3.6250},
        {"shape": [2304, 4096, 4096], "tflops": 3.6172},
        {"shape": [1024, 4096, 4096], "tflops": 3.6266},
        {"shape": [8192, 8192, 8192], "tflops": 3.5811},
    ],
    "stream_rw": [
        {"mb": 4, "gbs": 32.1},
        {"mb": 16, "gbs": 56.7},
        {"mb": 64, "gbs": 81.3},
        {"mb": 256, "gbs": 91.4},
        {"mb": 512, "gbs": 93.6},
        {"mb": 1024, "gbs": 96.7},
    ],
    "stream_read": [
        {"mb": 1024, "gbs": 101.7},
    ],
    "C_compute_tflops": 3.6266,
    "C_bw_rw_gbs": 96.7,
    "C_bw_read_gbs": 101.7,
    "stream_rw_plateaued": False,
    "stream_rw_top_two_gap": 0.032,
    "stream_rw_plateau_note": (
        "reused #488: 512 MB -> 1 GiB still differs by 3.2%, so C_bw_rw is a "
        "LOWER bound and every bandwidth utilization is an UPPER bound"
    ),
    "AI_star_flop_per_byte": 3.6266e12 / (96.7e9),
    "source": "runs/mlx-op-utilization-20261117/RESULT.md sections 1.2-1.4",
    "reuse_rule": (
        "PLAN section 1: machine is the same M4 / 16 GiB / macOS 27.0.1 "
        "(26A434) / MLX 0.32.3 as #488, so the instruction is not to re-measure "
        "the ceilings"
    ),
}
FLOOR = {
    "t_floor_ms": 0.1007,
    "shape_span_ms": 0.0155,
    "shape_independent": True,
    "source": "runs/mlx-op-utilization-20261117/RESULT.md section 1.2",
    "caveat": "floor-subtracted utilization is an UPPER bound",
}


def load_census488():
    spec = importlib.util.spec_from_file_location("census488", OLD)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


class Census117:
    """Thin wrapper around #488's Census so the reproducible 488 file stays frozen."""

    def __init__(self, base, budget_s, reps, *, device):
        self.C = base.Census(budget_s, reps)
        self.C.ceilings = CEILINGS
        self.C.floor = FLOOR
        self.device = device
        self.precheck = {}
        self.only = set()

    def section(self, name, body):
        if self.only and not any(name == o or name.startswith(o) for o in self.only):
            return
        self.C.section(name, body)

    def cell(self, op, shape, source, phase, call, *, flops, rbytes,
             rung, reps=None, note="", lane=""):
        self.C.cell(op, shape, source, phase, call, flops=flops, rbytes=rbytes,
                    reps=reps, note=note)
        row = self.C.cells[-1]
        row["rung"] = rung
        row["lane"] = lane
        return row

    def dump(self, path):
        out = self.C.dump(path)
        out["issue"] = 521
        out["round"] = 117
        out["plan"] = PLAN
        out["precheck"] = self.precheck
        out["lanes"] = {
            "qwen3-06b-m4-bf16": "Qwen3-0.6B BF16 on M4; standard/ctx/realqa workloads",
            "qwen-image21-vae-decode": "Qwen-Image-2.1 VAE decoder on M4",
            "qwen3-asr-17b-m2-bf16": "NOT MEASURED: target hardware is Apple M2, this host is M4",
            "qwen3-tts-12b-m1pro": "NOT MEASURED: target hardware is Apple M1 Pro, this host is M4",
        }
        with open(path, "w") as fh:
            json.dump(out, fh, indent=1)
        return out


def _sh(argv):
    try:
        return subprocess.run(argv, capture_output=True, text=True).stdout.strip()
    except Exception:
        return ""


def competing_gpu_clients():
    pattern = ("metal_text_probe|lfm3-bucket-window|ef3_round|probe_ops.py|"
               "apxinf_model|metal_lfm3|cargo test")
    try:
        proc = subprocess.run(["pgrep", "-fl", pattern], capture_output=True,
                              text=True)
    except Exception:
        return []
    lines = []
    for line in proc.stdout.splitlines():
        if any(token in line for token in (
            "probe_utilization.py", "pgrep", "bash -c",
            "orchestrate.lock_run", "python -m orchestrate",
        )):
            continue
        lines.append(line)
    return lines


def make_precheck(device):
    pc = {
        "when": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "load": list(os.getloadavg()),
        "cpu": _sh(["/usr/sbin/sysctl", "-n", "machdep.cpu.brand_string"]),
        "memsize": _sh(["/usr/sbin/sysctl", "-n", "hw.memsize"]),
        "os": platform.mac_ver()[0],
        "build": _sh(["/usr/bin/sw_vers", "-buildVersion"]),
        "mlx": mx.__version__,
        "device": device,
        "swap_mb": _sh(["/usr/sbin/sysctl", "-n", "vm.swapusage"]),
        "disk": _sh(["/bin/df", "-h", "/"]).splitlines()[-1:],
        "locks": list(LOCKS),
    }
    if device == "cpu":
        pc["skipped"] = "CPU harness validation: lock/GPU precheck not applicable"
        return pc
    fds = inherited_lock_fds(list(LOCKS))
    pc["lock_fds"] = list(fds)
    pc["locks_held"] = len(fds) == 2
    pc["competing"] = competing_gpu_clients()
    failures = []
    if not pc["locks_held"]:
        failures.append("both Metal lock descriptors are not inherited")
    if pc["load"][0] >= 4.0:
        failures.append(f"1-min load {pc['load'][0]:.2f} >= 4.0")
    if pc["competing"]:
        failures.append(f"competing GPU client(s): {pc['competing']}")
    if pc["cpu"] != "Apple M4":
        failures.append(f"CPU changed: {pc['cpu']}")
    if pc["memsize"] != "17179869184":
        failures.append(f"memory changed: {pc['memsize']}")
    if pc["build"] != "26A434":
        failures.append(f"OS build changed: {pc['build']}")
    if pc["mlx"] != "0.32.3":
        failures.append(f"MLX changed: {pc['mlx']}")
    pc["failures"] = failures
    pc["passed"] = not failures
    return pc


# ------------------------------------------------------------------ qwen3 ----

Q3 = "qwen3-06b-m4-bf16"
Q3_SRC = "Qwen/Qwen3-0.6B c1899de / targets/qwen3-06b-m4-{bf16,bf16-ctx,bf16-realqa-v1}"


def sec_qwen3(C, base):
    _mk = base._mk

    def gemm():
        for op, k, n, rungs, reps in [
            ("gemm.bf16.qkv", 1024, 4096, [64, 128, 256, 512, 1024], 31),
            ("gemm.bf16.gate_up", 1024, 6144, [64, 128, 256, 512, 1024], 31),
            ("gemm.bf16.down", 3072, 1024, [64, 128, 256, 512, 1024], 31),
        ]:
            w = _mk((n, k))
            for m in rungs:
                x = _mk((m, k), seed=7)
                C.cell(op, f"M{m}xK{k}xN{n}", Q3_SRC, "prefill",
                       lambda x=x, w=w: x @ w.T,
                       flops=2.0 * m * k * n,
                       rbytes=(m * k + k * n + m * n) * 2,
                       rung=m, reps=9 if m == 1024 else reps,
                       note="dense BF16 projection, no bias", lane="qwen3-06b")
                del x
            del w
            mx.clear_cache()

    C.section("qwen3.gemm", gemm)

    def gemv():
        for op, n, k_rungs in [
            ("gemv.bf16.proj", 6144, [512, 1024, 2048, 3072, 4096]),
            ("gemv.bf16.lm_head", 151936, [256, 512, 1024, 2048]),
        ]:
            for k in k_rungs:
                w = _mk((n, k))
                x = _mk((1, k), seed=7)
                C.cell(op, f"M1xK{k}xN{n}", Q3_SRC, "decode",
                       lambda x=x, w=w: x @ w.T,
                       flops=2.0 * 1 * k * n,
                       rbytes=(1 * k + k * n + 1 * n) * 2,
                       rung=k, lane="qwen3-06b",
                       note="M=1 decode projection; weight stream")
                del w, x
                mx.clear_cache()

    C.section("qwen3.gemv", gemv)

    def sdpa_prefill():
        for t in (512, 1024, 2048, 4096, 16384):
            b, h, hk, d = 1, 16, 8, 128
            q = _mk((b, h, t, d))
            k = _mk((b, hk, t, d), seed=5)
            v = _mk((b, hk, t, d), seed=9)
            C.cell("sdpa.prefill.d128.gqa", f"H16/kv8 T{t} D128 causal",
                   Q3_SRC, "prefill",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=d ** -0.5, mask="causal"),
                   flops=4.0 * b * h * t * t * d * 0.5,
                   rbytes=(2 * b * h * t * d + 2 * b * hk * t * d) * 2,
                   rung=t, reps=5 if t == 16384 else 9,
                   note="causal: FLOP over the lower triangle only",
                   lane="qwen3-06b")
            del q, k, v
            mx.clear_cache()

    C.section("qwen3.sdpa_prefill", sdpa_prefill)

    def sdpa_decode():
        for tkv in (512, 1024, 2048, 4096, 16384):
            b, h, hk, d = 1, 16, 8, 128
            q = _mk((b, h, 1, d))
            k = _mk((b, hk, tkv, d), seed=5)
            v = _mk((b, hk, tkv, d), seed=9)
            C.cell("sdpa.decode.d128.gqa", f"H16/kv8 Tkv{tkv} D128",
                   Q3_SRC, "decode",
                   lambda q=q, k=k, v=v: mx.fast.scaled_dot_product_attention(
                       q, k, v, scale=d ** -0.5),
                   flops=4.0 * b * h * 1 * tkv * d,
                   rbytes=(2 * b * hk * tkv * d + 2 * b * h * d) * 2,
                   rung=tkv, lane="qwen3-06b",
                   note="q_len=1: KV read dominates")
            del q, k, v
            mx.clear_cache()

    C.section("qwen3.sdpa_decode", sdpa_decode)

    def norm():
        d = 1024
        w = _mk((d,))
        for t in (1, 8, 64, 512, 2048, 16384):
            x = _mk((t, d), seed=3)
            C.cell("rms_norm.hidden", f"T{t}xD{d}", Q3_SRC,
                   "decode" if t == 1 else "prefill",
                   lambda x=x, w=w: mx.fast.rms_norm(x, w, 1e-6),
                   flops=0, rbytes=(2 * t * d + d) * 2,
                   rung=t, lane="qwen3-06b")
            del x
        del w
        for h, op in [(16, "rms_norm.qk.h16"), (8, "rms_norm.qk.h8")]:
            wq = _mk((128,))
            for t in (1, 64, 512, 2048, 16384):
                x = _mk((1, t, h, 128), seed=3)
                C.cell(op, f"B1 T{t} H{h} D128", Q3_SRC,
                       "decode" if t == 1 else "prefill",
                       lambda x=x, wq=wq: mx.fast.rms_norm(x, wq, 1e-6),
                       flops=0, rbytes=(2 * t * h * 128 + 128) * 2,
                       rung=t, lane="qwen3-06b",
                       note="Qwen3 q_norm/k_norm")
                del x
            del wq
        mx.clear_cache()

    C.section("qwen3.norm", norm)

    def rope():
        for t in (1, 64, 512, 2048, 16384):
            x = _mk((1, 16, t, 128), seed=3)
            C.cell("rope.d128", f"H16 T{t} D128", Q3_SRC,
                   "decode" if t == 1 else "prefill",
                   lambda x=x: mx.fast.rope(
                       x, 128, traditional=False, base=1_000_000.0,
                       scale=1.0, offset=0),
                   flops=0, rbytes=2 * x.size * 2,
                   rung=t, lane="qwen3-06b")
            del x
        mx.clear_cache()

    C.section("qwen3.rope", rope)

    def elementwise():
        for op, d in [("elem.silu", 3072), ("elem.add", 1024)]:
            for t in (1, 64, 512, 2048, 16384):
                x = _mk((t, d), seed=3)
                y = _mk((t, d), seed=4) if op == "elem.add" else None
                if op == "elem.silu":
                    call = lambda x=x: x * mx.sigmoid(x)
                    rbytes = 2 * t * d * 2
                else:
                    call = lambda x=x, y=y: x + y
                    rbytes = 3 * t * d * 2
                C.cell(op, f"T{t}xD{d}", Q3_SRC,
                       "decode" if t == 1 else "prefill",
                       call, flops=0, rbytes=rbytes,
                       rung=t, lane="qwen3-06b")
                del x
                if y is not None:
                    del y
        mx.clear_cache()

    C.section("qwen3.elementwise", elementwise)

    def gather():
        v, d = 151936, 1024
        w = _mk((v, d))
        for l in (1, 8, 64, 512, 2048):
            idx = mx.random.randint(0, v, (l,)).astype(mx.int32)
            mx.eval(idx)
            C.cell("embed.gather", f"L{l} V{v} D{d}", Q3_SRC,
                   "decode" if l == 1 else "prefill",
                   lambda w=w, idx=idx: w[idx],
                   flops=0, rbytes=2 * l * d * 2,
                   rung=l, lane="qwen3-06b",
                   note="ideal traffic = selected rows read + written")
            del idx
        del w
        mx.clear_cache()

    C.section("qwen3.gather", gather)

    def transpose():
        for t in (512, 1024, 4096, 16384):
            x = _mk((1, 16, t, 128), seed=3)
            C.cell("transpose.bhtd", f"B1 H16 T{t} D128", Q3_SRC,
                   "prefill",
                   lambda x=x: mx.contiguous(mx.transpose(x, (0, 2, 1, 3))),
                   flops=0, rbytes=2 * x.size * 2,
                   rung=t, lane="qwen3-06b")
            del x
        mx.clear_cache()

    C.section("qwen3.transpose", transpose)


# --------------------------------------------------------------- VAE ops ----

VAE = "qwen-image21-vae-decode"
VAE_SRC = "qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1 / mflux f0bf9cf Qwen-Image-2.1 VAE"
BF = mx.bfloat16


def _conv3x3(C, base, x_shape, co, ci, rung, lane=VAE):
    _mk = base._mk
    w = _mk((co, 3, 3, ci))
    x = _mk(x_shape)
    n, h, wd, cin = x_shape
    C.cell("vae.conv3x3", f"N{n} {h}x{wd} C{cin}->{co}", VAE_SRC, "decode",
           lambda x=x, w=w: mx.conv2d(x, w, stride=1, padding=1),
           flops=2.0 * n * h * wd * co * ci * 9,
           rbytes=(n * h * wd * ci + co * ci * 9 + n * h * wd * co) * 2,
           rung=rung, reps=9 if h * wd >= 256 * 256 else 15,
           note="NHWC, OHWI weight, stride 1, padding 1", lane=lane)
    del x, w
    mx.clear_cache()


def _conv1x1(C, base, x_shape, co, ci, rung, lane=VAE):
    _mk = base._mk
    w = _mk((co, 1, 1, ci))
    x = _mk(x_shape)
    n, h, wd, cin = x_shape
    C.cell("vae.conv1x1", f"N{n} {h}x{wd} C{cin}->{co}", VAE_SRC, "decode",
           lambda x=x, w=w: mx.conv2d(x, w, stride=1, padding=0),
           flops=2.0 * n * h * wd * co * ci,
           rbytes=(n * h * wd * ci + co * ci + n * h * wd * co) * 2,
           rung=rung, reps=15, note="NHWC, OHWI 1x1 weight", lane=lane)
    del x, w
    mx.clear_cache()


def _channel_norm(x, gamma):
    c = x.shape[1]
    value = x.astype(mx.float32)
    norm = mx.maximum(mx.sqrt(mx.sum(value * value, axis=1, keepdims=True)),
                      1e-12)
    value = value / norm
    return (value * (float(c) ** 0.5) * gamma[None, :, None, None]).astype(x.dtype)


def _dup_up(x, out_channels, factor_t=2, factor_s=2):
    b, c, h, w = x.shape
    factor = factor_t * factor_s * factor_s
    repeats = out_channels * factor // c
    x = mx.repeat(x, repeats, axis=1)
    x = x.reshape(b, out_channels, factor_t, factor_s, factor_s, 1, h, w)
    x = mx.transpose(x, (0, 1, 5, 2, 6, 3, 7, 4))
    x = x.reshape(b, out_channels, factor_t, h * factor_s, w * factor_s)
    x = x[:, :, factor_t - 1:, :, :]
    return mx.squeeze(x, 2)


def sec_vae(C, base):
    def conv3():
        for shape, co, ci, rung in [
            ((1, 32, 32, 64), 1152, 64, 1),
            ((1, 32, 32, 1152), 1152, 1152, 2),
            ((1, 64, 64, 1152), 1152, 1152, 3),
            ((1, 64, 64, 1152), 576, 1152, 4),
            ((1, 128, 128, 576), 288, 576, 5),
            ((1, 256, 256, 288), 144, 288, 6),
            ((1, 512, 512, 144), 4, 144, 7),
            ((1, 64, 36, 1152), 1152, 1152, 8),
            ((1, 128, 72, 576), 288, 576, 9),
            ((1, 256, 144, 288), 144, 288, 10),
            ((1, 1024, 576, 144), 4, 144, 11),
        ]:
            _conv3x3(C, base, shape, co, ci, rung)

    C.section("vae.conv3x3", conv3)

    def conv1():
        for shape, co, ci, rung in [
            ((1, 32, 32, 64), 64, 64, 1),
            ((1, 32, 32, 1152), 3456, 1152, 2),
            ((1, 32, 32, 1152), 1152, 1152, 3),
            ((1, 64, 64, 1152), 576, 1152, 4),
            ((1, 128, 128, 576), 288, 576, 5),
            ((1, 256, 256, 288), 144, 288, 6),
            ((1, 1024, 576, 144), 4, 144, 7),
        ]:
            _conv1x1(C, base, shape, co, ci, rung)

    C.section("vae.conv1x1", conv1)

    def norm_silu():
        from mlx import nn
        for c, h, wd, rung in [
            (64, 32, 32, 1),
            (1152, 32, 32, 2),
            (1152, 64, 64, 3),
            (576, 128, 128, 4),
            (288, 256, 256, 5),
            (144, 512, 512, 6),
        ]:
            x = base._mk((1, c, h, wd), seed=3)
            gamma = mx.ones((c,))
            C.cell("vae.norm_silu", f"N1 C{c} {h}x{wd}", VAE_SRC, "decode",
                   lambda x=x, gamma=gamma: nn.silu(_channel_norm(x, gamma)),
                   flops=0, rbytes=2 * x.size * 2,
                   rung=rung, reps=15,
                   note="ChannelNorm (fp32) + SiLU composite; ideal 1R+1W",
                   lane=VAE)
            del x
            mx.clear_cache()
        # Mechanism diagnostics at the largest mid-block shape.
        c, h, wd = 1152, 32, 32
        x = base._mk((1, c, h, wd), seed=3)
        gamma = mx.ones((c,))
        C.cell("vae.norm_only", f"N1 C{c} {h}x{wd}", VAE_SRC, "decode",
               lambda x=x, gamma=gamma: _channel_norm(x, gamma),
               flops=0, rbytes=2 * x.size * 2,
               rung=1, reps=31,
               note="ChannelNorm alone: 1R+1W ideal, fp32 promotion in-kernel",
               lane=VAE)
        C.cell("vae.silu_only", f"N1 C{c} {h}x{wd}", VAE_SRC, "decode",
               lambda x=x: x * mx.sigmoid(x),
               flops=0, rbytes=2 * x.size * 2,
               rung=2, reps=31,
               note="SiLU alone: 1R+1W ideal", lane=VAE)
        del x
        mx.clear_cache()

    C.section("vae.norm", norm_silu)

    def attention():
        from mlx import nn
        c = 1152
        for t, h, wd, rung in [
            (256, 16, 16, 1),   # curve-only
            (576, 24, 24, 2),   # curve-only
            (1024, 32, 32, 3),  # 512x512 VAE latent
            (2304, 64, 36, 4),  # 1024x576 VAE latent
        ]:
            x = base._mk((1, c, h, wd), seed=3)
            gamma = mx.ones((c,))
            wqkv = base._mk((3 * c, 1, 1, c))
            wproj = base._mk((c, 1, 1, c))

            def call(x=x, gamma=gamma, wqkv=wqkv, wproj=wproj):
                normalized = _channel_norm(x, gamma).transpose(0, 2, 3, 1)
                b, hh, ww, cc = normalized.shape
                qkv = mx.conv2d(normalized, wqkv)
                qkv = qkv.reshape(b, hh * ww, 3, cc)
                q, k, v = qkv[:, :, 0, :], qkv[:, :, 1, :], qkv[:, :, 2, :]
                scale = 1.0 / mx.sqrt(mx.array(float(cc)))
                scores = mx.matmul(q, k.transpose(0, 2, 1)) * scale
                out = mx.matmul(mx.softmax(scores, axis=-1), v)
                out = mx.conv2d(out.reshape(b, hh, ww, cc), wproj)
                return out.transpose(0, 3, 1, 2) + x

            flops = 8.0 * t * c * c + 4.0 * t * t * c
            rbytes = (
                x.size + 3 * t * c + 4 * c * c + t * c
                + t * c + t * t + t * c
            ) * 2 + t * t * 4
            C.cell("vae.attention", f"T{t} C{c} {h}x{wd}", VAE_SRC, "decode",
                   call, flops=flops, rbytes=rbytes, rung=rung, reps=9,
                   note="exact text_mode AttentionBlock composite; bytes are "
                        "an accounting estimate, metric is TFLOPS",
                   lane=VAE)
            del x, wqkv, wproj
            mx.clear_cache()

    C.section("vae.attention", attention)

    def add():
        for c, h, wd, rung in [
            (64, 32, 32, 1), (1152, 32, 32, 2), (1152, 64, 64, 3),
            (576, 128, 128, 4), (288, 256, 256, 5), (144, 512, 512, 6),
        ]:
            x = base._mk((1, c, h, wd), seed=3)
            y = base._mk((1, c, h, wd), seed=4)
            C.cell("vae.add", f"N1 C{c} {h}x{wd}", VAE_SRC, "decode",
                   lambda x=x, y=y: x + y,
                   flops=0, rbytes=3 * x.size * 2,
                   rung=rung, reps=15, lane=VAE)
            del x, y
            mx.clear_cache()

    C.section("vae.add", add)

    def dup_up():
        for shape, co, rung in [
            ((1, 1152, 32, 32), 1152, 1),
            ((1, 1152, 64, 64), 576, 2),
            ((1, 576, 128, 128), 288, 3),
            ((1, 1152, 64, 36), 1152, 4),
        ]:
            x = base._mk(shape, seed=3)
            # out size after factor 2: 2*h, 2*w
            out_size = shape[0] * co * (shape[2] * 2) * (shape[3] * 2)
            C.cell("vae.dup_up", f"N1 C{shape[1]} {shape[2]}x{shape[3]}->C{co}",
                   VAE_SRC, "decode",
                   lambda x=x, co=co: _dup_up(x, co),
                   flops=0, rbytes=(x.size + out_size) * 2,
                   rung=rung, reps=15,
                   note="Qwen21DupUp: parameterless repeat/reshape/transpose",
                   lane=VAE)
            del x
            mx.clear_cache()

    C.section("vae.dup_up", dup_up)

    def transpose():
        for c, h, wd, rung in [
            (64, 32, 32, 1), (1152, 32, 32, 2),
            (576, 64, 64, 3), (144, 512, 512, 4),
        ]:
            x = base._mk((1, c, h, wd), seed=3)
            C.cell("vae.transpose", f"N1 C{c} {h}x{wd} NCHW->NHWC",
                   VAE_SRC, "decode",
                   lambda x=x: mx.contiguous(mx.transpose(x, (0, 2, 3, 1))),
                   flops=0, rbytes=2 * x.size * 2,
                   rung=rung, reps=15, lane=VAE)
            del x
        mx.clear_cache()

    C.section("vae.transpose", transpose)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", required=True)
    ap.add_argument("--budget-s", type=float, default=1500.0)
    ap.add_argument("--reps", type=int, default=31)
    ap.add_argument("--only", default="",
                    help="comma-separated section prefix, e.g. qwen3. or vae.")
    ap.add_argument("--device", default="gpu", choices=["gpu", "cpu"])
    ap.add_argument("--skip-precheck", action="store_true",
                    help="CPU harness only; never use for a reported measurement")
    args = ap.parse_args()

    if args.device == "cpu":
        mx.set_default_device(mx.cpu)
        print("WARNING: CPU device -- harness validation only, not a result",
              flush=True)
    elif args.skip_precheck:
        print("WARNING: --skip-precheck on GPU -- not a reportable measurement",
              flush=True)

    pc = make_precheck(args.device)
    print("precheck:", json.dumps(pc, ensure_ascii=False), flush=True)
    if args.device == "gpu" and not args.skip_precheck and not pc.get("passed"):
        print("PRECHECK FAIL: " + "; ".join(pc.get("failures", [])), flush=True)
        return 3

    base = load_census488()
    C = Census117(base, args.budget_s, args.reps, device=args.device)
    C.precheck = pc

    print(f"mlx {mx.__version__}  device {mx.default_device()}  "
          f"budget {args.budget_s:.0f}s  reps {args.reps}", flush=True)
    print(f"host at start: {base.host_snapshot()}\n", flush=True)

    only = {s for s in args.only.split(",") if s}
    C.only = only
    if not only or any(o.startswith("qwen3") for o in only):
        sec_qwen3(C, base)
    if not only or any(o.startswith("vae") for o in only):
        sec_vae(C, base)

    C.dump(args.out)
    if C.C.stopped_early:
        print(f"[budget] STOPPED EARLY at section {C.C.stopped_early}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
