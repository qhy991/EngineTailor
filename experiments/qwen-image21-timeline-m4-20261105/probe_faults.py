#!/usr/bin/env python3
"""Where do the text-cache eval's 386k minor faults come from?

The #178 baseline receipt showed the text-cache ``mx.eval`` burning
2.743 s of *system* time, 386,409 minor faults and 77,379 involuntary context
switches (vs 847 faults / 0.123 s stime for the step-0 image eval).  This
micro-probe separates three candidates without running a full generation:

  A. model construction already materialises the weights (faults in load);
  B. the first ``mx.eval`` of a *weight array* faults the weight pages in;
  C. the first *compute* through a layer faults them in.

CPU/light-GPU only, seconds, run under the Metal lock.  Not a performance
measurement; it names the mechanism the candidate must attack.
"""

from __future__ import annotations

import argparse
import json
import resource
import sys
import time
from pathlib import Path

KEYS = ("ru_utime", "ru_stime", "ru_minflt", "ru_majflt",
        "ru_nswap", "ru_nvcsw", "ru_nivcsw")
PAGE_BYTES = 16384  # Apple Silicon, see host_check / ioreg


def ru() -> dict:
    r = resource.getrusage(resource.RUSAGE_SELF)
    return {k: getattr(r, k) for k in KEYS}


def delta(before: dict, after: dict) -> dict:
    out = {k: after[k] - before[k] for k in KEYS}
    out["approx_pages_touched"] = out["ru_minflt"]
    out["approx_bytes_touched"] = out["ru_minflt"] * PAGE_BYTES
    return out


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--snapshot", required=True)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    result: dict = {"schema_version": 1,
                    "kind": "qwen-image21.text-cache-fault-probe",
                    "page_bytes": PAGE_BYTES,
                    "steps": []}

    t0 = time.perf_counter()
    r_import0 = ru()
    import mlx.core as mx
    from mflux.models.qwen21.variants.txt2img.qwen_image_21 import QwenImage21
    r_import1 = ru()
    result["steps"].append({"name": "imports", "wall_s": time.perf_counter() - t0,
                            "rusage": delta(r_import0, r_import1)})

    t1 = time.perf_counter()
    r_load0 = ru()
    model = QwenImage21(model_path=str(args.snapshot))
    r_load1 = ru()
    result["steps"].append({"name": "model_construct", "wall_s": time.perf_counter() - t1,
                            "rusage": delta(r_load0, r_load1)})

    transformer = model.transformer
    result["transformer_type"] = type(transformer).__name__
    result["n_blocks"] = len(transformer.transformer_blocks)

    # A. read a weight without computing
    t2 = time.perf_counter()
    r_a0 = ru()
    w = transformer.img_in.weight
    mx.eval(w)
    r_a1 = ru()
    result["steps"].append({"name": "A_eval_weight_img_in", "wall_s": time.perf_counter() - t2,
                            "rusage": delta(r_a0, r_a1),
                            "weight_shape": list(w.shape), "weight_dtype": str(w.dtype)})

    # B. read one block's quantised qkv weight (the text path's hot weight)
    block0 = transformer.transformer_blocks[0]
    attn0 = block0.attn
    t2 = time.perf_counter()
    r_b0 = ru()
    probes = {}
    for name in ("to_q", "to_k", "to_v"):
        layer = getattr(attn0, name)
        for field in ("weight", "scales", "biases"):
            value = getattr(layer, field, None)
            if value is not None:
                probes[f"attn.{name}.{field}"] = value
    if probes:
        mx.eval(*probes.values())
    r_b1 = ru()
    result["steps"].append({"name": "B_eval_block0_attn_qkv_weights", "wall_s": time.perf_counter() - t2,
                            "rusage": delta(r_b0, r_b1),
                            "arrays": {k: list(v.shape) for k, v in probes.items()}})

    # C. run one real text block forward over a small text prefix
    import mlx.core as mx_core  # noqa: F401  (keep mx explicit above)
    text_len = 64
    try:
        enc = mx.random.normal((1, text_len, 4096), dtype=mx.bfloat16)
        # Qwen21Rope concatenates three axis tables: 16/2 + 56/2 + 56/2 = 64.
        rope_cos = mx.ones((text_len, 64), dtype=mx.float32)
        rope_sin = mx.zeros((text_len, 64), dtype=mx.float32)
        t3 = time.perf_counter()
        r_c0 = ru()
        hs = transformer.txt_in(enc)
        timestep_rows = mx.zeros((2,), dtype=mx.float32)
        temb = transformer.time_text_embed(timestep_rows)
        modulation = transformer.modulation(temb)
        mod1, mod2 = mx.split(modulation, 2, axis=-1)
        mod1 = mx.broadcast_to(mod1[1][None, None, :], (1, text_len, mod1.shape[-1]))
        mod2 = mx.broadcast_to(mod2[1][None, None, :], (1, text_len, mod2.shape[-1]))
        hs, k, v = block0.text_forward(hs, mod1, mod2, rope_cos, rope_sin)
        mx.eval(hs, k, v)
        r_c1 = ru()
        result["steps"].append({"name": "C_one_text_block_forward", "wall_s": time.perf_counter() - t3,
                                "rusage": delta(r_c0, r_c1)})
    except Exception as exc:  # probe must report, never mask
        result["steps"].append({"name": "C_one_text_block_forward", "error": f"{type(exc).__name__}: {exc}"})

    # D. whole-graph python construction + eval (no candidate), text_len=64
    try:
        t4 = time.perf_counter()
        r_d0 = ru()
        built = transformer._build_text_cache(
            mx.random.normal((1, text_len, 4096), dtype=mx.bfloat16),
            mx.ones((text_len, 64), dtype=mx.float32),
            mx.zeros((text_len, 64), dtype=mx.float32),
            (64, 64, text_len),
        )
        r_d1 = ru()
        result["steps"].append({"name": "D_build_text_cache_textlen64", "wall_s": time.perf_counter() - t4,
                                "rusage": delta(r_d0, r_d1),
                                "n_kvs": len(built["text_kvs"])})
    except Exception as exc:
        result["steps"].append({"name": "D_build_text_cache_textlen64",
                                "error": f"{type(exc).__name__}: {exc}"})

    result["mlx_peak_bytes"] = int(mx.get_peak_memory())
    result["rusage_final"] = ru()
    out_path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
