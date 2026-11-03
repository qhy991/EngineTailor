#!/usr/bin/env python3
"""Does int8 MLP weight error survive the registered gate?

My op-level table measured one layer's MLP output against an FP64 oracle and
anchored a 1.05x budget on the incumbent GPU BF16 error. That is the fast
filter, not the verdict. The registered gate is top-1 token agreement on
teacher-forced real trajectories, >=98% overall and >=98% per language -- a
130560-way argmax, whose tolerance for a perturbation is a different quantity
entirely. Saying "numerics block it" off the filter was overreach.

This asks the gate's question. The int8 error comes from quantizing the
weights, not from running on the ANE, so it is reproducible entirely in MLX:
quantize each layer's gate/up/down with the same per-channel symmetric int8
rule coremltools applied, dequantize back to the model's dtype, and leave the
forward path otherwise untouched. Any top-1 change is then attributable to the
weight error alone, with no ANE, no residency, and no schedule in the way.

Arms, all through enginetailor.models.minicpm.gate.score on the frozen corpus:

  baseline    the unmodified candidate engine. Must pass, or the harness is
              broken rather than the lever.
  int8_all    all three projections in all 42 layers.
  int8_down   down_proj only -- the lightest arm, 1/3 of the weights, and the
              one the filter said was already 2.03x over budget.

A negative control is built in: gate.run scores a +1-shifted trajectory on
every faithful run and the result records negative_control_rejected.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(os.environ.get("ET_ROOT", ".")).resolve()
sys.path.insert(0, str(ROOT))


def quantize_dequantize_int8_per_channel(mx, w):
    """Per-output-channel symmetric int8, matching coremltools'
    linear_symmetric/per_channel: one scale per output row, zero point fixed at
    0, values clipped to [-127, 127]."""
    w32 = w.astype(mx.float32)
    amax = mx.max(mx.abs(w32), axis=1, keepdims=True)
    # A zero row would divide by zero; its quantized value is zero either way.
    scale = mx.where(amax > 0, amax / 127.0, mx.ones_like(amax))
    q = mx.clip(mx.round(w32 / scale), -127, 127)
    return (q * scale).astype(w.dtype)


def apply_int8(mx, model, which):
    """Rewrite the chosen MLP projections in place. Returns per-layer stats so a
    silent no-op is detectable rather than reported as a pass."""
    touched = []
    layers = model.model.layers
    for i, layer in enumerate(layers):
        mlp = layer.mlp
        for name in which:
            proj = getattr(mlp, name)
            before = proj.weight
            after = quantize_dequantize_int8_per_channel(mx, before)
            delta = float(mx.sqrt(mx.mean((after.astype(mx.float32)
                                           - before.astype(mx.float32)) ** 2)))
            denom = float(mx.sqrt(mx.mean(before.astype(mx.float32) ** 2)))
            proj.weight = after
            touched.append({"layer": i, "proj": name,
                            "shape": list(before.shape),
                            "weight_rel_rmse": delta / denom if denom else None})
    mx.eval(model.parameters())
    return touched


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--snapshot", default=os.environ.get("ENGINETAILOR_MODEL_DIR"))
    ap.add_argument("--arm", required=True,
                    choices=("baseline", "int8_all", "int8_down", "int8_gateup"))
    ap.add_argument("--out", default="/tmp/wf-sem")
    args = ap.parse_args()

    import mlx.core as mx
    from enginetailor.models.minicpm import gate as gatemod
    from enginetailor.models.minicpm.contract import REFERENCE_PATH, SUITE_PATH, validate_corpus
    from enginetailor.models.minicpm.engine import Engine

    which = {"baseline": (),
             "int8_all": ("gate_proj", "up_proj", "down_proj"),
             "int8_down": ("down_proj",),
             "int8_gateup": ("gate_proj", "up_proj")}[args.arm]

    corpus = validate_corpus(REFERENCE_PATH, SUITE_PATH, args.snapshot)
    engine = Engine(args.snapshot, variant="candidate")
    rec = {"arm": args.arm, "projections": list(which)}
    try:
        if which:
            t0 = time.perf_counter()
            touched = apply_int8(mx, engine.model, which)
            rec["quantize_s"] = round(time.perf_counter() - t0, 2)
            rec["projections_rewritten"] = len(touched)
            expect = 42 * len(which)
            if len(touched) != expect:
                raise SystemExit(f"rewrote {len(touched)} projections, expected {expect}")
            errs = [t["weight_rel_rmse"] for t in touched if t["weight_rel_rmse"]]
            rec["weight_rel_rmse_min"] = min(errs)
            rec["weight_rel_rmse_max"] = max(errs)
            # A quantizer that silently did nothing would read ~0 here and the
            # gate would pass for the wrong reason.
            if max(errs) < 1e-4:
                raise SystemExit(f"quantization is a no-op: max weight error {max(errs):.2e}")
        predictions, timings = gatemod.collect_teacher_forced(engine, corpus["cases"])
    finally:
        engine.close()

    result = gatemod.score(corpus["cases"], predictions)
    negative = gatemod.score(corpus["cases"],
                             {c["id"]: [(t + 1) % 130560 for t in c["token_ids"]]
                              for c in corpus["cases"]})
    rec.update({
        "passed": result["passed"],
        "agreement": result["agreement"],
        "matched": result["matched"], "total": result["total"],
        "languages": {k: v["agreement"] for k, v in result["languages"].items()},
        "negative_control_rejected": not negative["passed"],
        "per_case": [{"id": r["id"], "agreement": r["agreement"],
                      "mismatches": len(r["mismatch_steps"])} for r in result["cases"]],
    })
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    (out / f"gate-{args.arm}.json").write_text(json.dumps(rec, indent=1) + "\n")
    print("SEMANTIC_JSON " + json.dumps({k: v for k, v in rec.items() if k != "per_case"}),
          flush=True)
    print(f"{args.arm}: " + ("GATE PASS" if rec["passed"] else "GATE FAIL"), flush=True)


if __name__ == "__main__":
    main()
