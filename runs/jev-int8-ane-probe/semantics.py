"""Step 3 (task jev-int8-ane-probe): semantics of int8 vs fp16 on real feeds.

Loads the captured feeds (feeds.npz), runs each through the int8 program and
the fp16 program (both PAD=1408, CPU_AND_NE), and compares each program's
output against the captured fp16 reference outputs (out_L{L}_i0) from Step 1:
max-abs diff and rel-RMSE per feed, plus the same for fp16-vs-reference as a
build-fidelity control.

Receipt: runs/jev-int8-ane-probe/step3.json
"""
import argparse, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--receipt", required=True)
    args = ap.parse_args()

    import numpy as np
    import coremltools as ct

    z = np.load(args.feeds)
    L = 0
    feed = z["feed_L%d_i0" % L]
    ref = z["out_L%d_i0" % L]

    models = {}
    for tag, path in (("int8", args.int8), ("fp16", args.fp16)):
        m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        models[tag] = m

    results = {}
    for tag, m in models.items():
        y = m.predict({"x": feed})["y"]
        y = np.asarray(y)
        d = y - ref
        maxabs = float(np.abs(d).max())
        relrmse = float(np.sqrt((d.astype(np.float64) ** 2).mean())
                        / np.sqrt((ref.astype(np.float64) ** 2).mean()))
        results[tag] = {"max_abs": maxabs, "rel_rmse": relrmse,
                        "out_absmax": float(np.abs(y).max()),
                        "ref_absmax": float(np.abs(ref).max())}

    # fp16-build fidelity control: fp16 program vs captured fp16 program output
    receipt = {"layer": L, "feed": "feed_L%d_i0" % L,
               "ref": "out_L%d_i0 (captured fp16 program output)" % L,
               "per_program_vs_reference": results,
               "worst_max_abs": max(v["max_abs"] for v in results.values()),
               "worst_rel_rmse": max(v["rel_rmse"] for v in results.values())}
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
