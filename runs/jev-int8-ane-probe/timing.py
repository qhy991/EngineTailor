"""Step 4 (task jev-int8-ane-probe): timing of int8 vs fp16 predict on real feeds.

Loads both programs (PAD=1408, CPU_AND_NE), runs each on the captured layer-0
feed, 5 timed samples after 2 warmups; records median wall time per predict.
Disk sizes recorded from the mlpackages.

Receipt: runs/jev-int8-ane-probe/step4.json
"""
import argparse, json, statistics, sys, time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feeds", required=True)
    ap.add_argument("--int8", required=True)
    ap.add_argument("--fp16", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--samples", type=int, default=5)
    args = ap.parse_args()

    import numpy as np
    import coremltools as ct

    z = np.load(args.feeds)
    feed = z["feed_L0_i0"]

    def dir_bytes(p):
        return sum(f.stat().st_size for f in Path(p).rglob("*") if f.is_file())

    out = {}
    for tag, path in (("int8", args.int8), ("fp16", args.fp16)):
        m = ct.models.MLModel(path, compute_units=ct.ComputeUnit.CPU_AND_NE)
        for _ in range(2):
            m.predict({"x": feed})
        ts = []
        for _ in range(args.samples):
            t0 = time.perf_counter()
            m.predict({"x": feed})
            ts.append(time.perf_counter() - t0)
        out[tag] = {"median_s": statistics.median(ts),
                    "all_s": [round(t, 5) for t in ts],
                    "bytes": dir_bytes(path)}

    receipt = {"samples": args.samples,
               "feed": "feed_L0_i0",
               "timing": out,
               "speedup_int8_over_fp16": out["fp16"]["median_s"] / out["int8"]["median_s"]}
    Path(args.receipt).write_text(json.dumps(receipt, indent=2) + "\n")
    print(json.dumps(receipt, indent=2))

if __name__ == "__main__":
    main()
