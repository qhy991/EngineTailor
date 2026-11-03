#!/usr/bin/env python3
"""Where do the 3 GB of program weights actually live?

The load-only measurement charged the 42 programs only 373 MB of task
phys_footprint, and 42 loads cost 7 MB total. A 72 MB program cannot be read
into our address space for 0.17 MB, so the weights are not in our footprint.
That leaves two possibilities with opposite consequences for the 12 GiB cap:
they are mmap'd file pages the kernel can evict under pressure (the cap and the
machine are both fine), or they were copied into an ANE daemon's address space
(the machine still pays 3 GB, just not on our ledger).

This holds all 42 programs resident and reads system-wide page counts and the
daemons' own RSS, before and after, so the difference is attributable.
"""
import json
import os
import subprocess
import sys
import time
from pathlib import Path

SCRIPTS = Path("/Users/haiyan-mini/Agent4Kernel/et-wavefront-transfer-20261102/"
               "EngineTailor/runs/minicpm5-wf-probe-1/evidence/scripts")
sys.path.insert(0, str(SCRIPTS))
import probe_common as pc  # noqa: E402

DAEMONS = ("aned", "ANECompilerService", "com.apple.MLRuntimeService",
           "mediaanalysisd", "ANEServices")


def daemon_rss_mb():
    """RSS of every ANE-side process, keyed by name. ps reports KB."""
    out = subprocess.run(["ps", "-Ao", "rss,comm"], capture_output=True, text=True).stdout
    acc = {}
    for line in out.splitlines()[1:]:
        parts = line.split(None, 1)
        if len(parts) != 2:
            continue
        rss, comm = parts
        for d in DAEMONS:
            if d in comm:
                acc[d] = acc.get(d, 0.0) + int(rss) / 1024.0
    return {k: round(v, 1) for k, v in acc.items()}


def sys_pages_mb():
    """System-wide page accounting. 'anonymous' excludes file-backed pages, so a
    3 GB rise in active/inactive with no rise in anonymous means file pages."""
    h = pc.host_state()["vm_stat"]
    ps = h["page_size"]
    keys = ("free", "active", "inactive", "speculative", "wired_down",
            "occupied_by_compressor", "stored_in_compressor")
    d = {k: round(h.get(k, 0) * ps / 2**20, 1) for k in keys}
    d["swapouts"] = h.get("swapouts")
    d["purgeable"] = round(h.get("purgeable", 0) * ps / 2**20, 1)
    d["file_backed"] = round(h.get("file_backed_pages", 0) * ps / 2**20, 1)
    d["anonymous"] = round(h.get("anonymous_pages", 0) * ps / 2**20, 1)
    return d


def main():
    import numpy as np
    import coremltools as ct
    from coremltools.models import CompiledMLModel

    cache = pc.cache_root()
    feed = np.zeros((1, pc.HIDDEN, 1, pc.PAD), dtype=np.float16)

    before = {"sys": sys_pages_mb(), "daemons": daemon_rss_mb(),
              "task_mb": round(pc.phys_footprint()["phys_footprint_bytes"] / 2**20, 1)}
    print(json.dumps({"stage": "before", **before}), flush=True)

    held = []
    for layer in range(pc.NLAYERS):
        compiled = (cache / f"fused-fp16-L{layer:02d}-T{pc.PAD}-sin8-sd8-v1.mlpackage"
                    ).with_suffix(".mlmodelc")
        if not compiled.exists():
            raise SystemExit(f"layer {layer}: not compiled")
        m = CompiledMLModel(str(compiled), compute_units=ct.ComputeUnit.CPU_AND_NE)
        m.predict({"x": feed})
        held.append(m)
    print(json.dumps({"stage": "loaded", "n": len(held)}), flush=True)

    # Run one more pass over every program so none is merely mapped-and-idle:
    # if the daemon drops weights for programs it has not seen recently, a single
    # pass at load time would hide it.
    t0 = time.perf_counter()
    for m in held:
        m.predict({"x": feed})
    sweep_s = round(time.perf_counter() - t0, 2)

    after = {"sys": sys_pages_mb(), "daemons": daemon_rss_mb(),
             "task_mb": round(pc.phys_footprint()["phys_footprint_bytes"] / 2**20, 1)}
    print(json.dumps({"stage": "after", "sweep_s": sweep_s, **after}), flush=True)

    delta_sys = {k: round(after["sys"][k] - before["sys"][k], 1)
                 for k in after["sys"] if isinstance(after["sys"][k], float)}
    delta_daemon = {k: round(after["daemons"].get(k, 0) - before["daemons"].get(k, 0), 1)
                    for k in set(after["daemons"]) | set(before["daemons"])}
    report = {
        "programs": len(held),
        "compiled_bound_mb": round(pc.NLAYERS * 75517159 / 2**20, 1),
        "task_delta_mb": round(after["task_mb"] - before["task_mb"], 1),
        "daemon_delta_mb": delta_daemon,
        "daemon_delta_total_mb": round(sum(delta_daemon.values()), 1),
        "sys_delta_mb": delta_sys,
        "sweep_s": sweep_s,
        "before": before, "after": after,
    }
    Path("/tmp/wf-residency").mkdir(parents=True, exist_ok=True)
    Path("/tmp/wf-residency/system.json").write_text(json.dumps(report, indent=1, default=str) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k not in ("before", "after")},
                     default=str), flush=True)


if __name__ == "__main__":
    main()
