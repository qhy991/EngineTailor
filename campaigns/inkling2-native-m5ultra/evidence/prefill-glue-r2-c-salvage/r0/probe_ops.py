"""R0 Part A2: parse mx.export_to_dot accurately to list every Multiply, AsType, Gather,
Concatenate, Contiguous, Sum, CustomKernel with exact input/output shapes & dtypes."""
from __future__ import annotations

import collections
import io
import json
import re
from pathlib import Path

import mlx.core as mx

from enginetailor.models.inkling2 import native
from enginetailor.models.inkling2.vendor import model_impl

PROMPTS = Path("enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json")


def parse_dot(dot_text: str):
    # Dump first 15 lines once for sanity
    nodes = {}
    out_edges = collections.defaultdict(list)
    in_edges = collections.defaultdict(list)
    for line in dot_text.splitlines():
        m = re.search(r"(\d+)\s+\[label\s*=\s*\"([^\"]+)\"(?:,\s*shape=([a-z]+))?\]", line)
        if m:
            nid, lbl, shp = int(m.group(1)), m.group(2), m.group(3)
            nodes[nid] = (lbl, shp)
            continue
        for m in re.finditer(r"(\d+)\s*->\s*(\d+)", line):
            u, v = int(m.group(1)), int(m.group(2))
            out_edges[u].append(v)
            in_edges[v].append(u)
    ops = []
    for nid, (lbl, shp) in nodes.items():
        if shp == "rectangle":
            ins = tuple(nodes[p][0] for p in in_edges.get(nid, []) if p in nodes)
            outs = tuple(nodes[c][0] for c in out_edges.get(nid, []) if c in nodes)
            # Also find producer/consumer op names
            prod = tuple(
                nodes[pp][0]
                for p in in_edges.get(nid, [])
                for pp in in_edges.get(p, [])
                if pp in nodes
            )
            cons = tuple(
                nodes[cc][0]
                for c in out_edges.get(nid, [])
                for cc in out_edges.get(c, [])
                if cc in nodes
            )
            ops.append((lbl, ins, outs, prod, cons))
    return ops


def main():
    spec = json.loads(PROMPTS.read_text())
    model, tok, _ = native.load("/Users/infini-studio/ApxInf-Model/Inkling-2-Mini")
    p10k = next(p for p in spec["prompts"] if p["id"] == "e10k")
    messages = [
        {"role": "system", "content": spec["system"]},
        {"role": "user", "content": spec["instruction"] + p10k["text"]},
    ]
    ids = native.prompt_ids(tok, messages)
    x = mx.array([ids[:2048]])

    cache = model.make_cache()
    tm = model.model
    h = tm.embed_norm(tm.embed(x))
    mx.eval(h)

    blocks = []
    prelude = bank = None
    by_op = collections.defaultdict(lambda: collections.Counter())
    printed_sample = False

    for visit, ((idx, loop_pass), c) in enumerate(zip(tm._schedule, cache)):
        if idx == tm._core_start and prelude is None:
            prelude = (h, list(blocks))
        elif idx == tm._core_start:
            bank = (
                blocks[len(prelude[1]) + 1 :],
                model_impl._unit_rms(h.astype(mx.float32)),
            )
            mx.eval(bank[1])
            h, blocks = prelude[0], list(prelude[1])
        layer = tm.layers[idx]
        h_next = layer(h, blocks, cache=c, bank=bank if loop_pass else None, verify=False)
        targets = [h_next]
        if c is not None:
            for s in c[1]:
                if s is not None:
                    targets.append(s)
        buf = io.StringIO()
        mx.export_to_dot(buf, *targets)
        dot = buf.getvalue()
        if not printed_sample:
            print("=== SAMPLE DOT LINES ===")
            for l in dot.splitlines()[:25]:
                print(" ", l)
            printed_sample = True
        for lbl, ins, outs, prod, cons in parse_dot(dot):
            if lbl in ("Multiply", "AsType", "Gather", "Concatenate", "Contiguous", "Sum", "CustomKernel") or "Compiled" in lbl:
                # Truncate CustomKernel inputs/outputs nicely
                key = (outs, ins[:2], prod[:2], cons[:2])
                by_op[lbl][key] += 1
        mx.eval(*targets)
        if c is not None and c[0].keys is not None:
            mx.eval(c[0].keys, c[0].values)
        h = h_next

    for op in ("Multiply", "AsType", "Gather", "Concatenate", "Contiguous", "Sum"):
        print(f"\n=== {op} (1 chunk = 48 visits) ===")
        for (outs, ins, prod, cons), cnt in by_op[op].most_common(25):
            print(f"  {cnt:4d}x  outs={outs}  ins={ins}  prod={prod}  cons={cons}")


if __name__ == "__main__":
    main()
