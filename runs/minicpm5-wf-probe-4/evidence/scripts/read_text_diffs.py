#!/usr/bin/env python3
"""Lay the free-running arms side by side so the divergences can be read."""
import json, sys, pathlib
D = pathlib.Path(sys.argv[1] if len(sys.argv) > 1 else ".")
arms = [a for a in ("baseline", "int8_down", "int8_all") if (D / f"text-{a}.json").exists()]
data = {a: json.loads((D / f"text-{a}.json").read_text()) for a in arms}

print(f"{'case':26s} " + "".join(f"{a:>13s}" for a in arms))
ids = [r["id"] for r in data[arms[0]]["rows"]]
for cid in ids:
    cells = []
    for a in arms:
        r = next(x for x in data[a]["rows"] if x["id"] == cid)
        cells.append("identical" if r["identical"] else f"@{r['common_prefix_tokens']}")
    print(f"{cid:26s} " + "".join(f"{c:>13s}" for c in cells))
print()
for a in arms:
    d = data[a]
    print(f"{a}: {d['identical']}/{d['cases']} identical, finish_reason changed {d['finish_reason_changed']}")

for a in arms:
    diffs = [r for r in data[a]["rows"] if not r["identical"]]
    if not diffs:
        continue
    print(f"\n{'='*72}\n{a}: {len(diffs)} case(s) differ\n{'='*72}")
    for r in diffs:
        print(f"\n--- {r['id']}  [{r['language']}]  prefix {r['common_prefix_tokens']} tok, "
              f"len {r['generated_tokens']} vs {r['frozen_tokens']}, finish {r['finish_reason']}")
        print(f"  frozen   ...{r['frozen_from'][:400]}")
        print(f"  {a:8s} ...{r['divergence_from'][:400]}")
