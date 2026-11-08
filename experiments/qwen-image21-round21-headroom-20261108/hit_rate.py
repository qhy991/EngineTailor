#!/usr/bin/env python3
"""Round 21 hit-rate analysis: tokenize the edit-sequence prompts with the
same templating as apxinf `text::tokenize`, then compute

  - candidate B (full-output cache): exact token-stream match against any
    earlier request in the session (and against the immediately previous one);
  - candidate A (prefix KV cache): achievable prefix fraction =
    max over cached earlier requests of LCP(prev, cur) / len(cur).

Validation: the tokenizer must reproduce round-14 observed counts
(comp -> raw 69 / text_len 55 / drop 14; long full -> raw 2048 truncated).
"""
import json, sys
from pathlib import Path
from transformers import PreTrainedTokenizerFast

ET = "/Users/haiyan-mini/src/EngineTailor/remaining-space-profile-82dcefab5066"
SNAP = "/Users/haiyan-mini/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d"
SYSTEM_PREFIX = "<|im_start|>system\nComprehend and analyze the provided prompt.<|im_end|>\n"
MAX_TOKENS = 2048

tok = PreTrainedTokenizerFast(tokenizer_file=f"{SNAP}/processor/tokenizer.json")

def tokenize(prompt: str):
    text = f"{SYSTEM_PREFIX}<|im_start|>user\n{prompt}<|im_end|>\n<|im_start|>assistant\n"
    ids = tok(text, add_special_tokens=True)["input_ids"]
    ids = ids[:MAX_TOKENS]
    drop = len(tok(SYSTEM_PREFIX, add_special_tokens=False)["input_ids"])
    return ids, drop

COMP_EN = ("A studio product photograph of exactly three ceramic cups on a wooden table: "
           "a red cup on the left, a blue cup in the center, and a green cup on the right. "
           "Plain cream background, soft window light, no writing.")
ids, drop = tokenize(COMP_EN)
assert (len(ids), drop) == (69, 14), f"comp validation failed: raw={len(ids)} drop={drop}"

LONG = (Path(ET) / "experiments/qwen-image21-timeline-m4-20261105/prompts/long-zh-infographic.txt").read_text(encoding="utf-8").strip()
ids_long, _ = tokenize(LONG)
assert len(ids_long) == MAX_TOKENS, f"long should truncate at {MAX_TOKENS}, got {len(ids_long)}"

# --- where does the 2048-token cutoff fall, in characters? -------------------
# token offset mapping: re-encode with offsets to map token index -> char span
enc = tok(f"{SYSTEM_PREFIX}<|im_start|>user\n{LONG}<|im_end|>\n<|im_start|>assistant\n",
          add_special_tokens=True, return_offsets_mapping=True)
prefix_chars = len(f"{SYSTEM_PREFIX}<|im_start|>user\n")
cutoff_char = enc["offset_mapping"][MAX_TOKENS - 1][1] - prefix_chars
print(f"long-zh: {len(LONG)} chars -> {len(enc['input_ids'])} tokens (pre-truncate), "
      f"cutoff {MAX_TOKENS} tokens ~ char {cutoff_char} ({100.0*cutoff_char/len(LONG):.1f}% of text)")

import re
for m in re.finditer(r"【第[一二三四五六七八九十]+屏[^】]*】", LONG):
    frac = m.start() / len(LONG)
    inwin = "IN " if m.start() < cutoff_char else "OUT"
    print(f"  {inwin} char {m.start():5d} ({100*frac:4.1f}%)  {m.group(0)}")

# --- edit sequence -----------------------------------------------------------
def edit(base, *pairs):
    out = base
    for old, new in pairs:
        assert old in out, f"missing: {old[:30]}"
        out = out.replace(old, new)
    return out

V = {}
V["v0"] = LONG
V["v1"] = edit(V["v0"],
    ("数据截至 2026 年第三季度 | 更新于 2026 年 11 月", "数据截至 2026 年第四季度 | 更新于 2027 年 1 月"))
V["v2"] = edit(V["v1"],
    ("1,580 万辆", "1,645 万辆"), ("▲ 23.1% 同比增长", "▲ 24.6% 同比增长"),
    ("61.3%", "62.8%"), ("▲ 8.7 个百分点", "▲ 9.2 个百分点"),
    ("682 GWh", "705 GWh"), ("▲ 28.4% 同比增长", "▲ 29.7% 同比增长"),
    ("420 万辆", "438 万辆"), ("▲ 41.2% 同比增长", "▲ 43.5% 同比增长"))
V["v3"] = edit(V["v2"],
    ("（BEV）占 58%", "（BEV）占 61%"), ("（PHEV）占 27%", "（PHEV）占 24%"),
    ("纯电动车 BEV　58%", "纯电动车 BEV　61%"), ("插电混动 PHEV　27%", "插电混动 PHEV　24%"))
V["v4"] = edit(V["v3"],
    ("品牌 A 占 18.2%", "品牌 A 占 19.6%"), ("品牌 B 占 15.6%", "品牌 B 占 14.9%"))
V["v5"] = edit(V["v4"],
    ("比利时 42.3 万辆", "比利时 44.1 万辆"), ("英国 38.7 万辆", "英国 39.4 万辆"))
V["v6"] = V["v2"]  # re-roll of the KPI-updated version (new seed)
V["v7"] = V["v5"]  # re-roll of the final version

ORDER = ["v0", "v1", "v2", "v3", "v4", "v5", "v6", "v7"]
outdir = Path(ET) / "experiments/qwen-image21-round21-headroom-20261108/prompts"
outdir.mkdir(exist_ok=True)

def lcp(a, b):
    n = 0
    for x, y in zip(a, b):
        if x != y:
            break
        n += 1
    return n

rows = []
streams = {}
for name in ORDER:
    ids, drop = tokenize(V[name])
    streams[name] = ids
    (outdir / f"{name}.txt").write_text(V[name], encoding="utf-8")

print(f"\n{'req':4} {'chars':>5} {'raw_tok':>7} {'=prev?':>6} {'B:any-hit':>9} "
      f"{'A:best-prefix':>13} {'A:from':>7} {'first-edit-tok':>14}")
for i, name in enumerate(ORDER):
    ids = streams[name]
    prev = streams[ORDER[i-1]] if i else None
    eq_prev = (ids == prev) if prev else False
    exact_any = any(ids == streams[ORDER[j]] for j in range(i))
    best_p, best_from = 0, "-"
    for j in range(i):
        p = lcp(streams[ORDER[j]], ids)
        if p > best_p:
            best_p, best_from = p, ORDER[j]
    first_edit = lcp(prev, ids) if prev and not eq_prev else (len(ids) if eq_prev else 0)
    rows.append({"req": name, "chars": len(V[name]), "raw_tokens": len(ids),
                 "eq_prev": eq_prev, "exact_any": exact_any,
                 "best_prefix": best_p, "best_from": best_from,
                 "prefix_frac": best_p / len(ids)})
    print(f"{name:4} {len(V[name]):>5} {len(ids):>7} {str(eq_prev):>6} {str(exact_any):>9} "
          f"{best_p:>13} {best_from:>7} {first_edit:>14}")

n = len(ORDER)
b_hits = sum(r["exact_any"] for r in rows[1:])
b_hits_prev = sum(r["eq_prev"] for r in rows[1:])
print(f"\nCandidate B (exact match): {b_hits}/{n-1} transitions hit any-earlier "
      f"({b_hits_prev}/{n-1} hit immediately-previous)")
print("Candidate A (prefix): per-request achievable prefix fraction "
      "(max LCP over all earlier requests / request length):")
for r in rows[1:]:
    print(f"  {r['req']}: {r['prefix_frac']*100:5.1f}%  (from {r['best_from']})")
mean_frac = sum(r["prefix_frac"] for r in rows[1:]) / (n - 1)
print(f"  session mean: {mean_frac*100:.1f}%")
(Path("/tmp/r21") ).mkdir(exist_ok=True)
Path("/tmp/r21/hit_rate.json").write_text(json.dumps({"rows": rows}, indent=1, ensure_ascii=False))
print("wrote /tmp/r21/hit_rate.json and prompts/v*.txt")
