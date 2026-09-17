# VibeSys Llama-3.1-8B / B200 — measured under omoe standards

Date: 2026-07-26  
Target: VibeSys from-scratch tip (`20260725-011836-…-llama31-8b-b200-from-scratch`)  
Authority: same rules as `python -m omoe.gate_llama` + `docs/METRIC-CONTRACT.md` + QUALITY-EVAL claim bar.

## Method

| check | how |
|---|---|
| Teacher-forced top-1 ≥98% | In-process VibeSys `ModelRunner`: bf16 oracle trajectory → teacher-force candidate; n=128; B=4×32 batch |
| Negative control | Feed `ref+1` on B=1; must fall below 98% |
| Tip-relative | FP8 stage-1 tokens vs bf16 oracle self (Δ ≥ 0 **and** ≥98% for default-ON recommend) |
| QUALITY-EVAL Tier-1 proxy | Relative Δppl on same teacher-forced trajectory ≤ 1.0% |
| HTTP accuracy_checker | VibeSys soft bar (sentinel/known/determinism) — **not** merge authority under omoe |
| Serve-path (G13 proxy) | `/health` `decode_graph_replays` must increase; no `/debug/metrics` so `probe_serve_path.py` cannot run |

Artifacts: `raw/gate/`, `raw/http_acc_*.log`, `raw/serve_path_*.json`, `raw/fp8_vs_bf16_agreement.json`.

## Gate results (omoe bar)

| arm | stage-1 top-1 | batch B=4 | tip-relative Δtok | rel Δppl | verdict |
|---|---|---|---:|---:|---|
| **VibeSys bf16** (FORCE_BF16_*) | **128/128 = 100%** | **128/128 = 100%** | 0 | 0.000% | **GATE_PASS** |
| **VibeSys FP8 tip** (default) | **124/128 = 96.9%** | **123/128 = 96.1%** | **−4** | +0.904% | **GATE_FAIL** |
| FP8 negative control | 1/128 = 0.8% | (batch unbroken) | — | — | **CONTROL_PASS** |

This is exactly the METRIC-CONTRACT razor example: tip at 126–127/128; a 4-token flip → **124/128 = 96.9% FAIL**.

## Side instruments (not merge authority)

| instrument | bf16 | FP8 |
|---|---|---|
| HTTP accuracy_checker | PASS (8/8 known) | PASS (8/8 known) |
| Serve-path graph replays Δ | +33, eager Δ=0 | +33, eager Δ=0 |
| Free-running greedy identity (24 prompts, 128 tok) | — | 4/24 = 16.7% identical vs bf16 (directional only; omoe rejects free-running bit-exact as authority) |

## Verdict under omoe policy

1. **bf16**: would clear omoe Phase-0 / merge gate (faithful path).
2. **FP8 default tip**: **would not** clear default-ON merge.
   - Gate FAIL (96.9% < 98%).
   - Tip-relative FAIL (Δtokens = −4).
   - QUALITY-EVAL Δppl proxy alone would be claim-eligible (+0.90% ≤ 1%), but **gate remains sole merge authority** — Δppl does not override GATE_FAIL.
3. Under omoe G9 / ENABLE policy, this FP8 config would ship at most as **ENABLE, env-gated default-OFF**, not as a tip WIN / default shipping precision.
4. VibeSys’s own accuracy_checker **cannot** substitute for the gate: both arms PASS it while FP8 fails the 98% teacher-forced bar.

## Commands

```bash
# oracle (bf16)
FORCE_BF16_MLP=1 FORCE_BF16_ATTN=1 FORCE_BF16_LMHEAD=1 \
  python omoe_style_gate_vibesys.py --role oracle ...

# candidates
FORCE_BF16_*=1 python omoe_style_gate_vibesys.py --role candidate ...  # bf16
python omoe_style_gate_vibesys.py --role candidate ...                 # fp8 tip
python omoe_style_gate_vibesys.py --role candidate --negative-control ...
```
