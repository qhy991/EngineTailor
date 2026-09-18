---
slug: llama31-b200-pp-final-parity
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: pp8k_tip_ms
metric_before: 99.69
metric_after: 94.47
metric_direction: lower
metric_level: L3
cell: 8
gate_module: omoe.gate_llama
precision: bf16
summary: final 3-fusion PP tip 43.97/94.47 ms vs fresh SGLang 45.25/100.85 ms => PARITY (0.97x/0.94x, omoe faster at BOTH depths); honest lm_head-slice A/B -2.03 ms/-4.43% @4k, -4.93 ms/-4.97% @8k with op-level torch.equal True; corrects the mislabeled lm_head merge record (84dbbe9)
---

# RESULT — Final PP parity on the 3-fusion tip (84dbbe9) + honest lm_head A/B + record correction (Phase-3 exit)

**Task:** `llama31-b200-pp-final-parity` — the Phase-3 exit / close measurement for
cell 8 (Llama-3.1-8B B=1 BF16 prefill on B200). **Measurement-only — zero source
edits.** All code is scratch under `runs/llama31-b200-pp-final-parity/`. Worker
`claude-opus-4-8[1m]`, 2026-07-23, one exclusively-leased B200 (GPU2,
`sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`, sm_100). **Verdict: STOP**
(measurement-only), defaults unchanged. This RESULT is the **authoritative final PP
record** for the campaign; it supersedes the mislabeled `84dbbe9` merge document
(see §7 RECORD CORRECTION). `git status` on `omoe/` is empty.

## TL;DR — PARITY

The three Llama prefill fusions are all merged and default-ON. On a fresh same-day
capture, the 3-fusion omoe tip is **faster than SGLang 0.5.15 at both depths**:

| depth | omoe tip (dedicated wall) | SGLang 0.5.15 prefill | omoe / SGLang | verdict |
|---|---:|---:|---:|---|
| PP@4096 | **43.97 ms** | 45.25 ms | **0.97×** | ≤ 1.01× → parity |
| PP@8192 | **94.47 ms** | 100.85 ms | **0.94×** | ≤ 1.01× → parity |

Both depths clear the SLA (fresh same-day omoe PP ≤ SGLang × 1.01) with margin →
**`PARITY`**. The lm_head-slice A/B slice arm (43.86 / 94.31 ms, the same default
path) cross-checks the dedicated wall within B200 jitter (< 0.2 ms).

## 1. Tip confirmation (evidence contract §1)

- `git rev-parse HEAD` = **`84dbbe9`**. `git log --oneline` shows all three fusion
  merges in history: `84dbbe9` (lm_head-slice), `cc9ff8f` (rope-fuse), `64a769d`
  (SwiGLU epilogue).
- `grep -n` confirms all three on the default path:
  - `llama_mlp_gate_up` — `omoe/backends/dg_swiglu.py:474` (called in
    `model_llama.py::forward_fast_eager`). Kill switch **`ANE_BP_SRC_SWIGLU=0`**.
  - `llama_apply_rope_fused` — `omoe/backends/rope.py:155` (called at
    `model_llama.py:344`). Kill switch **`ANE_LLAMA_PP_ROPE_FUSED=0`**.
  - lm_head `h[-1:]` slice — `omoe/model_llama.py:389`
    (`return linear(h[-1:], lm_head_w)` in `forward_fast_eager`). Kill switch
    **`ANE_LLAMA_PP_LMHEAD_SLICE=0`**.
- Runtime probe (A/B loader): `dg_swiglu.llama_state(model).enabled = True`,
  `dg_swiglu.available() = True`, `norm = flashinfer` on this box → all fusions are
  genuinely active on the timed path.

## 2. lm_head-slice same-session A/B (evidence contract §4) — the honest number the merge lacks

Driver: `lmhead_ab_exclusive.py` — one resident model, arms flipped **per-rep** via
the `ANE_LLAMA_PP_LMHEAD_SLICE` env (read per-forward in `forward_fast_eager`),
strictly interleaved with order swapped each round so B200 clock/thermal drift is
shared. **SwiGLU epilogue + fused RoPE stay default-ON in BOTH arms** — the only
thing that differs is the lm_head slice. Per-rep exclusivity: a rep enters the clean
median only if my PID is alone on the physical GPU immediately before AND after its
timed forward. gc disabled, threads pinned. **7/7 clean per arm at both depths; all
reps retained in `lmhead-ab.json`.**

| depth | full logits (`=0`, [T,vocab]) | slice (default, [1,vocab]) | Δ saved by slice | Δ % vs full | clean |
|---|---:|---:|---:|---:|---:|
| PP@4096 | 45.89 | **43.86** | **−2.03** | **−4.43 %** | 7/7 each |
| PP@8192 | 99.25 | **94.31** | **−4.93** | **−4.97 %** | 7/7 each |

This is the slice's real marginal contribution (expected ~2.4 / 5.1 ms — measured
2.03 / 4.93 ms). It clears ≥1 ms at both depths; ~4.4–5.0 % is just under the 5 %
e2e win bar at 4k but the slice was already merged and default-ON, so this A/B is
the missing evidence for the shipped default, not a new lever.

**Op-level bit-identity** (one-time, both depths):
`torch.equal(sliced, full[-1:]) = True`, max|Δ| = **0.0** — sliced `[1, 128256]`
equals `full[-1:]` of the `[T, 128256]` logits exactly. The slice is bit-identical
for the only consumed row (`linear(h, W)[-1] == linear(h[-1:], W)[0]`), confirming
it is a free optimization, not a quality trade.

## 3. Final PP@4k/8k tip wall (evidence contract §5) — the scoreboard median

Driver: `pp_wall_exclusive.py`, all fusions default-ON (kill switches unset), the
real default `Llama.forward_fast` path. Per-rep exclusivity, **9/9 clean per depth,
all reps retained in `pp-tip-wall.json`.**

| depth | median ms | sorted clean samples (ms) | span |
|---|---:|---|---:|
| PP@4096 | **43.97** | 43.33 43.60 43.61 43.76 **43.97** 44.30 44.34 44.34 45.34 | 2.01 |
| PP@8192 | **94.47** | 91.91 92.52 93.68 93.72 **94.47** 94.50 94.85 94.96 96.84 | 4.93 |

The strict 0.5 % `noise_ok` span flag is `False` at both depths, driven by a single
high outlier each (45.34 @4k, 96.84 @8k); the median is stable and agrees with the
independent A/B slice arm (43.86 / 94.31 ms) to within < 0.2 ms — so the median is
the trustworthy scoreboard number. Reported headline = **43.97 / 94.47 ms**.

## 4. Fresh same-day SGLang PP anchors (evidence contract §6)

Sequential, after the omoe capture exited; both fully exclusive (0 foreign PIDs on
GPU2 before AND after — `sglang{4096,8192}.log`):

```
python measure_sglang.py --model $ANE_MODEL_DIR --batch 1 --input-len {4096,8192} \
  --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
```

| depth | SGLang 0.5.15 prefill (ms) | omoe tip (ms) | omoe / SGLang | recoverable to parity |
|---|---:|---:|---:|---:|
| 4096 | 45.25 | **43.97** | **0.97×** | omoe already ahead (−1.28 ms) |
| 8192 | 100.85 | **94.47** | **0.94×** | omoe already ahead (−6.38 ms) |

omoe is **below SGLang × 1.01 at both depths** → SLA met. This session's SGLang @8k
(100.85 ms) is slower than the postfuse-confirm session's anchor (95.65 ms) — B200
run-to-run variance on the shared box — but the task's rule is a **fresh same-day**
anchor, and against today's SGLang the omoe tip is faster at both depths. Even
against the more favorable 95.65 ms @8k figure, omoe (94.47) is still ≤ ×1.01.

## 5. Guardrails (evidence contract §7) — all green on the 3-fusion tip

- **Gate — `omoe.gate_llama 128` GATE PASS:** top-1 **127/128 = 99.2 %** (bar 98 %);
  B=4 distinct-request **64/64 = 100 %**; prefix-KV reuse identical
  (full/reused argmax `[60704, 11874]` both); "Paris" probe PASS; eager decode
  4.78 ms/tok. → `gate-default.log`.
- **Negative control CONTROL PASS:** B=1 broken kernel rejected 114/128 = 89.1 %,
  B=4 rejected 59/64 = 92.2 % — both convict. → `gate-negctl.log`.
- **TG@4k/8k graph guardrail** (decode path, prefill-independent): **4.421 / 4.536
  ms/tok**, 7/7 clean each, noise_ok. Within **+0.45 % / +0.67 %** of the accepted
  tip (4.401 / 4.506) — decode untouched, as expected (all three fusions are
  prefill-only). → `tg-default.json`.

## 6. VERDICT

**`PARITY`.** Fresh same-day omoe PP is ≤ SGLang × 1.01 at BOTH depths — in fact
below 1.0× (0.97× @4k, 0.94× @8k), so the 3-fusion tip is faster than SGLang 0.5.15
on B=1 BF16 prefill at 4k and 8k. The Phase-3 SLA for cell 8 is met; the campaign's
PP scope reaches parity/close. No residual role clears the ≥5 % / ≥1 ms recoverable
bar *against a real gap* (there is no gap — omoe is already ahead), so there is no
`NEXT ELIGIBLE` lever on the prefill critical path here.

## 7. RECORD CORRECTION

**The lm_head-slice merge `llama31-b200-pp-lmhead-slice` (commit `84dbbe9`)
committed the WRONG RESULT.md** — it carried the **rope-fuse** document
(`slug: llama31-b200-pp-rope-fuse`, `pp8k 109.20 → 99.69`), which contains **no
lm_head-slice evidence, no lm_head A/B, and no same-session final PP measurement**.
The `99.69 ms` figure in that merge record is the rope-fuse post-merge estimate, not
a measured lm_head-slice or final-tip number, and it must not be read as this
fusion's or the tip's metric.

**THESE are the real numbers.** For the lm_head slice specifically (commit
`84dbbe9`): same-session paired exclusive A/B, SwiGLU + rope ON in both arms —
**PP@4096 45.89 → 43.86 ms (−2.03 ms, −4.43 %), PP@8192 99.25 → 94.31 ms (−4.93 ms,
−4.97 %)**, 7/7 clean per arm, op-level `torch.equal(sliced, full[-1:]) = True`
(maxabs 0.0) at both depths. For the **final 3-fusion tip**: dedicated wall
**43.97 / 94.47 ms** (9/9 clean), fresh SGLang anchor **45.25 / 100.85 ms**
(0.97× / 0.94× → **PARITY**); GATE PASS 127/128; negative control convicts; TG
untouched (4.421 / 4.536). This RESULT is the authoritative final PP record for the
campaign and corrects the `84dbbe9` mislabel.

## 8. Reproduction

```bash
export ANE_MODEL_DIR=$HOME/ane-data/models/Llama-3.1-8B-Instruct
export ANE_MODEL_REPO=meta-llama/Llama-3.1-8B-Instruct
export TMPDIR=$HOME/ane-data/tmp
conda activate sglang ; export PYTHONPATH=$PWD
OUT=runs/llama31-b200-pp-final-parity
python -m omoe.smoke
CUDA_VISIBLE_DEVICES=2 python $OUT/lmhead_ab_exclusive.py --depths 4096,8192 --target-clean 7 --json-out $OUT/lmhead-ab.json
CUDA_VISIBLE_DEVICES=2 python $OUT/pp_wall_exclusive.py --depths 4096,8192 --target-clean 9 --json-out $OUT/pp-tip-wall.json
CUDA_VISIBLE_DEVICES=2 python -m omoe.gate_llama 128 ; CUDA_VISIBLE_DEVICES=2 python -m omoe.gate_llama 128 --negative-control
CUDA_VISIBLE_DEVICES=2 python $OUT/tg_wall_exclusive.py --depths 4096,8192 --target-clean 7 --json-out $OUT/tg-default.json
CUDA_VISIBLE_DEVICES=2 python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 4096 --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
CUDA_VISIBLE_DEVICES=2 python measure_sglang.py --model "$ANE_MODEL_DIR" --batch 1 --input-len 8192 --output-len 8 --dtype bfloat16 --mem-fraction-static 0.8
```

## 9. Vendor env (evidence contract §3)

`python -m omoe.smoke` **PASS** (imports + op harness). Cites
`runs/llama31-8b-b200-pp/vendor-env.md` — torch 2.11.0+cu130, deep_gemm 0.1.4,
flashinfer 0.6.12, sgl_kernel 0.4.4, sglang 0.5.15, triton 3.6.0, flash_attn.cute.
**No installs / no upgrades** in-session.

## 10. Artifacts (under `runs/llama31-b200-pp-final-parity/`)

- Scratch drivers: `lmhead_ab_exclusive.py` (new; env-toggled lm_head A/B +
  op-level torch.equal), `pp_wall_exclusive.py`, `tg_wall_exclusive.py`,
  `pp_ab_exclusive.py`, `run_exclusive.py` (reused, extracted from the
  postfuse-confirm archive).
- Data: `lmhead-ab.json` (7/7 per arm, op-level equal check), `pp-tip-wall.json`
  (9/9 per depth), `tg-default.json`, `gate-default.log`, `gate-negctl.log`,
  `sglang4096.log`, `sglang8192.log`.

**STOP** — measurement-only; defaults unchanged; `git status` on `omoe/` empty.

TASK-DONE llama31-b200-pp-final-parity
