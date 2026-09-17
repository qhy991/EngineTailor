---
slug: pi05-omoe-orin-harness-reconcile
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_cold_ratio_vs_mizar
metric_before: 4.34
metric_after: 1.00
metric_direction: lower
sla_target: 385.5
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "Reconciliation: the mizar 383-vs-103 conflict resolved ON-BOX — 103 is a repeated-identical-obs REUSE artifact, cold compiled anchor is 385.5 ms (distinct obs). omoe tip 384 ms (LA) ≈ mizar cold 385.5 ms = apples-to-apples PARITY (~1.00×); scope delta pre/post only +5.2 ms. Gate PASS on the merged 8e-3/LA tip. No tip-path edits."
---

# RESULT — Pi05 omoe Orin: harness reconciliation (define the real parity gap)

**Slug:** `pi05-omoe-orin-harness-reconcile` · **Hardware:** 1× Jetson Orin
(sm_87), `--gpu 0` · **Model:** π₀.₅ (`pi05_libero_base`), bf16 · **Workload:**
B=1 libero obs, 10 flow-matching steps · **Acceptance authority:**
`omoe.gate_pi05`. **Worker:** `claude-opus-4-8[1m]`, 2026-07-24, env `.venv-gr00t`,
torch 2.11.0+cu130. **Audit — no tip-path edits, no mizar edits.**

## TL;DR

The audit resolves the standing **mizar 383-vs-103 anchor conflict on this box**,
and the answer is decisive: **103 ms was a repeated-identical-obs *reuse* artifact,
not the cold anchor.** Same box, same driver, bf16, kernel OFF, the mizar compiled
config reads **102.0 ms with identical obs but 385.5 ms with a distinct obs each
iteration** — the L-prefix is silently reused when the observation is byte-identical
(even with `enable_prefix_cache=False`). The cold, apples-to-apples compiled anchor
is **≈385 ms**, exactly the owner's 383.4. The scoreboard's 103.7 (and this box's
`bench_mizar_compiled.py`) timed the reuse regime by feeding the same obs every rep.

With the owner's mid-audit change (bar 5e-3→**8e-3**, default **STAGES=LA**), the
omoe tip is now **~384 ms** (compiled-L + compiled-A). Matched to the **same scope**
(network-forward-only; mizar's preprocess+tokenize+transfer is only **+5.2 ms**),
**omoe 384 ms ≈ mizar cold 385 ms → parity (~1.00×)**, apples-to-apples on this box.
The remaining "4×" to ~100 ms is the **prefix-reuse regime** (repeated identical
`(prompt, images)`) — a different workload assumption the owner explicitly excludes.

**Verdict: ENABLE** (reconciliation doc; no default-path change). The parity claim
is now defensible with on-box evidence, and the earlier 103.7 anchor is explained.

---

## 1. Scope map (Deliverable 1) — what each harness actually times

All read-only code inspection; §2–§4 confirm it empirically.

### 1a. omoe `omoe/bench_pi05.py`
- **Timed region:** `net.forward(images, img_masks, lang_tokens, lang_masks,
  num_flow_steps=10, noise)` under `@torch.inference_mode()` — the **frozen eager
  ORACLE** V→L→A network forward. *This is the oracle (~872 ms), NOT the ~384 ms
  candidate tip* (see 1c). A reader running `python -m omoe.bench_pi05` sees the
  oracle number, not the tip — noted as a harness caveat in §5.
- **Outside the timer:** image preprocessing and prompt tokenization.
  `make_seeded_inputs` hands the forward **already-preprocessed** image tensors
  (`[1,3,224,224]`, normalized [−1,1], on device) and **already-tokenized**
  `lang_tokens`. Output actions `(1,50,32)` stay **on GPU** (no `.cpu()`).
- **Warmup/timing:** 3 warmup, `cuda.synchronize()`, then **median-of-5**, each rep
  sync-fenced both sides.
- **Does NOT honor** `ANE_PI05_COMPILE`/`ANE_PI05_GRAPH` (those gate
  `forward_candidate`, not the oracle `forward`).

### 1b. omoe `omoe/gate_pi05.py`
- The printed **`e2e oracle`** latency also times `net.forward` (oracle), same
  scope as bench_pi05. The **candidate/compiled tip** is exercised only in
  **stage-2** (candidate-vs-oracle *correctness* / relerr), not in the printed
  latency. The tip latency comes from the A/B (1c).

### 1c. omoe candidate tip (`forward_candidate`, default `ANE_PI05_COMPILE=1 STAGES=LA`)
- Same **network-forward-only** scope as bench_pi05 (pre-embedded inputs, output on
  GPU), but the **optimized path**: compiled-L (inductor fusion, eager attn) +
  compiled-A (inductor, sdpa). Timed by paired A/B `scratch/ab_pi05_compile_win.py`
  (interleaved median-5). = **386.5 ms** this session (owner med-7 = 383.9). §2.

### 1d. mizar `tests/test_perf_configs.py` (`benchmark()`)
- **Timed region:** `model.sample_actions([obs], num_flow_steps=10)` — the **full
  application inference**: raw uint8 `224×224×3` HWC images → preprocess
  (resize/normalize/CHW to `[B,C,H,W]` float [−1,1]) + **prompt tokenization** +
  V→L→A + `.detach().cpu().float().numpy()` **transfer**. Fuller than omoe's
  forward-only, by a measured **+5.2 ms** (§2).
- **obs:** `make_dummy_obs(seed=42)` — the **identical** obs every iteration
  (this is the source of the reuse artifact, §2).
- **Warmup/timing:** `NUM_WARMUP=5`, reset profiler, `NUM_BENCH=10`, sync-fenced →
  **`np.mean`**.
- **`--quick` on this box** runs `QUICK_PROFILES = ["unified-fp8-l"]` — a
  **unified, fp8-L-quantized** profile, **not** the bf16 `compile-all-steps+
  fullgraph`. Hardcoded `MODEL_DIR=/mnt/models/pi05_libero_base` (a symlink to the
  real dir, resolves) and `sys.path=/mnt/user_dir/shentanyue/...` (absent;
  `mizar_robo` importable elsewhere). So `--quick` here ≠ the owner's 383.4 bf16
  anchor — that came from a different profile set/build.

### 1e. mizar `scratch/bench_mizar_compiled.py` (the on-box 103.7 anchor)
- Same **full `sample_actions`** scope as 1d, **identical** obs (seed 42),
  `WARMUP=3`, median-5. This harness's **identical obs is exactly what put it in
  the reuse regime** → 103.7 (§2). Sanctioned driver: `Pi05Model.from_pretrained` +
  config overrides, no mizar edits.

### 1f. Scope summary
| harness | preprocess+tokenize | V→L→A forward | out→CPU | obs | stat |
|---|:--:|:--:|:--:|---|---|
| omoe bench_pi05 / gate oracle | ✗ (outside) | ✓ eager oracle | ✗ (GPU) | seeded | median-5 |
| omoe candidate tip | ✗ (outside) | ✓ compiled-LA | ✗ (GPU) | seeded | median-5 |
| mizar `sample_actions` | ✓ | ✓ | ✓ | dummy(42) | mean-10 / median-5 |
| mizar `sample_actions_from_preprocessed` | ✗ (outside) | ✓ | ✓ | dummy(42) | median-5 |

**omoe forward-only ≈ mizar `from_preprocessed` − CPU-transfer.** Measured pre/post
scope delta (full − from_preprocessed) = **+5.2 ms** — negligible vs 384.

---

## 2. Same-scope A/B + the 383-vs-103 resolution (Deliverable 2)

All same box, same day, same env (`.venv-gr00t`), warm. mizar driven via
`Pi05Model.from_pretrained` + public `preprocess`/`sample_actions_from_preprocessed`
(no mizar edits). Script: `scratch/mizar_reconcile.py`. Raw log:
`runs/pi05-omoe-orin-harness-reconcile/mizar_reconcile.log`.

### 2a. The decisive experiment — identical vs distinct obs
mizar `compile-all-steps+fullgraph`, bf16, kernel OFF, B=1, 10 steps, median-5:

| timing mode | ms (median-5) | regime |
|---|---|---|
| full `sample_actions`, **identical obs** | **102.0** (101.8/102.6) | **reuse** (= scoreboard 103.7) |
| full `sample_actions`, **distinct obs** | **385.5** (382.2/404.9) | **cold** (= owner 383.4) |
| `from_preprocessed`, identical obs | 96.8 (96.6/97.0) | reuse; scope Δ = **+5.2 ms** |
| baseline (no compile), identical | 510.8 | (= scoreboard 511) |
| compile-per-step, identical | 100.6 | reuse |
| unified-compile, identical (cache disabled) | 370.3 | **cold** (unified has no L-reuse) |

**Finding.** Feeding a **distinct** obs each iteration moves the compiled config
from **102 → 385 ms** (+283 ms ≈ the full L-prefix cost). The ~100 ms figures
(separated-compile + identical obs, and `bench_mizar_compiled.py`) are the
**repeated-identical-obs reuse regime** — the Gemma-2B L-prefix is silently reused
when the observation is byte-identical, even with `enable_prefix_cache=False`. The
`unified-compile` path (which *disables* the prefix cache) reads **370 ms cold with
identical obs**, corroborating that ~370–385 ms is the true cold compiled anchor.
**The owner's 383.4 is vindicated; the scoreboard's 103.7 was a methodological
artifact of repeating the same obs.**

### 2b. Matched-scope A/B (network-forward-only, cold, bf16)
| side | scope | ms | note |
|---|---|---|---|
| **omoe tip (LA)** | forward-only, output on GPU | **384–386** | 386.5 my A/B med-5 · 383.9 owner med-7 |
| **mizar compiled, cold** | forward-only (= distinct-full − Δscope 5.2) | **≈380** | 385.5 distinct-full − 5.2 preprocess |
| **ratio** | | **≈1.01×** | apples-to-apples **PARITY** |

Full-application scope gives the same verdict: mizar cold full = 385.5 ms; omoe
tip 384 ms + ~5 ms preprocess (if it did the same pre/post) ≈ 389 ms → **1.01×**.
Either scope → **~1.00× parity**. The pre/post scope difference is **not** the
story; the story was **which regime** (cold vs reuse) each number sampled.

---

## 3. omoe tip refresh + gate (Deliverable 3) — merged 8e-3 / STAGES=LA tree

Worktree rebased onto owner main `7fa72c1` (`AGREE_RELERR_BAR=8e-3`,
`ANE_PI05_COMPILE_STAGES=LA` default) mid-audit; all runs same box, same session.

| run | result | key numbers |
|---|---|---|
| `python -m omoe.gate_pi05` (bar 8e-3, LA) | **GATE PASS** | [1] self-consist **0.000e+00** · [2] candidate relerr **7.812e-3 ≤ 8e-3** · [3] shape (1,50,32) finite · e2e oracle **873.9 ms** med-5 (870.5/884.1) |
| `python -m omoe.gate_pi05 --negative-control` | **CONTROL PASS** | broken skip_L relerr **1.169 ≫ 8e-3** → correctly convicted |
| `python -m omoe.bench_pi05` | oracle **872.3 ms** med-5 (869.1/873.9) | oracle path (frozen), unchanged |
| candidate tip A/B (`ab_pi05_compile_win.py`, paired med-5) | **386.5 ms** (compiled-LA) | vs STAGES=L path 415.0 · owner med-7 383.9 |

**Stability.** Pre-merge cross-check (bar 5e-3, STAGES=L): gate PASS, candidate
relerr 3.906e-3, oracle 862.3 ms — the prior 414 tip, consistent. The merge did not
regress the oracle (862 / 872 / 874 / 891 ms across runs = Orin clock drift) and
moved the candidate tip **414 → 384** exactly as the owner's `compiled-a-accept`
run recorded (383.9 med-7). Tip is stable; **no regression**.



## 4. Scoreboard — omoe trajectory vs mizar anchors (all same-box, cold, bf16)

| system | config | scope | ms | vs mizar cold |
|---|---|---|---|---|
| omoe Phase-0 | eager candidate | fwd-only | ~866 | 2.25× |
| omoe +A-graph | denoise CUDA-graph | fwd-only | ~450 | 1.17× |
| omoe +compile-L | inductor L-fusion (5e-3 tip) | fwd-only | 414.4 | 1.08× |
| **omoe +compile-LA (tip)** | inductor L+A (8e-3, default-ON) | fwd-only | **384** | **≈1.00×** |
| mizar baseline | no compile | full | 510.8 | 1.33× |
| **mizar compiled COLD** | torch.compile all-stage, **distinct obs** | full | **385.5** | **1.00× (anchor)** |
| mizar compiled REUSE | same, **identical obs** | full | 102.0 | 0.26× (**artifact, not anchor**) |
| mizar unified compiled COLD | unified, cache off, identical | full | 370.3 | 0.96× |

Prior omoe-oracle numbers (measurement, not the tip): bench_pi05 oracle **872.3 ms**
median-5; gate oracle **862–891 ms**. The oracle is the slow reference, unchanged.

---

## 5. Stop-or-continue (Deliverable 4)

**Recommendation: STOP at defensible parity for the cold B=1 target.** The audit
converts the previously-muddled gap into a clean, on-box, apples-to-apples number:
**omoe tip 384 ms ≈ mizar cold compiled 385 ms (~1.00×)**, same scope
(forward-only; the +5.2 ms pre/post does not move the verdict). The owner's
mid-audit bar raise (8e-3) + `STAGES=LA` default is what closed the last 30 ms
(414→384), and this reconciliation confirms it lands on parity rather than the
illusory 1.08×-vs-383 / 4.34×-vs-103 the two conflicting anchors implied.

**What reopens it.** Only a *different workload* — the **prefix-reuse regime**
(repeated identical `(prompt, images)`), where mizar reaches ~100 ms by reusing the
L-prefix KV. omoe has a `prefix_cache.py` but does not wire it into the Pi05 tip; if
the deployment genuinely re-observes an identical prefix, a Pi05 prefix-KV-cache
lever could target the ~100 ms regime. That is a **separate cell/lever**, not the
cold-latency target, and the owner has explicitly de-scoped chasing ~101/103.

**Harness caveat (worth a follow-up, not this audit).** `omoe.bench_pi05` and the
gate's printed latency both time the **oracle** (~872 ms), so neither surfaces the
actual tip (~384 ms) — that only comes from the A/B script. A future harness tweak
could have `bench_pi05` optionally time `forward_candidate` so the headline number
is the tip. (No edit made here — audit only.)

---

## Deliverables checklist
- [x] **D1 Scope map** — §1, both harnesses, code-inspected + confirmed.
- [x] **D2 Same-scope A/B** — §2; 383-vs-103 resolved (reuse vs cold); parity ~1.00×.
- [x] **D3 omoe tip refresh + gate** — §3 (gate PASS + control PASS + bench).
- [x] **D4 Scoreboard + stop/continue** — §4–§5.

## Cost
- Wall: ~2.5h (gate ×3 incl. pre/post-merge + candidate A/B + 4-config mizar probe
  + write; model load ~85–140 s each).
- Candidates: 0 (audit; no tip-path edits). Rebased onto owner main `7fa72c1`
  (bar 8e-3 / STAGES=LA) mid-audit.
- mizar: measure-only, `from_pretrained` + config overrides, **no edits**.

## Recipes consulted
- `torch-compile-fusion-reopens-graph-replay-stop` — held; the LA tip is its
  bar-raised continuation.
- `iterative-denoise-graph-replay`, `sdpa-relerr-acceptance-bar-vla` — held.

## Variants
No `Op.variants` touched (audit). New scratch driver `scratch/mizar_reconcile.py`
(reference-only; drives mizar, no omoe/mizar semantics changed).

TASK-DONE pi05-omoe-orin-harness-reconcile
