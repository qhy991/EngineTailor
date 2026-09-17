---
slug: pi05-omoe-orin-fair-anchor
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: e2e_candidate_ms
metric_before: 364.67
metric_after: 364.67
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_pi05
precision: bf16
fp8_baseline_attr:
summary: "Fair apples-to-apples scoreboard under one contract: at matched dense M=968 omoe tip 364.7 ms vs PhyAI flashinfer+graph 332.8 ms → fair gap +31.9 ms (≥20); matching M closed 33 of the raw 65 ms (L∝M). Residual is flashinfer-only paged attention + full-step graph coverage (PhyAI rejects sdpa). recommended_next = flashinfer P1 (BLOCKED: absent from tip env). Partner-~200 = cheaper-L quant / prefix-reuse / fewer-steps class → NOT a cold bf16 10-step target. Tip unchanged; gate PASS @8e-3."
---

# RESULT — Pi05 omoe Orin: fair-anchor + next-lever probe (PhyAI / partner-200)

**Slug:** `pi05-omoe-orin-fair-anchor` · **Hardware:** 1× Jetson Orin (sm_87),
`CUDA_VISIBLE_DEVICES=0` (lease) · **Model:** π₀.₅ (`pi05_libero_base`), bf16 ·
**Workload:** B=1 cold action-chunk, 10 flow steps, 3 cameras (omoe seeded
Task/State/Action masks), model-step only · **Acceptance authority:**
`omoe.gate_pi05` (bar 8e-3). **Worker:** `claude-opus-4-8[1m]`, 2026-07-24,
tip env `.venv-gr00t` (torch 2.11.0+cu130), PhyAI env `phyai/.venv` (torch
2.11.0+cu130, flashinfer 0.6.12). **Measurement / ENABLE cell — no tip-path
edits, no oracle/gate edits, no mizar edits.**

## Env ambiguity note (resolved)

The dispatch `/goal` line said "conda env sglang"; `.task-contract.json` pins
only the commands (no env), and **TASK.md §4 + `.worker-prompt.txt` both name
`.venv-gr00t`**. I used `.venv-gr00t` (TASK authority) for every omoe/gate/bench
run, and `phyai/.venv` for PhyAI (per TASK §4 comment). `python -m omoe.smoke`
PASSes under `.venv-gr00t`, confirming the correct env.

---

## TL;DR

The standing "~60 ms behind PhyAI" number was an **apples-to-oranges artifact**:
PhyAI's `--raw` request feeds `lang_lens=1`, and PhyAI's scheduler then *buckets
away* the padded language dimension, prefilling only **M=769** tokens
(`3×256 img + 1 lang`), while omoe's seeded input is a **dense M=968**
(`3×256 img + 200 padded lang`, of which 138 are real). Under one contract
(same box, same timer, matched **dense M=968**):

| System | Config | M | lang (real/pad) | n_img_tok | **median ms** | min/max | std |
|---|---|--:|--:|--:|--:|--:|--:|
| **omoe tip** | `forward_candidate` (COMPILE=1, STAGES=LA, CUSTOM_OPS=down, GRAPH=1, ATTN=sdpa) | 968 | 138 / 200 | 768 | **364.67** | 361.65 / 370.44 | 3.58 |
| **PhyAI fair** | `engine.step`, flashinfer, cuda_graph, lang_lens=200 | 968 | 200 / 200 | 768 | **332.82** | 332.05 / 333.21 | 0.51 |
| PhyAI raw (ref) | `engine.step`, flashinfer, cuda_graph, lang_lens=1 | 769 | 1 / 1 | 768 | 299.73 | 299.28 / 300.10 | 0.31 |
| PhyAI sdpa (ablation) | `engine.step`, **attn=sdpa** | — | — | — | **UNSUPPORTED** | — | — |

- **Raw gap** (unfair, M mismatch): 364.67 − 299.73 = **64.9 ms** (= the cited ~60 ms).
- **L∝M validation**: PhyAI 769→968 (+199 tok) costs **+33.1 ms** — so matching M
  closes **33 of the 65 ms** raw gap. Half the "gap" was PhyAI under-loading.
- **Fair gap** (matched dense M=968): 364.67 − 332.82 = **+31.85 ms** → **≥ 20 ms**.

**Fork = B.** The 31.85 ms residual is real. Named below; `recommended_next =
flashinfer paged attention` — **but it is currently BLOCKED**: flashinfer is
absent from the tip env, so the ≥1.2× microbench gate cannot be run in-session.

**Verdict: ENABLE** — durable fair-anchor harness + the fork decision; tip
defaults unchanged, `GATE PASS` @8e-3.

---

## 1. Decision protocol trace

**(1) MEMORY.** `recipes/INDEX.md` + `EXPERIENCE.md`: the pi05/Orin op-class is
past three bf16-floor STOPs (`triton-flash-headdim256` ANTI, `geglu-frontend`
ANTI, `bf16-attn-v` STOP, `consecutive_stops=2`). Tip anchor **340.9 ms**
(`bf16-gemm-nt-largek-sm87-cublas-fallback` WIN = CUSTOM_OPS=down; 383.9→340.9).
The `harness-reconcile` cell already resolved the **mizar** 383-vs-103 conflict
(103 = identical-obs reuse artifact; cold = 385.5; omoe 384 ≈ parity). This task
is the **PhyAI** analogue + partner-200 audit. Per non-goals I did **not**
dispatch a 3rd blind bf16 custom-op STOP and did **not** reopen INT8/FP8.

**(2) EVIDENCE.** Reused/extended `scratch/align_pi05_omoe_vs_phyai.py`
(CUDA-Event, warmup=3/timed=5, median; model-step only) — the same timer PhyAI's
own `examples/pi05/run_pi05.py` uses. omoe path = `forward_candidate` (tip
defaults). Confirmed omoe prefix geometry from `model_pi05.py:29` (3×256 + 200 =
968 dense) and PhyAI's bucketed pack from `scheduler_ws1_pi05.py:247,560`
(`n_per_sample = image_token_count + min(bucket ≥ max_lang)`).

**(3) HYPOTHESIS (falsifiable).** *If* the ~60 ms omoe−PhyAI gap is mostly PhyAI
doing less L-stage work at `lang_lens=1`, *then* forcing PhyAI to the same dense
M=968 (`lang_lens=200`) collapses the gap below the 20 ms noise/decision bar.
**Falsified in part:** matching M closes only 33 of 65 ms; a **31.85 ms** residual
survives → there is a genuine backend/graph advantage, not just a workload skew.

**(4) TRY.** Added `--phyai-lang-lens` to the align harness; measured omoe tip +
PhyAI at {raw M=769, fair M=968} + a PhyAI **sdpa** attempt at M=968. Smoke PASS
before/after edits. No tip-path source touched.

**(5) JUDGE.** Fork B (gap ≥20 ms). Residual named (§3). WIN path (land
flashinfer) is **blocked by the env** (flashinfer not in `.venv-gr00t`; vendor
policy forbids in-session install → escalate). So the merge-eligible outcome is
**ENABLE**: the harness + scoreboard + fork are durable substrate that unblock
the P1 flashinfer decision. Partner-200 audited to **not-a-cold-path** (§4).

---

## 2. Fair scoreboard (Deliverable A) — method

All rows same box (Orin sm_87, dev 0), same torch (2.11.0+cu130), B=1, bf16, 3
images, 10 flow/inference steps, CUDA-Event timer (warmup=3, timed=5, **median**),
**model-step only** (no preprocess/tokenize; actions stay on GPU). Raw JSONL:
`runs/pi05-omoe-orin-fair-anchor/fair_scoreboard.jsonl`.

**Why M=968 is the fair contract.** omoe never unpads: its L-stage GEMM/MLP runs
dense over all 968 prefix positions (768 image + 200 lang; 138 lang are real, the
rest padding still consume GEMM FLOPs). PhyAI's scheduler explicitly *avoids*
padding-row GEMM work by bucketing the lang dim to the smallest bucket ≥ the real
lang length. At `lang_lens=1` PhyAI computes only 769 tokens; forcing
`lang_lens=200` (= `tokenizer_max_length`, always a bucket) makes PhyAI compute
the identical dense 968. That isolates the L∝M workload term so the remaining gap
is attributable to the **engine stack**, not to how much prefix each side chose to
process.

**Irreducible mismatches (documented, not forced equal).** (a) Token *values* are
shape-matched, not bit-identical across stacks (latency is shape-driven; the fair
lever is M). (b) At M=968 PhyAI treats all 200 lang + all 3 images as *attended*,
whereas omoe masks 62 padding-lang + the 1 empty camera in **attention** (the
dense GEMM is still 968 both sides). This makes PhyAI do *slightly more* attention
work than omoe at matched M, so the 31.85 ms residual is a **conservative
(under-)estimate** of PhyAI's true stack advantage.

**omoe anchor vs session.** Tip anchor is 340.9 ms (`CUSTOM_OPS=down + STAGES=LA`,
med-7 owner). This session's median is **364.67 ms** (min 361.65) — within the
"session noise ~360 OK; report both" band the TASK allows, and matching the
headroom-citation's 361 ms. The fork uses the same-session PhyAI numbers, so the
gap is internally consistent regardless of the 341-vs-365 session offset.

---

## 3. Decision fork (Deliverable B) — FORK B (gap ≥ 20 ms)

Fair gap **+31.85 ms** ≥ 20 ms ⇒ name the residual + recommend a lever.

**The residual is flashinfer-only paged attention + full-step graph coverage.**
The decisive evidence is an *architectural* one, surfaced by the sdpa ablation:
PhyAI's pi0.5 stack **refuses** to run on anything but flashinfer —
`modeling_pi05.py:81` raises `ValueError: AR / Diffusion paged stacks are
flashinfer-only (GPU); got attn_backend='sdpa'. pi0.5 inference requires
backend='flashinfer'`. So PhyAI's advantage cannot be decomposed by swapping its
attention to sdpa (the option does not exist); its edge is *inseparable from* the
flashinfer-paged design. The two components of that edge, against omoe's tip:
- **Attention backend.** PhyAI uses flashinfer paged prefill for L + expert; omoe
  uses inductor-compiled **eager/sdpa** attention (no flashinfer on sm_87). omoe's
  own attention is already at the sm_87 bf16 floor for what's installed
  (`triton-flash-headdim256` ANTI: a hand flash is 0.50× mem-eff SDPA at
  head_dim 256; total L attention ~15 ms).
- **Graph coverage.** PhyAI captures the **whole step** (V+L+A) under one CUDA
  graph (`use_cuda_graph=True`); omoe's tip graphs **only the A-stage** denoise
  (STAGES=LA compiles L via inductor but does not full-graph the V+L prefix), so
  omoe carries more per-launch host overhead in V+L.

**recommended_next = flashinfer paged attention on the omoe tip (P1).** Gate it
on a microbench ≥1.2× (L-prefill attention on Orin sm_87, head_dim 256, M=968)
**and** e2e ≥20 ms / ≥5% vs 340.9, per budget. **BLOCKER (escalate):** flashinfer
is **not importable in the tip env** (`.venv-gr00t`: `ModuleNotFoundError`; smoke
shows `flashinfer_prefill SKIP`). Vendor/env policy forbids installing tip
packages in-session, so the ≥1.2× microbench cannot be run here. The P1 lever's
prerequisite is: **land an sm_87 flashinfer build into the pinned tip env**, then
microbench the L-prefill attention before any tip edit. Until then this is an
env-blocked P1, not a dispatchable optimization.

> Note: this is **fork B**, so the fork-A action ("escalate partner-200 as
> SLA/harness, don't open flashinfer") does **not** apply. Partner-200 is still
> audited independently below (Deliverable C).

---

## 4. Partner ~200 ms reconcile (Deliverable C) — NOT a cold-path target

**Where ~200 comes from.** `campaigns/pi05-omoe-orin/tasks/pi05-omoe-orin-native-int8-ops.md`
frames it exactly: *"partner ~200+ ms class via **cheaper L GEMMs**"* — i.e. a
**quantized** L stage, and explicitly a *stretch target, not the WIN bar*. It is
not a bf16 figure. Audited against the cold bf16 / 10-step / 3-camera /
distinct-obs contract, every lever that reaches sub-cold latency violates a
contract term:

| Lever | Where | Effect | Why it is NOT this contract |
|---|---|---|---|
| **Quantized L GEMMs (fp8/int8)** | mizar `test_perf_configs.py` profiles `unified-fp8-l`, `separated-int8-l`, `unified-int8-vla`, … | "cheaper L GEMMs" → the ~200 class | **Non-goal**: no INT8/FP8/quant reopen. Belongs to the native-int8-ops cell, not this bf16 cell. |
| **Prefix-reuse / identical-obs** | mizar identical-obs → 102 ms (`harness-reconcile` §2); omoe `iterative-denoise-graph-replay` A-stage reuse | L-prefix KV silently reused when obs is byte-identical | Different **workload** (repeated identical (prompt,images)); omoe `prefix_cache.py` is **not wired** into the pi05 tip. De-scoped (owner excludes chasing ~100). |
| **Fewer flow steps** | mizar `num_flow_steps` 10/5/1 | ~10.5 ms/step ⇒ 5 steps −~50 ms, 1 step −~95 ms | Violates the **10-step** contract term. |
| **Fewer cameras** | omoe/PhyAI n_img | each view = 256 tokens; 1 img ⇒ M≈456 | Violates the **3-camera** contract term. |
| **use_mizar_kernel** | mizar custom kernel dispatch | mizar-only attention kernel | mizar-internal; we do not edit mizar; no omoe path. |
| **Host vs GPU timer** | PhyAI example + this harness both CUDA-Event | — | A host `perf_counter` timer would read **higher**, not ~200. Ruled out as a source. |
| **Cold-compile excluded** | all harnesses warmup before timing | — | Already the cold-steady contract; not a source. |

**Verdict: partner-~200 is NOT a cold bf16 10-step target — it is a reproducible
recipe only under a *different precision or workload*** (quantized cheaper-L GEMMs,
or the prefix-reuse regime, or fewer steps/cameras). Under the frozen contract the
floor is **~333 ms (PhyAI flashinfer) / ~365 ms (omoe tip)**; no bf16 cold-path
recipe reaches ~200 ms. The ~200 class is owned by the **quant** lever
(native-int8-ops), out of scope here.

---

## 5. Gate + smoke (accept authority)

- `python -m omoe.smoke` — **SMOKE PASS** (before and after the harness edit).
- `python -m omoe.gate_pi05` — **GATE PASS** (candidate-vs-oracle rel err
  **5.859e-3** vs bar 8e-3; oracle self-consistency max|Δ|=0.000e+00; shape
  (1,50,32) finite). e2e oracle latency printed = **900.2 ms** median-5 (min
  878.6 / max 913.7).
- `python -m omoe.gate_pi05 --negative-control` — **CONTROL PASS** (gate convicts
  a deliberately broken skip_L candidate: rel err 1.169e+00 ≫ 8e-3).
- `python -m omoe.bench_pi05 10` (contract benchmark) — **881.4 ms** median-5
  (min 878.9 / max 883.4; ratio 1.09× vs frozen mizar-eager 810.2).
  *Caveat (documented, pre-existing):* `bench_pi05` times the **eager oracle**
  forward, not `forward_candidate`; the tip number is the align-harness
  `forward_candidate` (364.67 ms, §Scoreboard). The contract's
  `primary_metric=e2e_candidate_ms` is therefore delivered by the align harness,
  with `bench_pi05` recorded here for registration completeness. (Same harness
  caveat the `harness-reconcile` cell flagged; no harness edit made.)

No oracle/gate/mizar semantics were touched. `AGREE_RELERR_BAR` left at 8e-3.

---

## 6. Variants kept (VERDICT docstrings)

- `scratch/align_pi05_omoe_vs_phyai.py` — **ENABLE.** Extended the fair-anchor
  harness with `--phyai-lang-lens` (force PhyAI to omoe's dense M=968, defeating
  its lang-bucket) + self-describing M / lang / n_img reporting on both sides.
  Durable substrate: converts the muddled "~60 ms" into a clean, reproducible
  "+31.85 ms residual at matched M=968, flashinfer-only", which is what a future
  P1 flashinfer decision needs. Default `--phyai-lang-lens 200` = fair; `1` = raw.

---

## 7. Cost / provenance

- Wall: ~0.5 h (omoe compile+bench ~4 min; PhyAI ×4 configs ~load 13 s each +
  graph capture; gate ×2 + bench). Model load ~90 s (omoe) / ~13 s (PhyAI).
- Candidates landed on tip: **0** (measurement/ENABLE; tip defaults unchanged).
- GPU: `CUDA_VISIBLE_DEVICES=0` only (lease). No other device inspected.
- Recipes consulted: `bf16-gemm-nt-largek-sm87-cublas-fallback` (tip anchor),
  `triton-flash-headdim256-sm87-shared-mem-floor` (attn floor),
  `iterative-denoise-graph-replay` (reuse regime), `torch-compile-fusion-reopens-graph-replay-stop` (LA tip).
- Prior cells reused: `pi05-omoe-orin-harness-reconcile` (mizar 383/103 resolution),
  `pi05-omoe-orin-scoreboard` (stage split).

## Deliverables checklist
- [x] **A. Fair scoreboard** — §2 table; median + M/lang/n_img per side; fair gap +31.85 ms.
- [x] **B. Decision fork** — §3 FORK B; residual named (flashinfer-only paged attn + graph coverage); recommended_next = flashinfer P1 (env-blocked → escalate).
- [x] **C. Partner-200 audit** — §4; verdict NOT-a-cold-path (quant/reuse/fewer-steps class).
- [x] **D. Non-goals honored** — no 3rd blind bf16 STOP; no INT8/FP8; no oracle/gate/mizar edit; no WIN claimed from measurement.

**recommended_next (for Manager):** P1 = flashinfer paged L-prefill attention on
the omoe tip, **gated first on landing an sm_87 flashinfer build in the pinned tip
env** (currently absent → escalate as an env prerequisite), then a ≥1.2×
L-attention microbench + ≥20 ms/≥5% e2e before any tip edit. If the env cannot get
flashinfer on sm_87, the cold bf16 floor stands at ~365 ms (omoe) vs ~333 ms
(PhyAI) and the cell should record STOP-at-floor rather than burn a blind stop#3.

TASK-DONE pi05-omoe-orin-fair-anchor
