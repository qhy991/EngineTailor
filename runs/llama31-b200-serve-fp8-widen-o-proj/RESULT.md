---
slug: llama31-b200-serve-fp8-widen-o-proj
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: b16_decode_whole_step_gpu_ms_step
metric_before: 4.5221
metric_after: 4.5490
metric_direction: lower
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: decode-body-fp8-layer-mask=HELD;selective-lm-head-fp8-decode=NOT_APPLICABLE;fp8-b1-stage1-razor-rejects-faithful-fusion=HELD;prefill-fp8-role-layer-mask-razor-recovery=NOT_APPLICABLE
summary: Widening DeepGEMM block-scale fp8 from the tip MLP roles to o_proj (+qkv) is FAITHFUL at B=16 (top-1 vs bf16 98.98%/99.06%) but net-NEGATIVE on GPU time at the served M=16 (incremental whole-step −0.027/−0.067 ms/step, 0/12 rounds favorable); only gate_up is large enough to recoup the fixed fp8 overhead, so o_proj/qkv stay env-gated default-OFF and the tip is unchanged.
---

# RESULT — llama31-b200-serve-fp8-widen-o-proj (LS17, cell 10, direction fp8-widen-o-proj)

Widen the Qwen-proven DeepGEMM block-scaled fp8 decode role mask from the tip's
MLP-only roles (`gate_up,down`, landed `a12e259`, +7.24% c16) to ALSO cover the
attention-side non-MLP decode projections — `o_proj` first, optionally `+qkv` —
and prove ≥5% same-session VibeSys c16 + faithful-at-98% before any default flip.

**Disposition: `STOP` (hypothesis falsified — not a razor block).** The widened
roles are *faithful* at B=16 but do **not** save GPU time at the served decode
shape (M=16): they are net-**negative**. There is no ≥5% c16 story, so per the
win_bar the tip default is kept unchanged and the new roles ship env-gated
default-OFF. Worker-owned source is committed (`e494ef3`); the durable role-mask
kill switch is retained for a future M-regime that could flip the sign.

- **Base / tip:** `f12a086` (LS16 post-fp8 tip board). conda `sglang`,
  Python 3.12.13, torch 2.11.0+cu130.
- **Commit (worker-owned):** `e494ef3` — `omoe/backends/fp8_gemm.py` (role mask +
  `llama_decode_linear_fp8`), `omoe/model_llama.py` (`forward_static_batched`
  o_proj/qkv call sites). No `Llama.__init__` / oracle / gate / harness edits.

---

## 0. Contract, memory, GPU lease

`.task-contract.json` read first — complete v1 contract, `warnings: []`; no field
needed legacy inference. `source_sha256`
`bfe3750d…` matches. Precision contract is **bf16** (the gate is `omoe.gate_llama`,
which never exercises `forward_static_batched`); this task widens the fp8 decode
role mask and must prove its win on the batched decode path directly.

**GPU lease / exclusivity.** Leased device `CUDA_VISIBLE_DEVICES=0` (`.gpu-lease`
== `0`), UUID **`sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`**. Idle at 0 MiB / 0%
util at session start and between measurements; I never inspected or selected
another GPU. Neighboring leases ran on **other** physical GPUs (index 2 held ~22
GiB busy throughout). Host `loadavg` ranged **~28–35** across the session
(CPU-contended neighbors on other GPUs; my leased GPU stayed exclusive) — the
same host-bound regime LS11/LS15 documented for the B=1 path.

**Memory / recipes consulted.** `recipes/INDEX.md`; `EXPERIENCE.md`
(fp8-decode-impl WIN, gate-probe ENABLE, postattn scoreboard); the four TASK
`recipe_ids` (§6); `blockscaled-fp8-scope-by-M` (the M-axis crux). Prior RESULTs:
`runs/llama31-b200-serve-fp8-decode-impl/RESULT.md` (the MLP WIN + its exact
CUDA-event/teacher-forced harnesses, reused here), `.../serve-postattn-scoreboard`
(the per-role ms/step table). Auto-memory `omoe-deepgemm-fp8-decode-m16-win`,
`omoe-c16-ab-warmup-ramp`, `omoe-shell-sete-pkill-bg-launch-gotcha`.

---

## 1. Decision-protocol trace

### (1) MEMORY
The MLP fp8 WIN (`a12e259`, LS15) reclaimed **0.349 ms/step** at decode M=16 by
halving the weight traffic of the two *largest* decode weights (gate/up 1.334 +
down 0.776 ms/step bf16). The postattn scoreboard's role table lists the
remaining non-MLP GEMMs: **o_proj 0.349, qkv 0.236, lm_head 0.160 ms/step**
(bf16). The Qwen campaign cleared selective-role FP8 on non-MLP linears *when
M-effective and the razor held*. The governing question is therefore whether
o_proj/qkv are large enough at M=16 for fp8 to win — `blockscaled-fp8-scope-by-M`
warns the payoff is shape-dependent and shrinks with the weight size.
ANTI `fp8-b1-stage1-razor-rejects-faithful-fusion` → **check the B=16 margin
FIRST** (its B=1 single-KV amplifier is absent in batched decode).

### (2) EVIDENCE
Two isolated CUDA-event GPU A/Bs at the served decode shape, reusing the exact
harnesses from the MLP WIN (`focused_fp8_ab.py`, `probe_gemm_backends.py`),
adapted to switch the **role mask** rather than the master switch.

**Isolated M=16 single-GEMM (round-blocked, ms/step ×32 layers)** —
`evidence/probe_role_gemms.json`:

| role | shape (N,K) | bf16 | rowwise | deepgemm | dg saving vs bf16 |
|---|---|---:|---:|---:|---:|
| **qkv** | (6144, 4096) | 0.3772 | 0.5259 | 0.5259 | **−0.1487** |
| **o_proj** | (4096, 4096) | 0.4610 | 0.5252 | 0.4603 | **+0.0007** |
| gate_up | (28672, 4096) | 1.4464 | 1.2223 | 0.9186 | +0.5278 |
| down | (4096, 14336) | 0.8268 | 0.9194 | 0.9843 | −0.1575 |

The mechanism is unambiguous: **fp8 only wins when the weight is large enough
that halving its traffic beats the fixed fp8 act-quant + kernel overhead.** Only
`gate_up` (117 M params) clears it (+0.528); `o_proj` (16.7 M) is break-even
(+0.001); `qkv` (25 M but N=6144) and even `down` in isolation are net losses.
The tip MLP WIN is carried by `gate_up`; `down` rides along as a paired net
positive (gate_up+down together −0.37 ms/step). The widen roles have no such
large partner.

### (3) HYPOTHESIS (falsifiable)
*Widening DeepGEMM block-scale fp8 to o_proj (and optionally qkv) reclaims enough
of their bf16 GEMM time to lift same-session c16 by ≥5% while staying ≥98%
faithful at B=16.* The isolated table already predicts sub-bar; the whole-step
A/B is the decisive test.

### (4) TRY — focused B=16 whole-step A/B (faithfulness + realized saving)
One resident Llama-3.1-8B; `evidence/focused_widen_ab.py`
(→ `evidence/focused_widen_ab.json`). Reference = bf16 free-run (master OFF);
each arm teacher-forced against the SAME bf16 trajectory over 160 steps × B=16 =
2560 comparisons. Saving = round-blocked (12 rounds × 50 replays) CUDA-event GPU
time of the full served decode graph, incremental vs the **tip** arm (only the
new role's GEMM differs). TPOT = served tip 4.45 ms.

**Faithfulness (vs bf16 reference; floor 98% ⇒ allow 51 miss of 2560):**

| arm (roles) | top-1 vs bf16 | margin | vs-tip flips | tip-rel token Δ | faithful |
|---|---:|---:|---:|---:|:--:|
| bf16 self-check | 2560/2560 = 100.000% | +51 | — | — | ✓ (harness valid) |
| tip `gate_up,down` | 2538/2560 = 99.141% | +29 | — | — | ✓ |
| **+o_proj** | 2534/2560 = **98.984%** | +25 | 19 | +4 | **✓** |
| **+o_proj,qkv** | 2536/2560 = **99.062%** | +27 | 17 | +2 | **✓** |

Both widen arms clear the 98% razor with margin — **faithfulness is NOT the
blocker** (the ANTI's B=1 amplifier is absent at B=16, as predicted).

**Realized incremental GPU saving vs tip (whole served decode step, under graph):**

| arm | ms/step | incr saving vs tip | % of tip | rounds widen faster | projected c16 |
|---|---:|---:|---:|:--:|---:|
| tip `gate_up,down` | 4.5221 (min 4.5212 / max 4.5226) | — | — | — | — |
| **+o_proj** | 4.5490 | **−0.0269** | −0.59% | **0/12** | **−0.47%** |
| **+o_proj,qkv** | 4.5887 | **−0.0665** | −1.47% | **0/12** | **−1.17%** |

The tip arm's spread is ~0.0014 ms while the regression is 0.027–0.066 ms; in
**0 of 12** round-blocked rounds is either widen arm faster. The sign is
rock-stable: widening is a small but real **GPU-time regression**, and the
projected incremental c16 is **negative**.

### (5) JUDGE — `STOP`, default-OFF, tip unchanged
The hypothesis is falsified. The contract's designated GEMM-sizing authority
("focused B=16 distinct-row CUDA-event GPU A/B sizes the GEMM saving") returns a
**negative** whole-step saving, so there is no path to ≥5% c16 — a c16 A/B can
only translate a *positive* per-step GPU saving into throughput, and this change
is a pure device-side decode-GEMM swap with no host-side effect. Running the
4-arm c16 (≈40 min exclusive GPU + prewarm, high noise-invalid risk at
loadavg 33+) would spend budget only to confirm ≤0%. Per the budget ("exactly 1
candidate … if the c16 stays sub-5% ⇒ STOP env-gated default-OFF") I **do not**
run it. The o_proj/qkv roles ship env-gated **default-OFF**; the tip default path
(`gate_up,down`) is byte-identical to `a12e259`.

**What would reopen it:** a served decode regime with larger effective M — e.g. a
higher continuous-batch `--capacity` so the per-step token count makes o_proj/qkv
weight traffic dominate the fixed fp8 overhead (the `blockscaled-fp8-scope-by-M`
axis) — or a cheaper/fused small-M activation quant that removes the ~0.15
ms/step fp8 overhead these small GEMMs cannot amortize. The role-mask substrate
(`ANE_LLAMA_DECODE_FP8_ROLES`) makes re-testing either a one-env-var flip.

---

## 2. Acceptance & guardrails (default/tip path stays green with the code present)

- **`omoe.smoke`:** PASS before and after every edit.
- **`omoe.gate_llama 128` (default env):** **GATE PASS** — top-1 127/128 = 99.2%,
  B=4 64/64 = 100%, prefix-KV reuse OK, "Paris" OK. Identical to the bf16 tip
  because the gate drives `forward`/`forward_fast`/`forward_fast_batched`, never
  `forward_static_batched` (the only consumer of the role mask).
- **Negative control:** **CONTROL PASS** — convicts the broken kernel (B=1 89.1%,
  B=4 92.2%, both correctly REJECTED).
- **Guard self-check:** `python orchestrate/guard.py
  task/llama31-b200-serve-fp8-widen-o-proj --worktree . --warnings-as-errors` →
  **`guard: PASS — judges and oracle untouched by this branch.`** (exit 0, on the
  committed state).
- **B=1 TG guardrail (`bench_llama --path fast`):** `forward_fast` /
  `forward_fast_eager` / `forward_fast_batched` reference **none** of the widen
  symbols (source introspection: `NONE`), so B=1 TG is **byte-identical to tip by
  construction** (ratio = 1.000 ≤ 1.01). The raw single-arm `--require-noise`
  bench (`/tmp/llama31-fp8-widen-o-tg.json`) read TG@4096 5.038 / TG@8192 5.239
  ms/tok — on-tip, host-load-inflated — and flagged `NOISE FAIL` (span 0.628 >
  0.300 ms) exactly as LS11/LS15 saw on this loadavg-33+ B=1 path; the
  by-construction identity is the authority.
- **Byte-identical OFF rollback:** with the default env (roles unset ⇒
  `gate_up,down`, master default ON) the o_proj/qkv branches take the unchanged
  bf16 `linear`; `ANE_LLAMA_DECODE_GEMM_FP8=0` forces the whole decode step back
  to bf16. Role parsing verified: unset→`{gate_up,down}`, `+o_proj`, `all`,
  junk-ignored all correct.

---

## 3. Kill-switch behavior (the shipped substrate)

`ANE_LLAMA_DECODE_FP8_ROLES` — comma-separated subset of
`{gate_up, down, o_proj, qkv}` (`all`/`*` = every role). **UNSET ⇒ tip default
`gate_up,down`** (MLP-only, byte-identical to `a12e259`). Read ONCE per
`forward_static_batched` call (baked into the captured decode graph). Composes
under the master switch `ANE_LLAMA_DECODE_GEMM_FP8` (default ON; `=0` ⇒ whole
decode step bf16) and backend selector `ANE_LLAMA_DECODE_FP8_BACKEND`
(`deepgemm` default | `rowwise`). This generalizes the LS15 single-env MLP switch
into a per-role mask with a byte-identical default — durable substrate kept even
though the measured o_proj/qkv roles are default-OFF.

---

## 4. Files / evidence

- **Worker-owned source (committed `e494ef3`):**
  - `omoe/backends/fp8_gemm.py` — `llama_decode_fp8_roles()`,
    `llama_decode_linear_fp8()` (+ rowwise/deepgemm helpers, VERDICT `STOP`
    docstring), reusing `_cached_dg_weight`/`_cached_fp8_weight`/`dg_linear`/
    `linear_fp8`.
  - `omoe/model_llama.py` — `forward_static_batched` reads the role mask once and
    branches `o_proj`/`qkv` (and MLP via `_mlp_fp8`) fp8-vs-bf16; function-local
    import; no `Llama.__init__`/oracle edit.
- **Evidence (untracked, `runs/llama31-b200-serve-fp8-widen-o-proj/evidence/`):**
  `focused_widen_ab.py` + `.json` (faithfulness + incremental saving),
  `probe_role_gemms.py` + `.json` (isolated per-role M=16 GEMM A/B).
- **Vendor:** DeepGEMM `fp8_gemm_nt` + `sglang_per_token_group_quant_fp8` (pinned
  conda `sglang` env; no install/upgrade in-session).

---

## 5. Before → after (the numbers that decided it)

| quantity | tip (`gate_up,down`) | +o_proj | +o_proj,qkv |
|---|---:|---:|---:|
| whole-step decode GPU (ms/step, M=16) | 4.5221 | 4.5490 | 4.5887 |
| incremental saving vs tip (ms/step) | — | **−0.0269** | **−0.0665** |
| projected incremental c16 | — | **−0.47%** | **−1.17%** |
| B=16 top-1 vs bf16 | 99.141% | 98.984% | 99.062% |

Widening moves GPU time the **wrong way**; faithfulness is comfortably clear.
Win bar (≥5% c16 both pairs + pooled) **NOT met** and cannot be — `STOP`.

---

## 6. Recipe outcomes (every TASK `recipe_id`, classified once)

- **decode-body-fp8-layer-mask = HELD.** Its core caution — *"local fp8 wins are
  not compositional; treat every role/mask composition as a fresh candidate
  requiring the full gate; do not infer safety from the microbench"* — held and
  was load-bearing: the isolated o_proj GEMM looked break-even (+0.0007), but the
  *composed* whole served step was net-negative (−0.0269). I re-measured the whole
  composition rather than trusting the isolated microbench, exactly as the recipe
  demands. Its layer-mask *recovery* lever did not fire (nothing to recover —
  faithfulness passed; a layer mask cannot fix a GPU-time regression, it only
  shrinks the already-negative saving).
- **selective-lm-head-fp8-decode = NOT_APPLICABLE.** The candidate deliberately
  leaves `lm_head` bf16 (TASK budget). The recipe's precondition ("lm_head
  dominates the remaining bytes/token") does not hold here — lm_head is 0.160
  ms/step and, by the same small-M overhead finding, its fp8 would need a top-k
  bf16 repair to even stay faithful. Not exercised.
- **fp8-b1-stage1-razor-rejects-faithful-fusion = HELD.** Per the ANTI I checked
  the B=16 faithfulness margin FIRST. Its explicit boundary — the B=1
  single-KV-feeds-all-steps amplifier is ABSENT in batched decode — held: both
  widen arms stayed faithful at B=16 (98.98% / 99.06%); the razor did **not**
  block. The blocker was GPU time, a different axis.
- **prefill-fp8-role-layer-mask-razor-recovery = NOT_APPLICABLE.** A B=1 *prefill*
  recipe (single-sequence-KV amplifier + per-role prefill layer-mask razor
  recovery). This task is the batched B=16 *decode* path — no prefill, no B=1
  amplifier, and the blocker is timing not a razor edge, so the layer-mask
  recovery lever has no purchase. Regime mismatch.

(Non-required but decisive: **`blockscaled-fp8-scope-by-M`** held strongly — the
fp8 payoff is shape-dependent and shrinks with weight size; at M=16 the small
o_proj/qkv weights fall on the losing side of that axis, which is the entire
finding.)

TASK-DONE llama31-b200-serve-fp8-widen-o-proj
