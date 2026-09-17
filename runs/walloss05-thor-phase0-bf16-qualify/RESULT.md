---
slug: walloss05-thor-phase0-bf16-qualify
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: faithful gate blocked before model load by missing flash_attn; no action output or latency denominator was produced
metric_name: bf16_fused_rmsnorm_e2e_action_chunk_ms
metric_before:
metric_after:
metric_direction: lower
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: thor-phase0-pin-bf16
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The owner-reviewed Thor source/checkpoint pin verifies, but the frozen shared venv cannot import the gate-required flash_attn package, so no BF16 oracle/candidate acceptance or timing denominator is admissible.
direction_evidence: RESULT.md
direction_reopen_trigger: A single-owner Phase-0 environment action installs and freezes a Thor-compatible flash-attn distribution in the shared Wall-X venv, after which a new read-only qualification reruns the unchanged faithful gate first.
stop_reason: CORRECTNESS_FAIL
summary: Thor source and checkpoint provenance plus CPU checks passed, but the sole faithful gate failed on missing flash_attn before model load, so control and timing remained inadmissible.
---

# RESULT — Wall-OSS-0.5 Thor BF16 Phase-0 qualification

## Terminal verdict

**FAIL / TESTED_FAIL / CORRECTNESS_FAIL.** The source/checkpoint pin, focused
tests, and both smoke runs passed. The one configured faithful gate ended in
exactly one terminal `GATE FAIL`:

```text
runtime failure: ModuleNotFoundError: No module named 'flash_attn'
GATE FAIL — ModuleNotFoundError: No module named 'flash_attn'
```

This is not the TASK-authorized missing-FlashInfer vendor skip. The pinned
official Wall-X runtime imports `flash_attn_func`, and the protected loader
requires the vision backend to remain FlashAttention-2. The frozen shared venv
contains neither an importable `flash_attn` module nor `flash-attn` package
metadata. This read-only task forbids installing a package, changing the vision
backend, editing Wall-X, weakening the loader/gate, or retrying the gate.

No model output was produced. Therefore oracle self-consistency, rel-L2,
cosine, max-abs, output shapes, oracle/candidate paths, the negative control,
and both latency denominators are unavailable. `metric_before` and
`metric_after` are intentionally blank; no historical number is relabeled as a
fresh Thor measurement.

## Five-step decision protocol

1. **MEMORY** — Consulted `recipes/INDEX.md`, both TASK-declared recipes, and
   the Wall-OSS entries in `EXPERIENCE.md`.
   `rmsnorm-fused-kernel-substitution=HELD` as the inherited reuse-first
   denominator and gate-authority rule. `fixed-contract-vla-megagraph-ladder=HELD`
   as the later boundary-ladder rule; it explicitly requires a qualified
   current baseline before graph work. These are decision procedures, not
   transferred Thor speed claims.
2. **EVIDENCE** — Read the `omoe-profiling` skill. The TASK expressly forbids a
   profile/graph candidate in this Phase-0 measurement, so no wall-share,
   kernel-share, NSYS, or NCU claim was manufactured. Instead the decisive
   admission evidence was the exact gate plus the required provenance,
   environment probe, focused tests, and smoke.
3. **HYPOTHESIS** — The owner-reviewed `c354103` pin plus the frozen Wall-X
   environment would admit the unchanged BF16 eager oracle and inherited
   `fused_rmsnorm` candidate. This falsifiable admission hypothesis failed:
   source/checkpoint identity held, but the gate-required vision dependency was
   absent.
4. **TRY** — Ran the configured faithful gate once under the shared lock on
   leased `CUDA_VISIBLE_DEVICES=0`, after a quiet `nvidia-smi pmon` census. It
   failed before model load. No source, test, recipe, campaign, external
   Wall-X, checkpoint, package, site-package, symlink, or configuration was
   changed; no candidate or retry was attempted.
5. **JUDGE** — The TASK says a red faithful gate is `FAIL / TESTED_FAIL` with
   `CORRECTNESS_FAIL`. The dependent control and benchmarks were not legal
   after failed acceptance. Reopen only after a single owner repairs and
   re-freezes the shared environment with a Thor-compatible `flash-attn`, then
   dispatch a fresh read-only run starting at the unchanged gate.

## Required evidence

### Provenance and target

| Item | Observed |
|---|---|
| task base | `d2ffbba3673100b0bdd2ed83fe3877d7ac3da19e` |
| initial tree | `a48e9e9d520a836b7b89640246e3cafb265fd0dd` |
| final worker commit | `53c4e58feb535134d06fa8a44bf007342e8040fd` |
| final tree | `a48e9e9d520a836b7b89640246e3cafb265fd0dd` |
| worker diff | empty provenance commit; zero changed paths |
| Python | `3.12.3`, pinned Wall-X venv |
| Torch / CUDA | `2.12.0+cu130` / `13.0` |
| GPU / lease | NVIDIA Thor, SM110, BF16 supported, `CUDA_VISIBLE_DEVICES=0` |
| shared lock | `/home/wwxq/Projects/users/wangxiaojian/shared/thor-gpu.lock`, device 66305 inode 31487090 |
| foreign compute census | none; only Xorg and gnome-shell type-G processes |
| Wall-X HEAD | `35831a3071ca837b10dcdd568aa9d0d2961a1546` |
| imported Wall-X | `/home/wwxq/Projects/users/caozhisen/wall-x/wall_x/__init__.py` |
| runtime closure SHA-256 | `0731546e4b1fa34a765da5791cf96efb24ca3493124e21629fa592b1c7d6e082` |
| checkpoint revision | `b7dc23a82dbf70a65859c9fdd596703234597028` |
| model SHA-256 | `37f8f327d3f9c27f056ed078db43c0e39b8caf3df0dc0163cdb8cf92c167968a` |
| Thor sidecar | 1159 bytes, SHA-256 `43b63cb60c091c85b2fa80a098dbc3a1346bc4ef96001cab56c840ac2c84a4c0` |
| workload | B=1, two 448x448 cameras, H=32, D=26, ten flow steps, BF16 |

All nine semantic checkpoint inputs passed their pinned size and SHA-256
checks. Config verification resolved 36 language/action layers, 32 vision
layers, `qwen2_5_vl`, the two fixed cameras, H=32, D=26, and ten flow steps.
The loader's targeted runtime/build closure check passed; Wall-X changes are
confined to its explicitly waived `workspace/wall-oss-kersor/**` subtree.

### CPU checks and vendor inventory

| Command | Result |
|---|---|
| `/usr/bin/python3 -m pytest -q -p no:cacheprovider tests/test_loader_walloss_thor.py` | **PASS**, 11/11 in 0.04 s |
| initial pinned-venv `python -m omoe.smoke` | **SMOKE PASS** |
| final pinned-venv `python -m omoe.smoke` | **SMOKE PASS** |
| `scripts/probe_vendor_env.py --require` | exit 1, authorized measured vendor skip: FlashInfer absent |

The vendor probe recorded Torch `2.12.0+cu130` and Triton `3.7.0` present;
FlashInfer, DeepGEMM, sgl-kernel, SGLang, and `flash_attn.cute` absent. A
follow-up read-only import lookup established that the entire `flash_attn`
module and `flash-attn` distribution are absent. No package operation occurred.

### Acceptance and metric disposition

| Required item | Result |
|---|---|
| faithful gate | **GATE FAIL**, missing `flash_attn`, before model load |
| terminal `GATE PASS` count | 0 |
| oracle exact self-consistency | unavailable; oracle did not load |
| candidate rel-L2 / cosine / max-abs | unavailable |
| output shape / dtype / finite | unavailable |
| runtime attention / TF32 manifest | unavailable; bundle did not load |
| negative control | not run; dependent faithful admission was red |
| eager oracle benchmark | not run; no accepted oracle |
| fused-RMSNorm benchmark | not run; no accepted candidate |
| `bf16_fused_rmsnorm_e2e_action_chunk_ms` | unavailable; no latency claim |

Evidence is retained untracked under `evidence/`, including provenance,
focused-test, smoke, vendor-probe, and faithful-gate receipts.

## Recipe outcomes

- `rmsnorm-fused-kernel-substitution=HELD` — it required reuse of the inherited
  fused variant and end-to-end gate judgment rather than inventing a kernel or
  trusting an op filter. No Thor performance transfer is claimed because the
  gate never admitted the model.
- `fixed-contract-vla-megagraph-ladder=HELD` — it requires a qualified
  fixed-contract baseline before graph coarsening. The missing acceptance
  dependency stops the ladder at admission; no graph/profile candidate was
  legal in this task.

## Source, variant, and delivery disposition

- Product/default/vendor/dependency/oracle/gate/benchmark/harness edits: **0**.
- Optimization candidates or new variants: **0**.
- Existing variants and `VERDICT` docstrings remain unchanged.
- Worker-owned commit: one required empty provenance commit only.
- `RESULT.md` and raw `evidence/` remain uncommitted.
- Integration policy: archive-only; do not merge a performance claim.

TASK-DONE walloss05-thor-phase0-bf16-qualify
