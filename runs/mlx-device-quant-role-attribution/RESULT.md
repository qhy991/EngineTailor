---
slug: mlx-device-quant-role-attribution
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: best_stable_device_timed_quant_scope_fraction_of_current_decode
metric_before: 0.0
metric_after: 0.0
metric_direction: higher
sla_target: 0.05
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;decode-m1-gemv-vs-e2e-hbm=HELD
summary: The repeated full-role buffer had exact single-buffer ownership, but its W8 true-null ratio CV was 13.199%, so the frozen timer SLA failed and quant attribution stopped.
---

# STOP / DEVICE_TIMER_UNSTABLE — repeated full-role MLX device timestamps

## Outcome

The sole formal five-round repeated-role calibration returned **STOP /
DEVICE_TIMER_UNSTABLE**. The changed measurement unit successfully placed four
complete 28-layer fused `gate_up` role passes—112 real affine-W8 QMM calls—on
one retained Metal command buffer per arm. The native generation token proved
that every arm produced exactly one successor, so this was **not** a hidden
auto-commit or split.

The timer nevertheless missed every frozen stability threshold:

- per-round B/A ratios were **0.935745, 1.196023, 0.812262, 1.114291,
  1.028903**;
- ratio median was **1.028903**, outside `[0.98, 1.02]`;
- ratio population CV was **13.199229%**, above 5%;
- all-duration population CV was **34.836717%**;
- label-A and label-B duration CVs were **43.362871%** and **21.948250%**.

The benchmark therefore stopped before the native-default wall baseline and
before every W4/W6 arm, exactly as the contract requires. The primary metric
remains **0.0%** against the 5% admission bar. No quant scope, model candidate,
product A/B, default change, or product speed claim exists.

## Contract and provenance

- Contract: v2, no warnings or legacy ambiguity;
  `python -m orchestrate.task_contract TASK.md --strict` printed PASS.
- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Snapshot manifest:
  `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`
  (7 files, 1,519,182,365 bytes, 311 BF16 tensors).
- Device: Apple M1 Pro, `applegpu_g13s`, 14-core GPU, 16 GiB unified
  memory, Metal 4.
- Runtime: immutable SoundMind Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3.
- Default:
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Lease: `CUDA_VISIBLE_DEVICES=0`; no CUDA or vendor probe was run. Every
  model/Metal command held `/tmp/ane-m1pro-metal.lock`.
- Measurement buffer policy: fixed before MLX device initialization at
  `MLX_MAX_OPS_PER_BUFFER=4096` and `MLX_MAX_MB_PER_BUFFER=512`.
- Probe ABI: v2; task-local dylib SHA-256
  `ec200d65958e7b1eab68f9026827312071e61503dd686a316f921a8caff26b2e`;
  compiler scan and object depfile agreed on all 133 MLX/metal-cpp headers.
- Accepted W8 `gate_up` pack: 187,170,816 bytes per complete real role pass,
  SHA-256
  `f3a64a4faa3ca29f1f23daef1eef9884f1efd7c3f157da7ed4d764ab7b4188d0`.
- Operation provenance SHA-256:
  `d40bcf477749de30c6304762e192747238bdef447d9173d5a3927858b36efb82`.

Installed-file integrity matched before build, after build, after the formal
run, and after gate/control:

```text
887238a83de95a7522b05291c494a018a1373ed11014ff7fa0f3b10ff4b837c9
```

Evidence artifacts remain ignored and uncommitted:

| Artifact | SHA-256 |
|---|---|
| `evidence/mlx-device-target-manifest-pre.json` | `111e8d627ebbd725d383c155dddecbb38e217fde51bdc6378ed7ae466a2a98cf` |
| `evidence/mlx-device-quant-role-attribution.json` | `90128fca2eaabe5e14293685ac44d16ee75fa77cd2d83888705939d93e37afb3` |
| `evidence/mlx-device-target-manifest-final.json` | `7af052b067e38545d258b840f288f48f77f37650a48004ec5c6fab60e5cf4764` |

## MEMORY — consulted recipes

`weight-only-w8-scoped-by-m-metal=HELD`.

The target still matches the recipe's B=1, M=1, weight-bandwidth-sensitive
decode regime. The measurement reused the accepted group-64 affine-W8 packed
tensors verbatim, preserved the fused `gate_up` layout, and measured realized
device time rather than extrapolating from the nominal W4/W6 byte ratios.

`decode-m1-gemv-vs-e2e-hbm=HELD`.

The ANTI lesson constrained the claim to measurement admission. An isolated
role timestamp is not a product speedup. The script therefore required a
stable null before interpreting any quant arm and retained the unchanged
`omoe.gate_mlx` as the acceptance authority. No local duration was promoted to
an e2e claim.

No new recipe is drafted. The run proves that a longer owned buffer does not
meet the timer SLA, but it does not establish a new causal mechanism that
predicts transfer; an outcome alone is not a recipe.

## EVIDENCE — bottleneck and headroom

The profiling decision tree in `.agents/skills/omoe-profiling/SKILL.md` was
followed at the task-authorized MLX device-role altitude. CUDA-specific nsys
and ncu were inapplicable to this Metal target.

The contract reuses the current-model/hardware attribution rather than
redrawing it:

- host graph build + submit: **10.407 ms/token (67.5%)**;
- all projection GEMVs: **7.314 ms/token (47.4%)**;
- fused `gate_up`: **352,321,536 BF16 bytes/token**, 28 real calls;
- `down`: **176,160,768 BF16 bytes/token**, 28 real calls;
- prior apparent W4 MLP ceiling: **8.980%**;
- prior ideal W6 projection ceiling: **8.65%** against the 11.117 ms/token
  anchor.

Those shares justified the device-timer experiment. They did not authorize a
quant consumer.

All 40 formal samples were finite, positive, monotonic, and no longer than
their synchronized walls. Device duration ranged from **4.108500 ms** to
**16.175750 ms**; synchronized wall ranged from **5.467792 ms** to
**23.848208 ms**; the largest device/wall ratio was **0.840527**.

Every sample independently recorded:

- captured status **0** → final status **4**;
- successor status **0**;
- generated successor count **1**;
- four complete role passes × 28 real calls = **112 QMMs**;
- effective limits **4096 ops / 512 MiB**;
- a unique sequence and sample hash.

Raw device-duration populations, with no deletion or retry:

| Round | Order | A samples (ms) | B samples (ms) | A median | B median | B/A |
|---:|---|---|---|---:|---:|---:|
| 1 | `ABBABAAB` | 16.175750, 5.488875, 7.040583, 4.108500 | 6.346750, 5.377625, 4.739167, 7.765333 | 6.264729 | 5.862187 | 0.935745 |
| 2 | `BAABABBA` | 4.779375, 4.579875, 5.310625, 4.358625 | 4.204625, 5.267750, 7.042500, 5.926125 | 4.679625 | 5.596937 | 1.196023 |
| 3 | `ABBABAAB` | 7.586667, 4.569625, 4.778750, 6.754375 | 4.884167, 4.483750, 7.446583, 4.334125 | 5.766562 | 4.683958 | 0.812262 |
| 4 | `BAABABBA` | 7.905792, 4.588250, 4.688625, 7.090125 | 8.519000, 6.482000, 6.642958, 4.929250 | 5.889375 | 6.562479 | 1.114291 |
| 5 | `ABBABAAB` | 4.611875, 4.480500, 4.845000, 6.665875 | 7.159125, 4.999958, 4.389708, 4.730250 | 4.728437 | 4.865104 | 1.028903 |

## HYPOTHESIS

Falsifiable claim, frozen before the formal run: a complete 28-layer accepted
W8 `gate_up` role repeated four times inside one owned command buffer per arm
will retain one captured completed buffer plus one pristine successor and will
meet all original timer thresholds—aggregate and per-label duration CV at
most 5%, median B/A in `[0.98,1.02]`, and B/A population CV at most 5%.

Ownership held. Stability did not. The hypothesis was therefore
**falsified on timer stability**, not on buffer splitting.

## TRY — sole formal measurement

The archived five-file timestamp implementation was ported and extended
surgically:

- the C ABI now installs a scoped Objective-C command-queue generation token;
- fixed high MLX buffer limits prevent expected threshold commits, while the
  token independently counts any actual intermediate generation;
- the Python driver implements complete real-role sequences, exact fixed
  multipliers, W8/W4/W6 pack provenance, per-pass normalization, balanced
  pairwise statistics, and fail-closed scope admission;
- focused tests cover multi-operation ownership, split classification, fixed
  role multipliers, real call counts, normalization, and scope selection.

Exact formal command:

```text
flock /tmp/ane-m1pro-metal.lock python scripts/mlx_device_qmm_timestamps.py --mode attribute --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048 --rounds 5 --group-sizes 64,128 --role-passes q_proj=16,k_proj=32,v_proj=24,o_proj=12,gate_up=4,down=8,lm_head=6 --output evidence/mlx-device-quant-role-attribution.json
```

The formal command was run once. It emitted the five null rounds above, then
stopped. `native_default_decode` and `quant_profile` are both `null` in the
evidence JSON, proving the forbidden post-failure stages did not run.

## VERIFY — unchanged acceptance authority

Pre-edit, post-edit, and final `python -m omoe.smoke` runs printed
`SMOKE PASS`. Final focused tests:

```text
python -m pytest -q tests/test_mlx_device_qmm_timestamps.py
18 passed
```

Configured positive gate:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx
```

Result:

- teacher-forced top-1: **127/128 = 99.219%, PASS**;
- sequential B4: **64/64 = 100%, PASS**;
- split prefill: **2/2, PASS**;
- Paris probe: **PASS**;
- timing samples:
  `12.601314, 12.435241, 12.268140, 12.403786, 12.572382 ms/token`;
- timing median: **12.435241 ms/token**;
- final authority: **GATE PASS**.

This timing is the unchanged default integrity gate, not a candidate A/B or
the skipped same-session attribution denominator.

Exact negative control:

```text
flock /tmp/ane-m1pro-metal.lock python -m omoe.gate_mlx --negative-control --model Qwen/Qwen3-0.6B --revision c1899de289a04d12100db370d81485cdf75e47ca --prompt-tokens 512 --steps 128 --max-context 2048
```

The deliberately rolled logits were convicted at **0/128** teacher-forced and
**0/64** sequential batch: `CONTROL PASS`.

## JUDGE

**STOP / DEVICE_TIMER_UNSTABLE.**

The longer real-role token fixed the archived task's too-short measurement
unit and conclusively ruled out hidden auto-commit, but device durations still
missed the frozen CV and null-centering SLA. Per TASK.md this is the second
consecutive timer STOP and ends the campaign. There is no legal W4/W6
consumer, retry, favorable scope search, host-wall fallback, or auto-respawn.

Only a separately owner-authorized future campaign with a concrete
mechanism-level precondition change—such as a different authoritative Metal
timing primitive whose independent repeated-role true null first meets the
same frozen SLA—could reopen attribution. More repeats of this command are not
reopening evidence.

No model variant was attempted, so TASK.md explicitly waives a model-variant
VERDICT docstring.

Worker-owned source/tests are committed as
`d3c462df7eb01c4cf27f7f6b521fcb99eb63b491`. `RESULT.md` and `evidence/**`
remain ignored and uncommitted.

TASK-DONE mlx-device-quant-role-attribution
