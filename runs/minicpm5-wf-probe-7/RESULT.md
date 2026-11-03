---
slug: minicpm5-wf-probe-7
verdict: STOP
gate: NOT_RUN
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: long_cell_required_facts_preserved
metric_before: 2
metric_after: 0
metric_direction: higher
metric_level: L1
cell: 1
gate_module: enginetailor.models.minicpm.gate
precision: int8-ane-mlp
fp8_baseline_attr:
recipe_outcomes: int8-ane-mlp-semantics-transfer-from-mlx-simulation=REFUTED;length-gated-lever-cannot-change-short-case-answers=CONFIRMED
direction_id: minicpm5-wf-prefill-transfer
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The owner decided to amend the gate and chose to measure the real ANE int8 semantics first. That ordering was decisive. Free-running greedy generation through the real int8 ANE wavefront produces non-language output on both long cells. retrieve-en-exception returns 14 tokens of punctuation and fragments where baseline returns the correct JSON; retrieve-zh-exception returns 88 tokens of mixed-script garbage where baseline returns the correct Chinese sentence. Zero of 2 required-fact sets survive. This is not a precision loss, a rewording or a dropped fact; it is total loss of the answer. The attribution is clean because gpu_k2, the same K=2 split order with the MLP on the GPU, is token-identical to baseline on all 16 cases, so the divergence belongs to the int8 ANE MLP path alone. It also refutes the transfer assumption behind every favourable semantic number on this direction: probe-4 section 4 simulated the weight error in MLX and found zero factual errors in 16 cases, and that result does not describe what the ANE actually computes. Reproduced to the token on a second pass. Also measured, as a by-product with its own value: the lever is length-gated exactly as claimed, verified by all 14 sub-1024-token cases being bit-identical across all three arms, which means the real ANE int8 path can only ever change two of the 16 corpus answers. No gate amendment can admit this candidate, because there is nothing wrong with the measure here - the candidate is wrong.
direction_evidence: RESULT.md,READING-RULES.md,runs/minicpm5-wf-probe-7/evidence/semantics.json,runs/minicpm5-wf-probe-5/RESULT.md,runs/minicpm5-wf-probe-4/INT8-DECISION.md
direction_reopen_trigger: The int8 ANE MLP program itself is now the blocker, not the gate and not residency. Reopening requires a program whose free-running output is readable: diagnose whether the 2^8 input scale plus int8 per-channel weights overflow or underflow the ANE accumulation on this program shape, and re-measure semantics before any timing. The gate amendment is a separate and still-worthwhile change (option D), but it has no candidate to admit on this direction.
summary: Measured the real ANE int8 wavefront's semantics for the first time, free-running to text. Both long cells return non-language output - 14 tokens of fragments in English, 88 tokens of mixed-script garbage in Chinese - where baseline returns correct answers. gpu_k2 is token-identical to baseline on all 16 cases, so the fault is the int8 ANE MLP and nothing else. This refutes probe-4 section 4's MLX-simulated "zero factual errors" as a description of the real path, and means no gate amendment admits this candidate.
---

# Does the real ANE int8 path produce correct answers? — RESULT

Archive-only. No runtime source changed. Reading rules and the grading rule
were written and committed **before** the numbers existed; see
`READING-RULES.md`, which holds the verdict table this receipt is scored
against.

## Why this ran before the gate amendment

The owner decided to amend the gate, and chose to measure this first. That
ordering turned out to be decisive, and the reason it mattered is specific:
every favourable semantic number on this direction came from **MLX simulating
the weight error**. probe-4 §4 quantize-dequantized each projection in MLX,
left the forward path on the GPU, and read zero factual errors in 16 cases —
with two answers more correct than the frozen oracle. probe-5 and probe-6 then
ran the real ANE and it failed top-1 on both long cells, reproducibly to the
bit, which probe-5 §4 flagged as unexplained.

So the candidate a gate amendment would admit had never been semantically
evaluated. This evaluates it.

## Environment

- Apple M4, 16 GiB. `/Users/haiyan-mini/Agent4Kernel/clef-m4-ane-env/bin/python`,
  snapshot `f97400052a43d642bbc6e9975e2397e3ae6a6b52`, 42 layers.
- Both Metal locks via `orchestrate.lock_run`.
- 42 int8 programs recompiled, each asserted at 37,802,092 bytes ± 2% — the
  guard that an fp16 program cannot masquerade as an int8 result.
- Swapouts flat at 1 824 848 across the whole run; `device_stop_reason: null`.

## The measurement

Free-running greedy generation to EOS, decoded to text, following the frozen
convention exactly (`semantic_compare.greedy_answer`). Prefill runs through the
arm under test; decode is always the production GPU path, because the lever is
prefill-only.

| arm | prefill for T≥1024 |
|---|---|
| `baseline` | production |
| `gpu_k2` | K=2 split, GPU MLP |
| `wavefront` | K=2 split, per-layer int8 ANE MLP |

## Result 1 — the real ANE int8 path destroys the answer

`retrieve-en-exception`, T=2029. The task is needle-in-a-haystack: 40
near-identical change-log entries with one exception hidden among them.

```
baseline   {"exception_id": "R19A", "owner": "Mira",
            "retention": "30 days",
            "unblock_condition": "checksum validation passes"}

gpu_k2     byte-identical to baseline

wavefront  30)040p"asspress(vP"", ( only
```

`retrieve-zh-exception`, T=2032:

```
baseline   唯一的阻塞项由 owner Mira 负责，在恢复快照并通过校验和验证后可继续。
           目前由于该异常未解除，无法进行文档分区的重建。

gpu_k2     byte-identical to baseline

wavefront  ractable minimum.find玺否"� Heller unlруг‑EC�per着自己找-punn
           Societyathersdisonone\nonly support- -4asaoundsoundsizeě +�
           Object_desc.about�-dry't.make log_dataounds.Pore泽‮PTAME‮.index
           mournorderall�0.‟�ibert�ounds‟isandison_voidYf+0.4‮�.ab‮only
```

Required facts preserved, per the grading rule fixed in advance: **0 of 2**.

This is not the failure mode the gate debate was about. The whole premise of
option D — and of probe-4's "the gate measures identity, not correctness" —
is that a candidate can be semantically fine while top-1 scores it as a miss.
That premise needs the candidate to produce *language*. This one does not. The
English answer loses every field and stops after 14 tokens; the Chinese answer
runs 88 tokens of mixed-script fragments before EOS.

Reproduced on a second pass over both cells, token-identical
(`determinism.reproduced: true`). Greedy decode is deterministic, so this is
the program's output, not a sampling artifact.

## Result 2 — the attribution is clean: it is the int8 ANE MLP

`gpu_k2` runs the identical K=2 split order with the MLP on the GPU, and its
text is **token-identical to baseline on all 16 cases**. probe-5 and probe-6
measured that arm bit-exact in KV and logits; this extends it to free-running
text, which is the stronger statement, because decode amplifies a prefill
perturbation over up to 256 steps and the split survives that.

So the K=2 schedule is sound and the int8 ANE MLP program is what is broken.
Nothing else is in the difference.

## Result 3 — the lever is length-gated, verified per token

The wavefront engages only at T≥1024, and of the 16 corpus cases exactly two
exceed it (2029 and 2032 tokens; the rest are 76–342). So the int8 programs
are never called on 14 of 16 cases.

That is checked rather than assumed: all 14 short cases are **bit-identical
across all three arms**. The real ANE int8 path can only ever change two of
the 16 corpus answers.

This has a consequence for the gate independent of this candidate. A
per-language top-1 clause computed over all 433 tokens spreads the only two
cases that carry risk across a population that is 97% immune by construction.
`retrieve-zh-exception` contributes 33 of 171 Chinese tokens; a candidate can
destroy that answer completely and still score 138/171 = 80.7% Chinese, which
fails — but the reverse also holds, and a lever touching a shorter case moves
the aggregate by less than one case's worth of signal.

### A validity condition I wrote wrong

`READING-RULES.md` required that `baseline` reproduce all 16 frozen
trajectories bit-identically. It does not: `code-zh-review` and
`retrieve-en-summary` diverge from the frozen corpus under **every** arm,
including baseline. That is a pre-existing engine-versus-oracle difference,
already recorded in probe-4, and it has nothing to do with this lever.

The condition conflated two different things — "the engine reproduces the
oracle" and "the lever is length-gated" — and only the second is this run's
premise. The correct check is arm-to-arm, which is what Result 3 reports and
what passed. The rules are kept unedited, including the condition that was
wrong.

## What this means for the gate decision

The owner's decision to amend the gate stands on its own merits, and option D
remains the right shape: top-1 teacher-forced agreement measures trajectory
stability, a separate layer measures semantic correctness, and both hold a
veto. probe-4's inverted judgements are still real — `int8_down` passes the
gate carrying the only rubric violation, and `baseline`'s Chinese margin is
exactly zero against a floor of `ceil(0.98 × 171) = 168`.

What changed is that **the amendment has no candidate to admit on this
direction.** `int8_all` is the only arm that fits, and the real ANE version of
it does not produce answers. A semantic layer built per option D would reject
it on the first case, which is the layer working correctly.

That is a better outcome than the alternative. Had the gate been amended first,
the threshold would have been set from probe-4's MLX-simulated "zero factual
errors" — a number that does not describe the path being admitted — and the
amended gate's top-1 clause alone would still have failed `int8_all` 427/433,
so the amendment would have looked like the thing standing in the way of a
candidate that was in fact broken.

## Not claimed

- **That int8 on the ANE is unworkable in principle.** This program is broken.
  The likely suspects are the 2^8 input scale interacting with int8
  per-channel weights in the ANE's accumulation, or the `conv_gate` fusion path
  under quantization. Neither is diagnosed here, and diagnosing it is what
  reopening this direction requires.
- **That the gate amendment should not happen.** It should, on probe-4's
  evidence, and it is the owner's decision already made. This run says only
  that it will not admit this candidate.
- **Anything about long-context semantics generally.** Two long cases is not a
  suite. Task #99 is the parked item that would build one.
- **That probe-5's and probe-6's timings are invalid.** They measured what the
  schedule costs, which is a real measurement of a real configuration. This
  run says that configuration's output is unusable, so those numbers price a
  schedule nobody can ship, not that they were mismeasured.
- **Decode semantics.** The lever does not touch decode and this run does not
  vary it.
