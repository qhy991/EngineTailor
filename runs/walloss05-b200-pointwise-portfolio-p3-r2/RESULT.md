---
slug: walloss05-b200-pointwise-portfolio-p3-r2
verdict: WIN
gate: PASS
default_on: true
win_bar_met: true
strategic_merge: false
regressions: none
metric_name: e2e_action_chunk_ms
metric_before: 61.802871990948915
metric_after: 52.63933097012341
metric_direction: lower
sla_target:
metric_level: L2
cell: walloss05-b200-ptx-sass-operator-optimization
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: rmsnorm-fused-kernel-substitution=HELD;residual-add-norm-fusion=HELD;native-fragment-reachability-gates-fuse=HELD;fixed-contract-vla-megagraph-ladder=HELD
direction_id: p3-pointwise-norm-rope-solver-portfolio
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: The exact a94f0734 residual-add plus next-RMSNorm candidate reproduced a 9.163541 ms / 14.827047% paired e2e saving under the corrected compiled Wall-X environment, with faithful gate, negative control, rollback gate, source identity, and low-level qualification green.
direction_evidence: RESULT.md,runs/walloss05-b200-pointwise-portfolio-p3-r2/paired-pointwise-ab.json,runs/walloss05-b200-pointwise-portfolio-p3-r2/bench-pointwise-candidate.json
direction_reopen_trigger:
summary: P3-r2 requalifies the exact previously rejected source under the fixed Wall-X contract and reproduces its dependency-closed residual/RMSNorm win.
---

# P3-r2 exact-environment requalification

## Outcome

**Worker WIN claim, pending deterministic supervisor authority.** The exact
P3-C1 source from commit `a94f0734558f1a07df0129aad85f5079c5f454d1`
reproduced its correctness and latency result after the prepared Wall-X
commit/root were included in every compiled command.

Same-process, separately captured, order-balanced medians:

```text
candidate off median   61.802872 ms
candidate on median    52.639331 ms
saving                  9.163541 ms
saving                 14.827047%
same-session 5% bar     3.090144 ms
absolute task floor     2.000000 ms
```

The result clears both required thresholds by more than 6 ms. The literal
configured candidate benchmark independently measured `52.575702 ms` median
from `[54.160377, 53.457414, 52.575702, 52.250065, 52.257007]`.

This is distinct from the original P3 claim:

- original event 70 worker claim: `61.852306 -> 52.589817 ms`,
  `9.262489 ms / 14.975172%`;
- event 71 supervisor result: **rejected before model execution** because the
  compiled task environment omitted `ANE_WALLX_PATCH_COMMIT` and
  `ANE_WALLX_PATCH_ROOT`;
- this P3-r2 worker claim: `61.802872 -> 52.639331 ms`,
  `9.163541 ms / 14.827047%`, with the corrected compiled environment;
- final acceptance remains pending the deterministic supervisor's independent
  guard, smoke, gate, control, and paired verification.

## Five-step decision record

### 1. Memory

Read before integration:

- `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`, and `AGENTS.md`;
- campaign objective/plan, event 71, and
  `manager-evidence/p3-verifier-failure-synthesis.md`;
- archived P3 `RESULT.md`, paired receipt, source projection, census, and
  targeted NCU reports;
- `docs/WALLOSS-B200-PTX-SASS-OPTIMIZATION-POTENTIAL.md`;
- the CUDA PTX/SASS, omoe profiling, and NCU-report instructions;
- all four task-pinned recipes.

The immutable target was one leased `NVIDIA B200` (`sm_100`,
`CUDA_VISIBLE_DEVICES=0`), Wall-OSS-0.5 revision
`b7dc23a82dbf70a65859c9fdd596703234597028`, and prepared Wall-X revision
`334c872832e3a10332054b6044b8a7127194f68e`. The interpreter was
`$HOME/walloss/conda-envs/wallx/bin/python`
with Python 3.10.20, Torch 2.10.0+cu128, and CUDA 12.8.

The compiled benchmark, guardrail, and acceptance environment maps were
inspected before GPU timing. All three contained:

```text
ANE_MODEL_DIR=$HOME/walloss/models/wall-oss-0.5
ANE_WALLOSS_VARIANT=fixed_index_flat_outer_vision_graph_prepared
ANE_WALLX_PATCH_COMMIT=334c872832e3a10332054b6044b8a7127194f68e
ANE_WALLX_PATCH_ROOT=$HOME/walloss/wall-x-prepared-padding-r11
ANE_WALLOSS_NATIVE_GQA=1
ANE_WALLOSS_LAYOUT_GLUE=1
ANE_WALLOSS_POINTWISE_PORTFOLIO=1
```

### 2. Evidence

The P1/P2/current-tip evidence names the P3 surface as a launch- and
materialization-bound portfolio. The original P3 census measured
`13.462812 ms` combined normalization/residual/RoPE/activation/solver busy.
Its source projection found 648 dependency-closed postfix seams, where the
baseline six-kernel residual/scatter/convert/RMSNorm sequence cost
`8.948730 ms` and moved about `1,114,816 B/seam`. The exact fused probe was
bit-exact for residual state, zero max-absolute error at hidden 1024, and
projected `7.536538 ms` saving before integration.

This rerun did not introduce or retune a candidate. It tested the single
pre-registered hypothesis: exact P3-C1 source should retain that mechanism
when the previously missing Wall-X pins are compiled into the verifier
environment.

### 3. Hypothesis

**Falsifiable hypothesis:** reusing `a94f0734` exactly, with only the new
TASK/compiled-contract hash attestations rebound, will:

1. pass faithful candidate-on, negative-control, and candidate-off gates under
   the exact prepared Wall-X revision;
2. preserve the original CUDA source/resource/SASS shape;
3. delete the same 4,176 dependency-ordered graph children without moving work
   outside the graph; and
4. lower synchronized `e2e_action_chunk_ms` by at least 5% and more than 2 ms.

Any source drift, gate/control failure, or paired miss would have produced
`FAIL`/`STOP`; no alternative was permitted.

### 4. Try

Cherry-picked `a94f0734` onto dispatch base `8d7d6d0f`. Before rebinding, the
candidate tree matched the original tree object exactly. After rebinding:

- every product/kernel/test/recipe path remained byte-identical to
  `a94f0734`;
- the only difference against `a94f0734` was the two expected immutable
  attestations in `vendor/walloss_prepared_inputs/executor.py`;
- `TASK.md` was rebound to
  `a42fac5a51954f37e579f3f84663e8d4ad910464a8d6f95840ad00f0aa7a6ded`;
- `.task-contract.json` was rebound to
  `a143f519a9399725f875eb892d16b15be9427357127404e135c236040bd538c1`.

Pre-edit and post-edit CPU smoke passed. The three candidate CPU unit tests
passed. No oracle, gate, harness, benchmark, profile semantic, external Wall-X,
stock package, or non-leased GPU was changed or used.

### 5. Judge

Correctness/provenance:

```text
candidate faithful gate  GATE PASS
  checkpoint              b7dc23a82dbf70a65859c9fdd596703234597028
  Wall-X commit            334c872832e3a10332054b6044b8a7127194f68e
  rel_l2                   2.235043e-03  (bar <= 8.0e-03)
  cosine                   0.999997497   (bar >= 0.999)

negative control          CONTROL PASS
  broken rel_l2            2.172822e-01
  broken cosine            0.978198886

kill-switch faithful      GATE PASS
  ANE_WALLOSS_POINTWISE_PORTFOLIO=0
  rel_l2                   2.646992e-03
  cosine                   0.999996543

CPU smoke                 PASS before and after source integration
candidate unit tests      3/3 PASS
```

Fresh paired order and samples:

```text
order = off,on,on,off,on,off,off,on,off,on
off   = [61.890166, 61.667337, 61.848154, 61.802872, 61.737312]
on    = [52.794987, 52.497573, 52.593491, 52.849818, 52.639331]
range off = [61.667337, 61.890166]
range on  = [52.497573, 52.849818]
warmups = 2/arm; synchronized repeats = 5/arm
```

Fresh causal topology:

| metric | off | on | delta |
|---|---:|---:|---:|
| top-level graph launches | 2 | 2 | 0 |
| graph children | 14,624 | 10,448 | -4,176 |
| graph-child busy | 53.236731 ms | 43.304429 ms | -9.932302 ms |
| all kernels | 14,664 | 10,488 | -4,176 |
| total GPU busy | 53.368408 ms | 43.434794 ms | -9.933614 ms |
| outside-graph kernels | 40 | 40 | 0 |
| outside-graph busy | 0.131677 ms | 0.130365 ms | -0.001312 ms |
| fused kernels | 0 | 792 / 2.330241 ms | +792 |

BF16 direct copies fell `4,879 -> 3,367` and fills fell `1,567 -> 847`;
cat and long-index gather counts stayed fixed. The saving is real graph-child
device work deletion, not work moved outside the graphs.

## Low-level identity qualification

All candidate source hashes match the archived P3 receipt:

```text
pointwise_portfolio.py   a053e184fd1684b8dcc511cd3f53505ea7816a591537d9a7b0afe0d46d3a8fac
pointwise_portfolio.cpp  c48b5db18d618db7e519ae432ef4df5b90bc64e5c676c10711240b8feca19051
pointwise_portfolio.cu   d1e4515d5dae86be018e80311699ecd748ba435f7fce32ce9c8cb362c02b3bbc
pointwise_portfolio.h    875088dab8584a1c84b454c74a4f57ec90c6f03b8cfd3cdd3a7092a0c58c94a3
```

The current ELF SHA-256 is
`feb84e033e660ed09abb625473b666ad3a4c6db739d409c4ffcc5577ca11c4bb`,
not the archived
`f2839d263f4ba3e047b00ad65a684210974e366914f33ebd61d02b486ab510df`.
This is a documented deterministic JIT build artifact: the unchanged build
uses `-lineinfo` and the new ELF visibly embeds this r2 worktree's absolute
`pointwise_portfolio.cpp/.cu` paths, whereas the archived build originated in
the original P3 worktree.

The executable evidence rules out kernel drift:

- current cubin resources: 32 registers/thread, 128 B static shared
  (1,152 B including driver allocation), zero stack, zero local memory;
- current SASS has no `LDL`/`STL`;
- the task-cited static classes reproduce:
  `SHFL 15, BAR 2, MUFU 4, F2FP 16, LDG 20, STG 4, LDS 2, STS 2,
  LDL 0, STL 0, IMAD 61, IADD3 14, ISETP 16, BRA 23, MOV 24,
  PLOP3 4`;
- the archived candidate NCU report and current cubin agree on the opcode and
  operands at all 487 archived mapped PCs after normalizing the report's
  omitted `.reuse` display annotations; its correlation set omits one
  never-executed static branch;
- archived candidate NCU resources/counts remain applicable:
  32 registers, 32x64 launch, `0.006757` waves/SM, 2.798% achieved occupancy,
  19,968 executed instructions, 1,280/256 global loads/stores,
  96/96 shared loads/stores, and 0/0 local loads/stores.

Because source, resources, and comparable machine instructions are unchanged,
the byte-hash difference is path-bearing debug metadata rather than a new
kernel experiment. Per TASK, the archived multipass NCU reports were reused
instead of recollected.

## Recipe outcomes

| recipe | outcome | concrete effect on this decision |
|---|---|---|
| `rmsnorm-fused-kernel-substitution` | HELD | A single native RMSNorm-bearing kernel replaced the multi-kernel path and passed the end-to-end continuous-action gate despite reduction-order sensitivity. |
| `residual-add-norm-fusion` | HELD | The profitable unit was the full dependency-closed expert materialization roundtrip, not an isolated launch cut; it saved 9.16 ms under the existing graph. |
| `native-fragment-reachability-gates-fuse` | HELD | Reachability was proven by 792 fused graph-child calls and the off/on child census, not by the environment flag alone. |
| `fixed-contract-vla-megagraph-ladder` | HELD | The candidate preserves the accepted two-graph boundary and deletes internal work; top-level launches remain 2, avoiding unsupported graph coarsening. |

The existing `walloss-b200-pointwise-portfolio` recipe and original `VERDICT`
docstring were retained unchanged. This bounded rerun produced no new
candidate or transferable lesson, so it adds no duplicate recipe.

## Worker claim versus supervisor authority

Worker claim: default-on `TESTED_WIN`, with exact source reuse, corrected
compiled environment, faithful gate, negative control, rollback gate, smoke,
paired endpoint, topology, and low-level qualification green.

The deterministic supervisor still owns the oracle guard, independent
smoke/gate/control, fresh acceptance measurement, merge/archive decision, and
campaign event. This worker did not run the shared progress hook.

TASK-DONE walloss05-b200-pointwise-portfolio-p3-r2
