---
name: enginetailor-profiling
description: >-
  Choose and run enginetailor/EngineTailor profiling tools for inference bottlenecks on the tip
  path. Use before coding a speedup, when citing headroom, when deciding between
  wall gap, op-role, timeline (nsys), and kernel (ncu) evidence, or when starting
  a fresh campaign from `base` where the Qwen3-lane tools do not exist yet —
  including Chinese asks like "先 profile", "瓶颈在哪", "该用 nsys 还是 ncu".
  Also covers per-operator wall-clock decomposition on a lazy or intentionally
  overlapped engine (GPU+ANE, multi-stream) where a timeline profiler cannot see
  the split — the four-mode P/W/A/S method.
---

# enginetailor-profiling

**Goal:** pick the right altitude, run a command that exists *in your worktree*,
and name the bottleneck in `RESULT.md` before changing kernels.

`orchestrate/spawn.sh` sends every worker here first. The **ladder** below is
universal. The **tools** are not — see §2 before typing a command.

## 1. Decision tree — the altitude ladder

```text
Is wall >> GPU-busy (host sync / launch / Python)?
  ├─ YES → wall-vs-GPU tool for your lane
  │         (close sync / CUDA-graph before chasing ops)
  └─ NO ─► Need which *op role* eats GPU-busy + roofline headroom?
             ├─ YES → op-role attribution + `python -m enginetailor.roofline`
             └─ NO ─► Need system timeline (streams, memcpy, graph, idle gaps)?
                        ├─ YES → skill nsys-enginetailor (Nsight Systems)
                        └─ Kernel-internal (occupancy / stalls / roofline)?
                             └─ YES → skill ncu-report-skill (Nsight Compute)
```

For a **lazy / deliberately overlapped** engine (two compute units, async eval),
the timeline tools cannot divide the wall clock. Go to **§4b** (four-mode
in-process decomposition) instead of forcing a per-op sync trace.

Never start with ncu on the full engine. Never claim a WIN without naming the
measured share you attacked.

## 2. Availability — `base` strips most of these

For operator/layer task preparation, follow `docs/OPERATOR-TASK-DESIGN.md`
from the repository root. On Metal, use a pinned available Metal collector/skill
through the existing trusted executor; the Nsight ladder below names CUDA tools.
Capture and replay share the measurement lease. Preserve lazy execution boundaries
and report tool startup, valid capture, parsed export and attribution separately.
An installed host skill or nonempty trace does not establish worker access or a
usable profile; missing service capabilities require preparation, not bypass.

The projection (`base-manifest.exclude`) strips family-bound tooling, because
those modules eager-import Qwen3 and would break `python -m enginetailor.smoke` on
base. This skill ships **in** base, so read this table before assuming a
command exists:

| tool | in `base` | notes |
|---|---|---|
| `python -m enginetailor.roofline` | **yes** | `calibrate` writes measured peaks to `runs/calibrate/`; falls back to NOMINAL (CALIBRATION §2) and always says which |
| `enginetailor.harness` (the `Op`) | **yes** | reference / variants / make_inputs / check / bench — op-level filter on any target |
| `python -m enginetailor.smoke` | **yes** | structural floor |
| `enginetailor.models.llama.bench`, `gate_llama`, `gate_llama_hf` | **yes** | the one reference family; copy its shape for a new target |
| `enginetailor.perf_metrics` | **yes** | analytical MFU / EffBW — **decode bytes assume the Qwen3-4B footprint**, re-derive for another model |
| `scripts/tip_board.sh` | **yes** | L1/L2/L3 ladder driver |
| `python -m enginetailor.models.qwen3.profile` | **no** | Qwen3-4B dense lane only (hard-imports `Qwen3`) |
| `python -m enginetailor.models.qwen3.profile_ops` | **no** | same lane |
| `enginetailor.models.qwen3.bench_pp_tg`, `bench_graph`, `tip_agree` | **no** | same lane |
| `scripts/use_anchors.sh` | **no** | RTX 5070 / WSL2 machine-local |

**On a fresh `base` campaign the ladder is unchanged; you build the rungs.**
Start at op-level with `Op` (reference + variants + bench, seconds on CPU) and
`enginetailor.roofline --calibrate` for this box's real peaks. Wall-vs-GPU and op-role
attribution for *your* family are things the campaign creates — model them on
the Qwen3 lane's `profile.py` / `profile_ops.py` on `main`, do not import them.

## 3. Environment — from the target, never from this file

Earlier revisions of this skill pinned one B200 box. Live campaigns span at
least four path roots and several accelerators, and this file is rsynced into
every worker worktree — so a hardcoded env is wrong for most readers.

Take the environment from, in order:

1. the **task contract** (`.task-contract.json` / `TASK.md`) — `ENGINETAILOR_MODEL_DIR`,
   conda env, `TMPDIR` are dispatch-time facts;
2. the campaign's `.manager-directive.txt` when running under a manager;
3. on `main`, `targets/<target>.env` — `ENGINETAILOR_TARGET`, `ENGINETAILOR_SM`, `ENGINETAILOR_CUDA_TAG`
   and the box's static runtime facts (`targets/common.env` for shared
   defaults). **These are stripped from `base`** (`targets/*.env` is per-target
   state); a fresh campaign writes its own and records it in the contract —
   see `targets/README.md`, which does ship in base.

Verify before measuring, never assume:

```bash
python scripts/probe_vendor_env.py --require --out runs/<slug>/vendor-env.md
```

## 4. Tools — Qwen3 dense lane (`main` only)

| Tool | Command | Answers |
|---|---|---|
| Wall vs GPU | `python -m enginetailor.models.qwen3.profile [n_tokens]` | Host-sync / launch gap |
| Op roles + roofline | `python -m enginetailor.models.qwen3.profile_ops --regime both` | Which role; recoverable share |
| Calibrate peaks | `python -m enginetailor.models.qwen3.profile_ops --calibrate` | Box-specific HBM/TF peaks |
| Draft next TASK | `python -m enginetailor.models.qwen3.profile_ops --emit-task` | Writes task draft; does not spawn |
| Roofline helper | `python -m enginetailor.roofline` | Bound class math (**base-safe**) |
| Benches | `python -m enginetailor.models.qwen3.bench_pp_tg`, `bench_graph`, … | e2e numbers for RESULT |

Artifacts usually land under `runs/profile/<slug>/`. Prefer citing those paths.

Other cells own other authorities and other benches — `enginetailor.models.qwen35.gate`,
`gate_oasis`, `gate_pi05`, `gate_flux_vae`, `gate_omdepth`, … Read the cell's
registered gate in `orchestrate/gate_registry.py`; do not reach for the Qwen3
lane by habit.

## 4b. Per-operator decomposition on a lazy, intentionally-overlapped engine

Use this when the engine **deliberately overlaps** two units (GPU + ANE, or two
streams) and evaluates lazily, so a syscall-level profiler cannot tell you how the
wall clock divides. It answers "which op owns what share of the request" with
**in-process hook timing**, without nsys/ncu.

### The obstacle: one schedule cannot be both production-real and additive

If the engine overlaps on purpose — e.g. it queues the handoff, `async_eval`s the
GPU leg, then **blocks on the other engine while the GPU is still flying** — then
forcing a sync at every site *destroys exactly the overlap that makes the engine
fast*. A "per-site sum" taken that way is a different engine's number.

So run **four modes in one process**, in a symmetric order such as
`P W A S S A W P` (the A/S pair repeated cancels drift), and report a median per
mode:

| Mode | Hooks | Per-site eval | What it is for |
|---|---|---|---|
| **P** production | none | none | the **true wall clock** — the denominator for every share |
| **W** hook control | yes | no | **prices the hooks themselves** |
| **A** only the accelerator | wrap only the accel call | no | low-disturbance view (its call already blocks) |
| **S** serialized | yes | yes | **additive** decomposition |

Hooks attach to the **runtime module objects** (`_Slot.__call__`, `_GDN.__call__`,
`accel.Async`), are torn down between modes, and the target's source stays
untouched.

### Two preconditions, or the table is fiction

1. **Price the hooks.** `W − P` must be small against the effect you will claim.
   Measured example: `+0.08%` — acceptable. If it is not, say so and stop.
2. **Declare nesting explicitly.** Inner sites (`gdn.in_proj_qkv`, `out_proj`,
   `mlp.ane_predict`) live *inside* their parent (`gdn.total`, `mlp.total`).
   Summing both double-counts. Name the **disjoint top-level set** in the report,
   e.g. `{mlp.total, gdn.total, attn.{q,k,v,o}_proj}`.

Also verify the checkout is git-clean before the run, so the numbers bind to a
commit rather than a working tree.

### The table to produce

| bucket | ms | % of **P** wall | calls | per call |
|---|---:|---:|---:|---:|
| `mlp.total` | 797.0 | 52.1% | 32 | 24.91 |
| └ `mlp.ane_predict` (blocking leg) | 534.7 | 34.9% | 32 | 16.71 |
| └ GPU share + handoff + merge (async leg) | 262.3 | 17.1% | 32 | 8.20 |
| `gdn.total` | 676.0 | 44.2% | 24 | 28.17 |
| `attn.{q,k,v,o}_proj` | 198.2 | 13.0% | 8 | — |
| unattributed | 48.5 | 2.8% of **S** | — | — |
| **overlap (`S − P`)** | **−188.8** | **−12.3%** | — | — |

### Four rules for reading it

- **Overlap gets its own row, never split into buckets.** `S − P` **is** the worth
  of the overlap already in production (−12.3% here). Smearing it into ops is how
  a decomposition becomes a fiction.
- **Unattributed must be published**, not normalized away. A 2.8% "embed / norm /
  residual / SDPA / lm_head" remainder is honest; a table forced to sum to 100%
  is not.
- **A site that forces evaluation absorbs its upstream.** When `mx.eval` sits at a
  recursion point, the site owning that eval carries the invisible work of
  everything feeding it — label it (`out_proj` *includes* the 8-channel recursion)
  instead of calling it a clean projection.
- **Fixed vs marginal per call needs two shapes.** `ms_per_call = a + b·tiles`
  is only solvable with two different tile counts; one point gives an
  interpolation, not a linear law. Say which you have.

### What it is worth: it can refute your own back-out

A back-out estimate (`component share ≈ measured gain ÷ lever's theoretical
maximum`, see recipe `measure-component-ceiling-before-optimizing`) said the MLP
was ~12% of the wall. The decomposition measured **52.1% — off by 4.3×** — and
showed the mechanism in one glance:

```
mlp.total 797 ms
  ├ accelerator leg (blocking, sync point) 534.7 ms 67%  ← the lever ADDS work here
  └ GPU leg (async_eval)                   262.3 ms 33%  ← the lever REMOVES work here
```

The lever shortened the leg that was **already hidden** and lengthened the
blocking one, so it could never convert its nominal potential. **Decompose before
publishing any component share**; use the back-out for choosing direction only.

### Checklist

1. Is the engine lazy and/or overlapping? If no, ordinary op attribution suffices.
2. Hooks on runtime module objects; source untouched; checkout git-clean.
3. Four modes, symmetric order, median per mode.
4. `W − P` small enough to trust the hooks — quote it.
5. Disjoint top-level set named; nesting declared.
6. Overlap as its own row; unattributed published.
7. Every per-call figure states the shape(s) and tile counts it came from.
8. Report which rows are *measured* and which are *inferred*.

## 5. What to write in RESULT (EVIDENCE)

1. Tool + command + shape (B, T, bf16/fp8, graph on/off).
2. Top 1–3 roles or kernels by **GPU-busy share** (or wall gap ms).
3. Recoverable headroom if from `profile_ops` / roofline — and whether the peak
   it divides by was **measured** on this box or NOMINAL.
4. Why this lever (not a different one).

## 6. From profile to a bench claim — the e2e ladder

Profiling names the bottleneck; it never accepts a win. Turn a headroom claim
into a latency number with the **metric ladder** (`docs/METRIC-CONTRACT.md`):

```bash
scripts/tip_board.sh --level L1 --cell 2 --dtype fp8       # primary only
scripts/tip_board.sh --level L2 --cell 3 --dtype fp8 --gate # + guardrails + gate
scripts/tip_board.sh --level L3 [--vs-sglang]              # full board (owner)
```

- Pick the **cell** from METRIC-CONTRACT §2 (1 decode / 2 prefill / 3 batched
  prefill / 4 batched decode); the runner drives the canonical benches and
  writes `runs/tip-board/<ts>/{results.json,table.md}`. Docs: `scripts/tip_board.md`.
- fp8 accuracy razor: also run `python -m enginetailor.models.qwen3.tip_agree --vs-tip` (candidate
  stage-1 ≥ tip's, still ≥98%). Neither replaces the cell's registered gate.

## Related skills / docs

- [`enginetailor-acceptance`](../enginetailor-acceptance/SKILL.md) — read the gate; margin
  before you build; broken candidate vs miscalibrated bar
- [`nsys-enginetailor`](../nsys-enginetailor/SKILL.md) — timeline capture for enginetailor
- `ncu-report-skill` — single-kernel NCU on B200
- `docs/METRIC-CONTRACT.md` + `scripts/tip_board.sh` — L1/L2/L3 e2e ladder
- `docs/BENCHMARK-METHODOLOGY.md` — timing contract; median-of-N, idle GPU
- `docs/OPTIMIZATION-FLOOR-checklist.md` — when profiling sits in the campaign
- `recipes/INDEX.md` — do not re-fight ANTI without a precondition flip
- recipe `measure-component-ceiling-before-optimizing` — the back-out that §4b
  exists to check; use it to choose a direction, never to publish a share

## Non-negotiables

- Do not edit oracle / gate judges to make profiles look better.
- Op microbench green ≠ accept; the cell's **registered gate** is acceptance.
- Under CUDA graph: prefer GPU-time / nsys node stats over naive wall for
  launch-count stories (launch cuts are often sub-linear).
- A roofline share divided by a NOMINAL peak is a hypothesis, not headroom —
  say which you used.
- A component share you did not decompose is a hypothesis too: a back-out from a
  gain (`share ≈ gain ÷ lever maximum`) assumes the lever converts its full
  potential. Measured counterexample: 12% predicted vs 52.1% actual (4.3×).
