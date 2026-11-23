---
task_contract_version: 2
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "orchestrate/guard.py,orchestrate/gate_registry.py,enginetailor/models/inkling2/__init__.py,enginetailor/models/inkling2/contracts.py,enginetailor/models/inkling2/model.py,enginetailor/models/inkling2/serve.py,enginetailor/models/inkling2/runner.py,enginetailor/models/inkling2/gate.py,enginetailor/models/inkling2/bench.py,enginetailor/models/inkling2/e2e.py,enginetailor/models/inkling2/smoke.py,enginetailor/models/inkling2/vendor/__init__.py,enginetailor/models/inkling2/vendor/model_impl.py,enginetailor/models/inkling2/vendor/kernels.py,enginetailor/models/inkling2/vendor/loader.py,enginetailor/models/inkling2/vendor/oq_layout.py,enginetailor/models/inkling2/vendor/oq_virtual.py,enginetailor/models/inkling2/vendor/nax.py,enginetailor/models/inkling2/testdata/inkling2-mtpoff-capture.json,NOTICE,tests/test_inkling2_native_engine.py"
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "same frozen text suite as the bring-up lane: three disjoint windows of this repository's own EXPERIENCE.md at exactly 1024 / 4096 / 16384 tokens, batch 1, greedy, 128 generated tokens, EOS does not stop, fresh KV per request"
primary_metric: "suite_tpot_ms"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.inkling2.bench --out runs/bench-inkling2 --twin --blocks 5 --arm oq4e-mtp-off"
benchmark_repeats: 5
noise_budget: "inherited from the bring-up lane and not re-calibrated: the A/A twin must be reported with its drift before any latency claim, and an unusable twin (drift above 0.5 %) is a STOP. This task's primary acceptance is token equivalence, which is not a timing comparison and does not consume the noise budget"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "inkling2-native-engine"
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "none"
# 0, not 1: like the bring-up task this runs outside ordinary dispatch, so no
# `cli set-direction` can register a direction_id (tasks/TEMPLATE.bringup.md:17-22).
direction_policy_version: 0
win_bar: "ENABLE = all three: (a) token-identical to the unmodified oMLX app with MTP DISABLED on the same checkpoint, against a capture frozen before porting (greedy MTP-off is the deterministic configuration; `testdata/inkling2-mtpoff-capture.json`); (b) `python -m enginetailor.models.inkling2.gate` reaches GATE PASS with `--negative-control` still refusing, which requires the MTP draft to exist (Stage B); (c) measured suite_tpot_ms does not regress against the MTP-off external arm by more than the A/A twin drift. Free-running agreement against the transformers reference oracle is reported as evidence only and never as a pass/fail: the unmodified engine itself scores 87.5 % there. WIN = ENABLE plus a stable paired latency gain measured from the in-tree engine with the twin usable"
headroom_citation: "this is a lane conversion, not an optimization: the recoverable share it creates is the whole candidate surface, which today sits inside an application bundle and cannot even be declared (`source_change_paths` cannot express `_mirror/omlx/...`, the defect that stopped p1-prefill-route-judge). The measured prior that bounds what the engine itself can give is the reviewed oMLX-vs-stock-MLX entry in targets/qwen35-4b-dlite-m4-bf16-v1/ecosystem/review.md: within 1.5 % on one fresh request. Do not expect a speedup from the port itself; expect the ability to look for one with in-tree tools"
budget_limit: "one owner-reviewed session, <= 12h wall, staged: Stage A (base text forward + MTP-off equivalence) before Stage B (MTP draft), then the registered gate. Bar missed within budget -> record STOP in RESULT.md, leave the external lane as the anchor, do not self-extend"
gate_module: enginetailor.models.inkling2.gate
gate_command: "python -m enginetailor.models.inkling2.gate"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
---

# TASK: Move the Inkling-2-Mini engine into EngineTailor (native MLX lane)

**Slug:** `inkling2-native-engine`
**Role:** lane conversion — external oMLX runtime → in-tree MLX execution
**Predecessor:** `tasks/inkling2-mini-m5ultra-bringup.md` (that task qualified the *external* lane; this one replaces the runtime, not the contract)
**Weights:** `~/ApxInf-Model/Inkling-2-Mini` (`b85c3cfa…`, arm `original`) and `~/ApxInf-Model/Inkling-2-Mini-oQ4e-mtp` (`3eea0427…`, arm `oq4e`)
**Engine source being vendored:** `/Applications/oMLX.app/Contents/Resources/omlx/` (oMLX 0.8.2, per-file `SPDX-License-Identifier: Apache-2.0`)
**Prior review of this contract:** `campaigns/inkling2-mini-m5ultra-bringup/evidence/native-engine-task-blockers.md` (manager, 2026-11-23) — read it before amending anything here.

## 0. How this task is run — read first

Refused by the ordinary dispatcher **by construction**, exactly like the bring-up
task: `change_class: protected_infrastructure` (`dispatch.py:257-261`) and
`integration_policy: owner_review` (`dispatch.py:262-265`).

**It does not run in the campaign integration worktree, and it does not commit to
`campaign/inkling2-mini-m5ultra-bringup` while the campaign window is open.** The
judge (`orchestrate/inkling2_judge.py`, `submit`) refuses any candidate whose
`gate.py`, `contracts.py`, `runner.py`, `e2e.py` or `semantic.py` differ from the
lane tip. This task edits three of those five, so a commit to the lane branch
turns every queued and in-flight trial into `refused`. Run it in a **side
worktree on `owner/inkling2-native-engine`, based on `3769eb8f`**, and let the
integration worktree stay clean for the supervisor. The campaign window closes at
`2026-11-23T10:42:03Z`.

```bash
git -C ~/Research/EngineTailor-internal worktree add \
  ~/et-owner-native-engine -b owner/inkling2-native-engine 3769eb8f
export ENGINETAILOR_VENV="$HOME/Research/EngineTailor-internal/.venv"
```

## 1. The decision this implements

`campaigns/inkling2-mini-m5ultra-bringup/OBJECTIVE.md` recorded the external lane as
**forced, not chosen**: `mlx-lm` has no `inkling2_loop` architecture on `main`
(upstream PR `ml-explore/mlx-lm#2086`, open and unmerged), oMLX ships the only
implementation, and the published `mlx-community` oQ build came out of oMLX's own
quantizer. That forcing condition was about **upstream availability**, and it was
read as if it also forbade EngineTailor from owning the forward pass. It does not:

- `enginetailor/models/{qwen3,qwen35,llama,pi05}/model*.py` are in-tree executions,
  registered in `orchestrate/guard.py:MODEL_SPECS` so their oracle functions are
  frozen by an AST check;
- `enginetailor/models/d3lite/vendor/mlx_lm_gated_delta.py` is the precedent for
  "mlx-lm lacks a piece, so the lane vendors that piece under `vendor/`".

The owner decided on 2026-11-23 to convert this lane to that shape. What it buys:

| today | after |
|---|---|
| candidates shadow an app bundle through `PYTHONPATH` + `sitecustomize.py` | candidates edit files in this repository |
| `_mirror/omlx/...` paths cannot be declared — killed `p1-prefill-route-judge` | `source_change_paths` expresses the whole surface |
| the reference lives outside the repo, unprotected | the reference is AST-frozen by `guard.py:MODEL_SPECS` |
| MSL tooling (`models/mlx/candidate_metal_qk_norm_rope.py`, `fusion_kernels.py`) does not apply | it applies |

## 2. What must be ported — measured 2026-11-23, do not re-derive

Read off `/Applications/oMLX.app/Contents/Resources/omlx/patches/inkling2/`, with
imports extracted per file.

**Stage A — base text forward:**

| source | lines | imports outside `mlx` / `mlx_lm` |
|---|---|---|
| `patches/inkling2/model.py` | 934 | `mlx_lm.models.base.BaseModelArgs`, `mlx_lm.models.cache.{ArraysCache,CacheList,KVCache}`, `._kernels`, `.loader`, `.vision` |
| `patches/inkling2/kernels.py` | 544 | `is_nax_available` (below) |
| `patches/inkling2/loader.py` | 188 | none |
| `patches/inkling2/oq_layout.py` | 282 | none beyond the package |
| `patches/inkling2/oq_virtual.py` | 109 | none beyond the package |
| `custom_kernels/nax.py` | 11 | re-exports `omlx.custom_kernels.quant_matmul.fast.is_nax_available` |

Total 2 068 lines. `kernels.py:332` is `return bool(window) or not
is_nax_available()` — the branch the `R1`/`R2` arms argue over. Port it as a
lane-local probe with the same truth table; do not import the app's compiled
extension.

`model.py:32` imports `.vision` (`VisionArgs`, `VisionTower`) at **module level**.
`vision.py` is therefore vendored **unchanged** — chosen over rewriting the import
to be lazy, because it keeps the deviation count at zero. It is recorded as such in
`vendor/VENDOR.md`. The frozen text suite never reaches it; it costs 242 unreachable
lines and no changed bytes.

**Stage A does not pass the registered gate, and must not be described as if it
does.** `gate.py:374-379` raises unless the served model's reported draft settings
match `ANCHOR_DRAFT_ENABLED`, which is `true` for the anchor arm. Stage A has no
MTP. Its acceptance is the frozen MTP-off capture (§3), not `gate.py`.

**The gate is an HTTP client, so a ported engine needs a serving path.** The lane
has no in-tree server today: `serve_candidate.sh` execs the oMLX binary. A native
lane therefore needs its own serving entry point — `enginetailor/models/inkling2/serve.py`,
reusing the session shape already proven in `enginetailor/models/mlx/runtime.py`
(`MlxSession`: one cache, chunked prefill, lazy logits, synchronized top-1). Choose
it deliberately and record the choice; a port that cannot be reached by its own
gate is not a port.

**Stage B — MTP draft (do not start before Stage A is green):**

`patches/inkling2/dspark.py` is 385 lines but is **not** self-contained: its
`wrap_inkling2_dspark` lazily imports `omlx.speculative.dflash.DFlashDrafter`, and
`speculative/dflash/` is a further **1 712 lines** across `__init__.py`,
`drafter.py`, `kernels.py`, `selection.py`, `variants.py`, which in turn import
`omlx.patches.mlx_lm_mtp.batch_generator`, `omlx.patches.qwen35_verify_qmm`,
`omlx.patches.qwen35_packed_linear`, `omlx.model_settings`, `omlx.utils.sampling`,
and `mlx_vlm.speculative.drafters`. Budget Stage B as larger than Stage A. The lane
measures MTP **on**, and the registered gate requires it, so Stage A alone is not
the lane's number — say so plainly rather than reporting it as one.

**Not in scope, and why:** `processing.py`, `vision.py`, `vlm.py` (multimodal; the
frozen text suite never leaves the text stack) and `patches/inkling2/__init__.py`
(a registration shim that assigns into `mlx_lm.models` — a native lane owns its
model class directly and must not monkey-patch `mlx_lm`).

## 3. Equivalence is the acceptance rule

**The frozen oracle is not the port's target.** `testdata/inkling2-oracle.json`
was produced by the **transformers** BF16 reference (`producer.implementation`:
`Inkling2LoopForConditionalGeneration (publisher reference)`, on MPS via
`~/Research/oracle-env/bin/python`), not by oMLX. The unmodified oMLX engine
matches it only **87.5 %** when generating freely (phase-0 `runs/gate/gate-tf.log`:
p4096 80/128, first divergence at position 77 on a near-tie, gap 0.0476). The
registered gate is teacher-forced for exactly this reason — free-running agreement
"measures trajectory divergence, not per-step correctness". A faithful port
therefore reproduces *oMLX's* tokens, not the oracle's, and requiring oracle
equality would fail a correct port.

The port's equivalence target is instead:

1. **Token-identical to the unmodified oMLX app with MTP disabled**, on the same
   checkpoint, against a capture produced **once, before porting**, and frozen with
   a content address (`testdata/inkling2-mtpoff-capture.json`). Greedy MTP-off is
   the deterministic configuration; greedy MTP-on is not
   (`inkling2-lane-mac-studio`).
2. The unchanged **teacher-forced** gate at >= 98 %, once Stage B exists.
3. Latency compared **MTP-off in-tree vs MTP-off external** — the existing
   `oq4e-mtp-off` arm. Comparing an MTP-off engine against the MTP-on baseline
   (15.643 ms, ~1.7–2.0 tokens per cycle) measures the missing speculation, not the
   port.

Free-running agreement against the reference oracle is recorded as **evidence
only**, at whatever value it lands on.

**A token mismatch against the frozen MTP-off capture is a STOP.** Porting this
engine is a numerics exercise, not a numeric retune: same checkpoint, same
precision, same sampling envelope. If the in-tree path disagrees, the
disagreement is the finding — attribute it to a named op or layout difference. Do
not edit the capture, do not relax the gate, and do not present an unattributed
mismatch as a family of equally valid implementations.

Two traps already measured in this lane and still live here:

- Compare **token ids against the frozen file**, never two live runs against each
  other.
- The prompt windows are **characters**, not the bytes `wc -c` reports (418 637 vs
  325 796, CJK). Reuse `testdata/inkling2-prompts.json`; do not re-cut it.

## 4. Deliverables

1. `enginetailor/models/inkling2/vendor/` — the Stage A modules, renamed
   (`model_impl.py` for `model.py`, which collides with the lane's own `model.py`),
   each carrying its upstream `SPDX-License-Identifier: Apache-2.0` header.
2. `enginetailor/models/inkling2/model.py` — the lane's assembly point: it imports
   the vendored implementation, exposes the forward and the oracle entry points,
   and is the file `guard.py:MODEL_SPECS` freezes. Keep it thin; it is a seam, not
   a second implementation.
3. `enginetailor/models/inkling2/serve.py` — the in-tree serving entry point the
   gate talks to (§2).
4. `enginetailor/models/inkling2/testdata/inkling2-mtpoff-capture.json` — the
   frozen pre-port capture, produced before any vendored byte lands.
5. `NOTICE` — the vendored-origin entry: oMLX 0.8.2, exact source paths, and the
   Apache-2.0 license already present at `licenses/Apache-2.0.txt`. A delivery
   item, not a nicety.
6. `contracts.py` — the runtime declaration moves from "external, ships no
   `model*.py`" to the native shape. The pin, the workload and the precision
   constants do not change.
7. `runner.py` / `bench.py` / `smoke.py` — keep the external HTTP path working
   under an explicit arm while the in-tree path lands; the external engine is the
   fallback anchor until Stage A is green, and deleting it early destroys the only
   cross-check this task has.
8. `tests/test_inkling2_native_engine.py` — the contract test. It must fail on a
   real defect: prove it detects a perturbed weight-layout reader or a changed
   attention branch, not merely that it imports.
9. `RESULT.md` — the report from section 6.

## 5. Ground rules

- Work only in the side worktree. **No commit to
  `campaign/inkling2-mini-m5ultra-bringup` while the campaign window is open**
  (§0).
- The capture, the frozen prompts and the registered gate semantics are not
  editable by this task.
- Never mutate stock `site-packages`. The vendored copy under
  `enginetailor/models/inkling2/vendor/` is the only copy this lane imports.
- Pin what you vendor: record the oMLX version (0.8.2), the source path, a digest
  of each vendored file, and every deliberate deviation (e.g. the lazy `.vision`
  import) in `RESULT.md`. The upstream is an application bundle, not a published
  package — a digest list is the only reviewable record.
- `python -m enginetailor.smoke` (CPU, seconds) after every edit.
- Do not install or upgrade anything in-session.
- In-process checkpoint loads contend with judge trials for the same 96 GB: each
  full trial holds a 70–76 GB server and the e2e guard aborts on 0.5 GB of swap
  growth. CPU-side work (vendoring, digests, `NOTICE`, the `model.py` seam, test
  scaffolding) can proceed while trials run; equivalence runs wait in the
  accelerator-lock queue.

## 6. Report (write to RESULT.md)

- The equivalence table: prompt id → tokens compared → exact match yes/no, bound
  to the frozen capture's content address and to one candidate commit.
- Stage A vs Stage B status, stated separately. If Stage B is not done, the MTP
  path is unmeasured and the registered gate has not been run — do not fold it
  into a single pass/fail.
- Free-running agreement against the reference oracle, labelled as evidence.
- The vendored-file digest list (path, upstream path, sha256, deviations).
- Latency: the paired A/A twin with its drift, and the MTP-off external-vs-in-tree
  comparison with the sign convention stated (`candidate/baseline − 1`; negative
  is a gain for latency).
- Every observed mismatch, with its attributed op or layout difference, or an
  explicit "unattributed" — an unattributed mismatch is not a pass.
- Disposition: ported / partially ported / stopped, with the reason.
- Cost: wall clock, stages attempted, gate runs.

## 7. Finish

1. Write the section-6 report to `RESULT.md`.
2. Commit on `owner/inkling2-native-engine`.
3. Print, on its own line: `TASK-DONE inkling2-native-engine`

## 8. Environment

- `~/Research/EngineTailor-internal/.venv` (Python 3.9.6) runs the lane; every
  lane module carries `from __future__ import annotations`.
- The in-tree path needs an interpreter with `mlx` / `mlx_lm`. The bundled
  `cpython-3.11` plus `framework-mlx-base` provides `mlx 0.32.4` and
  `mlx_lm 0.32.3.dev8+g0d4d3d04f`, including `BaseModelArgs` and the three cache
  classes (import-checked, no model load). The lane venv has no `mlx`. Name the
  interpreter you use in `RESULT.md`; a lane that cannot name its own interpreter
  has not been ported.
- macOS publishes a system proxy through `scutil` and `urllib` honours it while
  ignoring the bypass list — `runner.py` already opts out; anything new that
  touches localhost must do the same.
