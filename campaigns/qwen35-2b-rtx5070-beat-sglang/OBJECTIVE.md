# OBJECTIVE — Qwen3.5-2B / RTX 5070 Laptop — beat SGLang

Manager must treat this as the **only** human goal. Sequencing comes from
`docs/OPTIMIZATION-FLOOR-checklist.md`. This is ASSISTED cell 6/7 continuing
work on tip after the 2026-07-24 dual-board re-anchor.

---

## Target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3.5-2B` (`ANE_MODEL_DIR` = HF snapshot below) |
| Hardware | 1× NVIDIA GeForce RTX 5070 Laptop GPU, **8 GiB**, WSL2, `sm_120` |
| Engine | omoe (package `omoe`) |
| Env | **`conda activate ane`** for omoe/gate; **`ane-anchors`** only for SGLang benches (`measure_sglang.py`) |
| Gate | `python -m omoe.gate_qwen35 128` (+ `--negative-control` after engine edits; gate 256 if lossy) |
| GPU lock | **all** GPU work under `flock /tmp/ane-rtx5070-gpu.lock` (8GB thrash risk) |
| External anchor | SGLang 0.5.15 same box (`ane-anchors`), dual scoreboard |

`ANE_MODEL_DIR=/home/anonymous/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc`

## Goal (one sentence)

**Comprehensively beat same-day SGLang** on Qwen3.5-2B @ depth 4096 (and 8192 when VRAM allows): both **decode gen_tps** and **prefill prompt_tps**, under precision-matched boards — without regressing gate or Ollama-F16 parity.

### Active mandate (2026-07-25)

After C3 Board A ENABLE (+13.6% PP opt-in) but Board B still **~0.55×** SGL fp8:
manager must **attribute the residual** (named kernels / bitwidth / MFU / blocked
unlocks) and **design a ranked optimization sequence** (C4
`sglang-pp-gap-rootcause-plan`), then dispatch the resulting GO TASKs. Hold
`decode-board-fair` until that PLAN is filed.

## Success metrics (must be measurable)

1. **Board B (absolute, precision-matched):**
   - **Decode @4k:** omoe tip ≥ SGLang `--quantization fp8` × **1.01** same-calendar-day (unload between stacks; SGL `mem-fraction-static=0.5`)
   - **Prefill @4k:** close the PP gap vs SGL fp8 (today tip ~7.9k vs SGL ~13.2k); target ≤ SGL×1.05 then stretch to ≤ SGL×1.01
2. **Fair bf16 board:** omoe `ANE_QWEN35_DECODE_LM_HEAD=bf16` ≥ SGLang bf16 (note: SGL bf16 needs `mem=0.85` on 8GB; prefer best-of-3 / cite VRAM caveats)
3. **Guardrails:** `gate_qwen35 128` PASS; negative control convicts; no e2e gen regression >3% vs tip on unchanged paths
4. **Hygiene:** tip is currently **mixed** (body bf16 + `lm_head` fp8+top4+dot; prefill bf16). Do **not** claim full-stack fp8 parity until body/prefill match the board. Dual scoreboard mandatory for lossy paths (`docs/BASELINE-qwen35-2b-rtx5070.md`)

### Same-day baseline to beat (2026-07-24, tip `f6fa4cd`)

Archive: `runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/`

| stack | gen@4k | PP@4k |
|---|---:|---:|
| omoe tip (lm_head fp8) | **76.9** | 7890 |
| SGLang fp8 | **80.58** | **13161** |
| omoe bf16 | **71.1** | 7812 |
| SGLang bf16 (mem=0.85) | 67.14 med / **70.89** best | 8562 |

Decode gap ≈ **4.6%**; PP gap is the larger absolute board.

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | **1** (8GB — never interleave two GPU engines) |
| max_tasks | 24 |
| max_wall_hours | 72 |
| auto_merge | **true** |
| min_e2e_gain to count as **WIN** | ≥**3%** gen@4k **or** ≥**5%** PP@4k on same-session A/B (8GB noise) |
| ENABLE merges | allowed when gate-safe, no tip regression, durable next-step stated |
| max_consecutive STOP without reopen | 3 → campaign `done` |

## Floor starting phase

Continuing tip (graph decode, split-K, lm_head fp8, many migrate STOPs already logged).  
**Start at Phase 6 saturation / next-lever survey** using measured headroom, then only reopen cells with fresh evidence.

Mandatory first TASK: **measurement survey** — tip Kineto/profile @4k + ranked GO/STOP table citing `docs/B200-TO-5070-TRANSFER.md`, `CAMPAIGNS.md` cell 6/7, `runs/qwen35-2b-rtx5070-sglang-decode-diff/`, and the 2026-07-24 scoreboard. Do **not** reopen these without precondition flip:

- bf16 GEMV / megakernel / decode-body-bytes / CuteDSL GDN e2e (prior STOP)
- DeepGEMM on sm_120, FA4 D=256 GQA, partial-RoPE SGL qk-fuse/prelude
- silent / default-on prefill `ANE_QWEN35_PREFILL_GEMM=auto` on tip bf16 board
  (STOP: thrash / gen−12%). **Allowed reopen:** declared prefill-fp8 Board B
  task (`tasks/prefill-fp8-board-beat-sgl.md`, backlog C3) with dual scoreboard
  + gate under the candidate env — still no silent tip default-on without WIN.

## Merge & optimization surface

- Auto-merge after independent verify; human not in merge path.
- Vendor deepen allowed under `vendor/` / documented pins — never stock site-packages.
- Oracle untouchable: `forward` / `_full_attn` / `_gdn` (and qwen35 twins).
- Prefer opt-in kill-switches when numerics razor-thin.

## Explicit out of scope

- Editing oracle / gate judges / acceptance semantics
- Treating “beats Ollama F16” as Board B absolute under fp8 tip
- Re-litigating CLOSED recipes unless preconditions flip
- Parallel GPU workers or same-process A/B that thrash 8GB

## Human escalate when

- Merge conflict / post-merge smoke revert / GPU lock deadlock / VRAM thrash false regressions
- Budget exhausted

## Attachments for manager

- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Baseline / dual board: `docs/BASELINE-qwen35-2b-rtx5070.md`
- Transfer matrix: `docs/B200-TO-5070-TRANSFER.md`
- Scoreboard: `runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/RESULT.md`
- Prior Board B: `runs/qwen35-2b-rtx5070-sglang-decode-diff/RESULT.md`
- `EXPERIENCE.md` / `CAMPAIGNS.md` / `recipes/INDEX.md` / `AGENTS.md`
