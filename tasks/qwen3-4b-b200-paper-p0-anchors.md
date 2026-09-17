# TASK: B200 same-machine anchors — vLLM retry + full progress matrix (paper §7)

> **Paper-close P0.** Observation / measurement only. No engine optimization.
> See `docs/CAMPAIGN-2026-07-17-paper-close.md`.

## 1. Target (fixed)
- Model:     Qwen/Qwen3-4B (bf16; `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`)
- Hardware:  **1x NVIDIA B200** (exclusive GPU for all benches)
- Goal:      Land a same-machine anchor table on this B200 for omoe + SGLang +
             vLLM (if installable). **Report losing cells** — they support the
             "specialist claims only its cell" thesis.
- Out of scope: changing omoe kernels; new optimize cycles; B300-only claims
             unless vLLM install fails (then fall back per A3 and cite B300
             recorded values with explicit `hw=` tags).

## 2. Non-negotiables
- Exclusive GPU: check `nvidia-smi` — chosen GPU idle before every gate/bench.
- Median-of-5 where the harness provides it; paste environment manifests.
- Append ledger via `scripts/bench_progress.sh` (not dry-run) with a clear
  `--note`.
- Do not edit the reference oracle / judges.

## 3. Procedure (ordered)
0. `python -m omoe.smoke` must PASS on this checkout.
1. **vLLM install retry (A1).** Prior B200 install failed; env has changed —
   retry a clean install into the anchors conda env (`ane-anchors` or document
   the env you use). If install still fails: write the failure log into
   RESULT.md, then fall back to **A3**: cite existing B300 vLLM rows and mark
   every B200 matrix row that lacks vLLM as `status=SKIP` with reason.
2. Confirm SGLang one_batch path works (`python measure_sglang.py --help` /
   a tiny B=1 smoke).
3. Run the **full matrix** (decode + prefill + losing cells):

   ```bash
   export ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B
   export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
   scripts/bench_progress.sh --matrix --note qwen3-4b-b200-paper-p0-anchors
   ```

   If anchors envs are split, set `ANE_CONDA_SGLANG` / `ANE_CONDA_VLLM` as needed.
4. Optionally refresh omoe-only configs if the matrix path skips them:

   ```bash
   scripts/bench_progress.sh --matrix --omoe-only --note qwen3-4b-b200-paper-p0-anchors-omoe
   ```

5. Regenerate `docs/PROGRESS.md` (the progress script does this) and verify
   WebUI `/api/progress` shows the new note if the server is up.

## 4. Report (RESULT.md)
- GPU index used + proof it was idle (nvidia-smi snippet).
- vLLM: install PASS/FAIL + version or fallback citation.
- Table: decode B∈{1,16,64} × shapes in the matrix defaults; prefill lens;
  each stack's ms and tok/s. **Explicitly list cells where omoe loses.**
- git SHA, date UTC, cost wall-clock.
- Print: `TASK-DONE qwen3-4b-b200-paper-p0-anchors`

## 5. Finish
Commit only ledger/docs/RESULT artifacts needed for this measurement (no engine
code). Archive under `runs/qwen3-4b-b200-paper-p0-anchors/` via orchestrator if
asked — worker must leave RESULT.md + TASK-DONE line.
