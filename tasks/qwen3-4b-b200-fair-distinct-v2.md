# TASK: Fair distinct B64 decode — reopen (v2) after STOP

> Prior cycle `qwen3-4b-b200-fair-distinct-decode` ended **STOP**: best distinct
> B=64 short **3.610** (need ≤3.55) and long **6.349** (need ≤6.10). Gaps are
> small (~1.7% / ~4%). This v2 reopens the **same** metric under official
> Claude subscription (`claude-opus-4-8[1m]`, effort xhigh). Do **not** claim
> identical-prompt fastpath numbers as success.

## 1. Target (fixed)
- Model: Qwen/Qwen3-4B bf16, `ANE_MODEL_DIR=/mnt/OS-oKqEXySb/models/Qwen3-4B`
- Hardware: 1x NVIDIA B200, **exclusive** (`flock /tmp/ane-b200-gpu-$CUDA_VISIBLE_DEVICES.lock`)
- Workload: **distinct-prompt** static batched graph decode (SGLang-aligned)
- Primary: `B=64, in=64, out=256` → ≤ **3.55** ms/step
- Secondary: `B=64, in=2048, out=64` → ≤ **6.10** ms/step
- No-regress: B=1 / B=16 short+long within 3% of prior fair baselines in
  `tasks/qwen3-4b-b200-fair-distinct-decode.md` §2
- Gate: `python -m omoe.gate 128` PASS; negative-control still convicts
- Prove every accepted timing: `identical_batch=False` / distinct prompts

## 2. Ground rules
- Work only in this worktree. Never edit the reference oracle.
- REUSE BEFORE BUILD. Keep identical fastpath available; optimize the ordinary
  distinct path only.
- Exclusive GPU; median-of-≥3 after warmup.
- Keep rejects with VERDICT docstrings. STOP with PARTIAL if thresholds missed.

## 3. Loop
1. Smoke → gate → remeasure distinct B=1/16/64 table into RESULT.md (baseline).
2. Profile B=64 short wall (attn vs GEMM vs launch).
3. One candidate at a time → gate → distinct bench → keep/discard.
4. WIN only if §1 primary+secondary+no-regress+gate all hold.

## 4. Done
Write `RESULT.md`, commit, print `TASK-DONE qwen3-4b-b200-fair-distinct-v2`.
