# probe-8 — evidence index

| file | what it is |
|---|---|
| `evidence/capture.json` | stage-A capture receipt: 42 layers × 2 long cells, production MLP inputs as BF16 bits; top-1 of each capture prefill matches the frozen first token; npz paths and per-layer input stats |
| `evidence/capture-all-retrieve-en-exception.npz`, `evidence/capture-all-retrieve-zh-exception.npz` | the captures themselves (~350 MB each, on disk, gitignored) |
| `evidence/attr-oracle.json` | per-layer FP64-oracle pass: input/intermediate maxima (the act256 saturation diagnostics) + incumbent GPU BF16 rel-RMSE |
| `evidence/attr-fp16.json` | per-layer real ANE fp16 rel-RMSE vs the oracle (37 clean at ~7e-4, 5 saturated) |
| `evidence/attr-int8.json` | per-layer real ANE int8 rel-RMSE (15 mild at 0.007-0.021, 27 saturated at 23-577 with 512/257 ceilings) |
| `evidence/attr-table.json` | the merged layer × error table with budgets (RESULT §1) |
| `evidence/attr-f16rs.json` | the five re-scaled fp16 programs re-scored: all 0.0002-0.0005 (RESULT §2) |
| `evidence/config-all_f16.json` | all-fp16 candidate: gate prediction (en 42/42, zh 29/33 — one token under), semantics readable; residency abort receipt of the pre-pacing load |
| `evidence/config-f16_rs5.json` | the candidate (42 fp16, five re-scaled): tf en 42/42, zh 32/33 = baseline-equal; free-running both cells readable, zh now baseline's own text; V2 all-GPU bit-exact; determinism reproduced; per-phase page ledgers |
| `evidence/config-f16_rs5_timing.json` | clean timing: per-round page ledgers, void rounds marked by their own swapout counters; en −27.92% (RESULT §4) |
| `evidence/config-all_i8.json` | int8 control: tf 0/42 + 0/33, non-language both cells (zh fails `unreadable()`), deterministic; probe-7 exact-text variance recorded (RESULT §7) |
| `evidence/fit-sweep-fp16.json` | residency sweep: 42 fp16 programs + engine, paced load, swapouts flat throughout (RESULT §5) |
| `evidence/oracle/L00..L41.npy` | per-layer FP64 oracle outputs (~1.4 GB, on disk, gitignored) |
| `scripts/probe_common.py` | vendored shared helpers (per-run cache root) |
| `scripts/ane_program.py` | the vendored program builder + GPU BF16 incumbent + int8 quantize pass, with the size guards |
| `scripts/wf_capture_all.py` | stage-A capture driver |
| `scripts/wf_compile_suite.py` | 84-program compile driver (subprocess per program, resume-safe) |
| `scripts/wf_attr_table.py` | attribution passes (oracle / ane per precision / merge) |
| `scripts/wf_rescaled.py` | the five re-scaled programs: compile + re-score |
| `scripts/wf_config_gate.py` | the config evaluator: per-layer placement map, V1/V2 validity, teacher forcing, free-running, determinism, timing (round-robin or timing-only), per-phase page ledgers, paced program load with swapout abort |
| `scripts/wf_fit_sweep.py` | the residency sweep |
| `scripts/run-*.sh` | launchers, both Metal locks via `orchestrate.lock_run` (compile launcher excepted, house convention) |

Program cache: `$TMPDIR/minicpm5-wf-probe-8-ane-cache/` (84 + 5 programs,
~4.5 GiB on disk). The wavefront schedule, pinned k/v path and
ane_feed/ane_join are probe-2/7's, carried in `wf_config_gate.py`.
