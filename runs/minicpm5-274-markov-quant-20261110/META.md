# run: minicpm5-274-markov-quant

- branch:      agent/minicpm5-274-markov-quant
- base:        895c4123a7fedfd2ad80d5409b9df2039560914f
- head:        895c4123a7fedfd2ad80d5409b9df2039560914f (read-only; no runtime source changed)
- archived-at: 2026-11-10T04:40:00Z
- worktree:    /Users/haiyan-mini/src/EngineTailor/minicpm-244
- issue:       #274 (MiniCPM5-2B / M4 agent workload, DSpark drafter draft cost)
- evidence:    devlocal/minicpm5-274-dspark-markov/ (untracked per AGENTS.md; not copied into the archive)

## Target and environment

- Model: MiniCPM5-2B BF16, revision f97400052a43d642bbc6e9975e2397e3ae6a6b52
- Drafter: openbmb/MiniCPM5-2B-DSpark, revision 114a20fdbf53220712c7fbdd7dccddbf1dedebb4
- Device: one Apple M4, 16 GiB unified memory
- Suite: targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json, 16 cases, loaded
  through contract.read_suite / contract.fixed_inputs
- Interpreter: devlocal/minicpm5-244-profile/venv (mlx 0.31.2, mlx-lm 0.31.3).
  Required: the DSpark path reads KVCache.state, whose arity differs in
  mlx-lm 0.32.0, where the #244 gate crashed.
- Locks: every draw ran under orchestrate.lock_run holding both
  /tmp/enginetailor-metal.lock and ~/.cache/enginetailor/metal-measure.lock

## Status

Read-only measurement nomination. No registered gate or control was drawn, no
runtime source was modified, and the DSpark default remains OFF at seven
proposals. The quantized projection is built at runtime inside the benchmark
process with `nn.QuantizedLinear.from_linear` and swapped onto the loaded
drafter; the shipped `dspark.py` is untouched.

## Memory accounting

Two draws. `run1` voided under the swapout guard: +1,960 pages appearing
between repeat 1 and repeat 2, then flat for the remaining three repeats.
`run2` is MEASURED with swapout growth 0 across all five repeats, after a 150 s
cooldown. Both draws are reported in RESULT.md; the direction agrees across
them and across the clean/contaminated subsets of run1, while the request-level
magnitude does not, which RESULT.md states rather than averaging away.

Boot `stored_compressed` was 0.76 GiB (run1) and 0.89 GiB (run2), both under
the #273 ceiling. Note that on this host that preflight does not predict the
guard outcome; see the retraction in runs/minicpm5-wf-k32-deliver/RESULT.md.

Files: RESULT.md (this run's report) and this file. Raw measurements stay in
the worktree under devlocal/minicpm5-274-dspark-markov/ per AGENTS.md.
