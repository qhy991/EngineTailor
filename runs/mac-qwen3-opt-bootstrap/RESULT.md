# M4 optimization bootstrap profile

2026-10-02. Runtime source is unchanged trusted main `2070709`; Qwen3-0.6B
BF16 snapshot `c1899de289a04d12100db370d81485cdf75e47ca`, Apple M4 16 GiB.
This read-only profile establishes headroom before the manager dispatches
bounded source optimization. It is not an accepted optimization or gate run.

Command (model path set to the user's local Downloads/huggingface snapshot):

```bash
python -m enginetailor.models.mlx.profile --candidate-variant fusion \
  --output tmp/m4-opt-bootstrap/profile.json
```

The command ran under the new portable fcntl lock helper. Full stdout is in
`profile.log`; raw timing, model hashes, software and memory records are in
`profile.json`. The helper does not modify model arithmetic.

- Workload: prompt 512 / output 128 / context 2048 / B=1.
- Selected candidate slot: existing BF16 `fusion` (memoized norm/RoPE).
- Five-repeat steady synchronized decode median: **17.990644 ms/token**.
- Separate 16-step barriered diagnostic wall mean: **18.898654 ms/token**.
- Async scheduling: 10.633893 ms/token, 56.27% of diagnostic wall.
- Lazy graph building: 1.777771 ms/token, 9.41%.
- Sync wait: 6.483258 ms/token, 34.31%.
- Aggregate host/control zero-cost ceiling: **12.415396 ms/token / 65.69%**.

That ceiling is a counterfactual upper bound, not a promised gain. Async
scheduling includes backend scheduling work and sync wait is not GPU kernel
time. The two measurement modes have different barriers; do not mix their
absolute numbers into a paired optimization claim. This evidence supports
bounded profiling-guided launch reduction/fusion/compilation trials in the
fixed target, followed by same-session paired measurement and full gates.

Prior 512→128 numerical qualification and its limits are in
`runs/mac-qwen3-local/RESULT.md`. The manager must rerun the selected `fusion`
gate and negative control before source editing and use per-round semantic
comparison against the pinned original. No short/long-input failure is waived.

The new real-question gate was independently exercised on the unchanged BF16
`fusion` candidate: 220/222 teacher-forced steps agreed (99.10%); Chinese
108/109 (99.08%) and English 112/113 (99.12%) both passed the 98% floor.
Corrupted logits failed all 222 comparisons. Five-repeat decode timing was
18.064294 ms/token. Full evidence is in `real-question-gate.log` and
`real-question-control.log`. These are gate validation results, not a speedup.
