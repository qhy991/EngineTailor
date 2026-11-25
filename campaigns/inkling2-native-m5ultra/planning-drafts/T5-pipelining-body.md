## 1. Hypothesis (manager)

The manager's capture of `a0d621d8` (`manager-s3-tip2-e1k-1`, e1k, 135 correlated cycles, traced) splits each verify cycle
by host phase (`~/Research/inkling2-native-external-evidence/manager-s3-tip2-e1k/e1k.json`, `run.cycles.phases`):

| host phase (`native._generate_mtp`) | wall ms/cycle | GPU busy ms/cycle | GPU idle ms/cycle |
|---|---|---|---|
| build: `draft.propose` + `mx.async_eval(props)` + `_verify_forward` graph construction (t0→t1) | 3.67 | 2.01 (the draft) | **1.67** |
| encode: `mx.async_eval(target, …)` (t1→t2) | 13.91 | 12.89 | **1.03** |
| wait: `target.tolist()` (t2→t3) | 2.09 | 2.00 | 0.09 |
| host: accept, rollback, `draft.queue` (t3→t4) | 0.34 | 0 | 0.34 |

Untraced, the cycle is 19.19 ms with about 2.3 ms of idle; trace overhead is about 0.8 ms per cycle. Two mechanisms leave
the GPU idle:
- **(a) Build.** The draft's ~2.0 ms of GPU work finishes while the host is still building the verify graph (3.67 ms wall
  traced).
- **(b) Encode.** The GPU waits for MLX to commit the first verify command buffer.

Submitting the verify in pieces while it is being built hides both, without changing a single kernel: call
`mx.async_eval` on the hidden state after every N visits inside `_verify_forward` (or the model forward it calls),
starting early. Combined with the draft already in flight, the GPU starts on visit 0 while the host builds visit N+1.
**The graph and kernels are unchanged, so outputs are bit-identical by construction.** Only command-buffer boundaries
move. Verify this; do not assume it: no `mx.compile` region may span a split point.

Also in scope: making the build itself cheaper (Python-side graph construction per visit: cached shapes, prebuilt
index arrays, fewer Python-level ops), and the host phase (0.34 ms) where independent of `tl`.

**Expected.** −0.8..−1.6 ms per e1k cycle untraced, which is TPOT −4..−8% at e1k and less at e100k (its cycle is longer);
suite −2.5..−5% vs R.

**Falsifier (pre-registered).** Any one of these:
- the R0 price shows < 0.8 ms per e1k cycle of GPU idle recoverable in the build+encode window (untraced; use the native
  `enginetailor.headroom.driver.CycleRecorder` marks or the engine's `cycle_log`);
- the best split pattern's paired e1k TPOT gain is not positive in every pair;
- outputs are not token-identical;
- the full trial is not ADMITTED.

## 2. Method

1. **R0, price (≤ 40 min).**
   - Measure the untraced e1k cycle with per-phase marks (`build_ms`, `encode_ms`, `wait_ms`, `host_ms`).
   - Measure the verify's host build time per visit (instrument `_verify_forward` or the model forward per visit).
   - Measure the GPU time of the draft alone and of the verify alone with one-command-buffer timing.
   - From these, compute the idle a perfect overlap would remove. Write `runs/<slug>/r0/price.json`.
   - **STOP per the falsifier if it fires.**
   - Optional: a capture-service request of the base (e1k) gives the per-phase GPU occupancy directly (the manager's
     report above is that for `a0d621d8`).
2. **R1, split submission.** Add an `mx.async_eval` of the running hidden state every N visits (pre-registered sweep
   N ∈ {4, 8, 12, 24} on the paired protocol, choose the best; one kill switch `RUNTIME_*` defaulting on, with N as a
   module constant).
   - Check `array_equal` of logits, taps and KV/conv state for full verify cycles and decode steps vs the switch off.
   - **Commit on pass.**
3. **R2, cheaper build (optional, if ≥ 60 min remain).** Profile the Python build of one verify, e.g. with `cProfile` on
   the build window only, and remove host work that does not change the graph: per-visit allocations, repeated
   shape/dtype queries, rebuilt index arrays, `mx.array` constructions of constants. Same checks; paired protocol;
   **commit on pass**.
4. **Identity.** The final HEAD must be **token-identical to the base** on all six judge cells at full length, plus the 3
   gate prompts × 128 tokens, with MTP on and MTP-on == MTP-off. Split the runs; tool calls cap at 10 min.
5. **Judge.** `fast`, then `full`, on the final HEAD. Then `gate_native_judge`, RESULT.md and `worker_handoff`.

Load and cite:
- `skills/enginetailor-launch-graph/SKILL.md` (host-sync / launch-bound work: "prove you are launch-bound", "close the
  gap between replays");
- `skills/enginetailor-profiling/SKILL.md`;
- `skills/metal-profile-report/SKILL.md`;
- `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`).

KernelWiki: `/Users/infini-studio/src/metal-kernelwiki/mwiki query 'command buffer commit latency async eval overlap' --limit 5`.
Read `OBSERVER-NOTE-20261125T0721Z-first-gpu-trace-and-where-the-idle-is.md`: one command buffer per eval made it
**worse**. The split here keeps MLX's own packing and adds asynchronous submission points.
