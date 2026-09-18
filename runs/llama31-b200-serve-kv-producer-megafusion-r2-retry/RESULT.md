---
slug: llama31-b200-serve-kv-producer-megafusion-r2-retry
verdict: FAIL
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vibesys_c16_aggregate_output_tokens_per_second
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 10
gate_module: omoe.gate_llama
precision: bf16
fp8_baseline_attr:
recipe_outcomes: kv-write-fusion-combined-buffer=HELD;rope-kvstore-standalone-c-abi=HELD
direction_id: llama-kv-producer-megafusion-r2
direction_outcome: BLOCKED
direction_reason_code: DEPENDENCY_UNAVAILABLE
direction_reason: The immutable task substrate omits the required omoe.serve_openai module and does not authorize restoring that target overlay, so the exact accepted-tip c16 arm and paired acceptance metric cannot execute.
direction_evidence: RESULT.md,runs/llama31-b200-serve-kv-producer-megafusion-r2-retry/evidence/baseline/server_source_failure.log,runs/llama31-b200-serve-kv-producer-megafusion-r2-retry/evidence/baseline/source_inventory.log
direction_reopen_trigger: Redispatch from an integration closure containing the exact authoritative omoe/serve_openai.py used by this target, include that path in the immutable source/guard contract, and provide an actually exclusive idle GPU lease while preserving the same metric and gate.
summary: Infrastructure/provenance FAIL; the required server module is absent from the dispatch substrate, no candidate was implemented, and no performance claim is made.
---

# LS19C-R2 retry — direct RoPE-producer KV store

## Outcome

**FAIL — infrastructure/provenance; hypothesis untested.** The dispatch/base
commit is `e2170723f2dcfb785351c3343e1c58f5aa9d83c3`. That tree does not contain
`omoe/serve_openai.py`, although the task fixes the server authority as:

```text
python -m omoe.serve_openai --arch llama --host 127.0.0.1 \
  --port 18133 --capacity 16 --max-len 2048
```

The exact dispatch-pinned interpreter exits before argument parsing:

```text
$HOME/miniconda3/envs/sglang/bin/python: No module named omoe.serve_openai
```

This is not a missing package that the worker may install. `base-manifest.exclude`
explicitly classifies `omoe/serve_openai.py` as family-bound target tooling, and
the immutable `source_change_paths` does not authorize it. Copies exist on
`main` and `target/llama31-8b/b200/serve-c16`, but their SHA-256 hashes differ
(`ae67d2a4...c2055` versus `5bbec65c...34a9a`), and the lifecycle forbids using
either ref as an ad hoc experiment overlay. Importing one would make c16 measure
unregistered runtime source and invalidate the guard.

Consequently the mandatory pre-edit valid accepted-tip c16 arm cannot run, no
opposite-order candidate pair can be valid, and no candidate from this worktree
can satisfy the task's acceptance contract. No optimization source or test was
edited, no candidate was captured, and the default path is unchanged.

The physical lease was also not exclusive during preflight. Both observations
found a foreign `sglang::scheduler_TP1` using about 41,968 MiB on physical GPU 1;
the process restarted from PID 1979874 to PID 2061480, and both process working
directories resolved to `$HOME/kimi-k3-kernel-lab`. No model workload
was launched from this task against the contaminated lease.

## Five-step decision record

1. **Memory.** Read `PHILOSOPHY.md`, the full task/compiled contract, both
   required recipes, relevant `EXPERIENCE.md`, the metric and library-source
   contracts, the R2 intake, LS19 attribution, the archived LS19C result and
   three-file patch, and the first infrastructure-invalid R2 result.
2. **Evidence.** The registered primary bottleneck is 32 residual combined-KV
   scatters at 0.266425 ms/step and 5.3491% of served wall. The archived exact
   mechanism saved 0.252122 ms/step and removed all 32, but that is historical
   headroom, not current-task performance. Current preflight proved the pinned
   server entrypoint is absent and the leased GPU is occupied by another
   worktree.
3. **Hypothesis.** Reusing zero-copy physical-stride K/V views and
   `out_loc = batch_idx * physical_len + idx` with the existing one-launch SGL
   RoPE/KV-store producer should remove the 32 scatters and recover at least
   0.18 ms/step. The expected signal was 32 scatters to zero, 32 SGL producers,
   and at least 5% in each valid c16 pair.
4. **Try.** None. The smallest complete vertical slice starts with one valid
   accepted-tip c16 arm. That authority cannot start on this immutable source
   tree, so implementing the candidate would spend GPU budget on a result that
   can never be accepted.
5. **Judge.** Infrastructure/provenance FAIL and direction BLOCKED, not a
   measured STOP. The producer-store performance hypothesis remains untested in
   this dispatch.

## Completed preflight evidence

| Check | Result |
|---|---|
| Task contract | PASS v2; task SHA-256 `ae98b6377f74c9ab453809181d4e0c0b4491116d8acc4261fe17ab26e97c55cb`; compiled contract SHA-256 `84d78ee1d931a1733ec938cd89efacffd4b4ac04daeb623f00914fd3c697cc3b` |
| Intake binding | PASS; `8645b7a59200bdd782455314e6cf30f3fd4f1b1237b0ec42e3c7721211806e34`; no admitted external candidate |
| Dispatch/base | `e2170723f2dcfb785351c3343e1c58f5aa9d83c3`; correct `task/...-retry` branch |
| Immutable verifier interpreter | `$HOME/miniconda3/envs/sglang/bin/python`, from campaign `verify_env` |
| Environment | conda `sglang`; Python 3.12.13; PyTorch 2.11.0+cu130; CUDA 13.0 |
| Vendor probe | PASS: FlashInfer 0.6.12, DeepGEMM 0.1.4, Triton 3.6.0, sgl-kernel 0.4.4, SGLang 0.5.15, FlashAttention/CuTe present |
| SGL producer header | SHA-256 `00f0e12f053b34b6d910e1b10d0d8a69bceb8c01b785ab54c8e45dff224b4a34` |
| Pre-edit smoke | `SMOKE PASS` under the exact conda interpreter |
| Required server source | FAIL: absent from HEAD; exact `python -m omoe.serve_openai --help` exits 1 |
| Leased GPU | NVIDIA B200 sm_100, UUID `sha256:2e6b38ab064dc71498f6c23737ea4783d292d59f717055f015b6ac4b643945b0`; not exclusive at both observations |
| Gate/control, B1 TG, hard B16, focused census, c16 | Not run; exact c16 acceptance was structurally impossible before candidate implementation |

The initial provenance command contained a quoting-only `python -c` syntax
error; the immediately appended exact-interpreter probe succeeded and records
the authoritative Python/Torch/CUDA values. It did not affect smoke or the
dependency conclusion.

Evidence is under
`runs/llama31-b200-serve-kv-producer-megafusion-r2-retry/evidence/baseline/`.

## Archived mechanism and recipes

The consulted archived patch has SHA-256
`0540a6c83f66db5166422c032da36009895a9ca006da87f6cbdfd31765ae5e35`;
its RESULT has SHA-256
`afdd49fcb0dcffaf3580c90a78aae37c3c2937af9cfd2a18e128600f8919d918`.
It remains the correct bounded implementation plan, but no archived timing is
relabelled as retry evidence.

- `kv-write-fusion-combined-buffer=HELD`: current source still owns the
  `(B,max_len,2,n_kv,d)` combined allocation and the registered residual
  one-scatter-per-layer mechanism. This establishes applicability only.
- `rope-kvstore-standalone-c-abi=HELD`: the existing SGL one-launch
  `apply_rope_inplace_with_kvcache` seam and exact header hash remain available.
  The historical native two-kernel alternative remains ineligible.

No new transferable kernel lesson was measured, so no recipe was drafted.

## Source, rollback, and cost

There is no tracked source/test/vendor diff from the task base. Root
`RESULT.md`, the design note, adapted but unexecuted evidence helpers, and all
command logs remain untracked as required. No package was installed or
upgraded, no stock site-package was edited, and no source was borrowed from a
different ref. The accepted tip and every rollback selector remain unchanged.

Cost: one contract/provenance pass, one vendor probe, one CPU smoke, zero model
loads, zero candidate variants, zero gates, and zero c16 pairs. The early stop
avoided spending the shared GPU budget on evidence that the immutable task
could not accept.

TASK-DONE llama31-b200-serve-kv-producer-megafusion-r2-retry
