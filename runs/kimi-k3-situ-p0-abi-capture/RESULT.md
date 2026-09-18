---
slug: kimi-k3-situ-p0-abi-capture
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: abi_capture_evidence_complete
metric_direction: higher
metric_level: L2
cell: 17
gate_module: omoe.gate_kimi_k3_situ
precision: fp8
fp8_baseline_attr: kimi_k3_situ_mxfp4w_g32_mxfp8a_g128
recipe_outcomes: isolated-block-harness-reveals-jit-subprocess-deps=HELD;zeros-like-preserve-format-keeps-stride-permutation=NOT_APPLICABLE
direction_id: k3-situ-d1-abi-capture
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "At pinned SGLang 8d050dd, the source ABI and direct plain/masked operator reachability are established, but no reviewed artifact contains real full-target prefill/decode distributions and loaded identities for the selected deployment lane."
direction_evidence: RESULT.md,runs/kimi-k3-situ-p0-abi-capture/provenance.json,runs/kimi-k3-situ-p0-abi-capture/source-audit.md,runs/kimi-k3-situ-p0-abi-capture/abi-ledger.json,runs/kimi-k3-situ-p0-abi-capture/capture-plan.md,runs/kimi-k3-situ-p0-abi-capture/gate-faithful.log,runs/kimi-k3-situ-p0-abi-capture/gate-negative-control.log,runs/kimi-k3-situ-p0-abi-capture/smoke-initial.log,runs/kimi-k3-situ-p0-abi-capture/focused-tests.log,runs/kimi-k3-situ-p0-abi-capture/smoke-final.log,runs/kimi-k3-situ-p0-abi-capture/final-tree-audit.txt
direction_reopen_trigger: "The lab manager lands tested zero-dimension schema v2 plus the versioned default-off capture adapter/CLI, binds a real full-target request and exact deployment/cubin identities, captures both prefill and decode without payload copies, and emits validator-green non-synthetic workload rows ready to add and freeze."
summary: "Pinned-source ABI and weight-free operator authority are complete; real production prefill/decode capture is absent, so no workload rows or performance result were invented."
---

# Kimi-K3 SiTU ABI and capture authority

Outcome: `STOP / TESTED_STOP / MEASURED_STOP`. The exact faithful gate passed, its deliberate corruption control was convicted, all four SiTU source ABIs are recorded, and tracked source remains at the dispatch base. The evidence needed to freeze real full-target prefill/decode workload rows does not exist on this weight-free, GPU-0-only worker, so `abi_capture_evidence_complete` remains false. No source, default, package, environment, frozen record, or generated projection was changed, and no latency or throughput claim is made.

## Gate and control

| Authority | Repeats | Result | Key observation |
|---|---:|---|---|
| Exact faithful gate | 1 | `GATE PASS` | Plain BF16 decode, row-strided BF16 prefill, FP32-to-BF16 decode, and masked SiTU/MXFP8 postquant all passed on the leased B200. The masked fixture used `masked_m=[3,0,2,1]`; the empty expert's output/scale rows remained untouched. |
| Exact negative control | 1 | `CONTROL PASS` | A single output corrupted by `+2.0` was rejected (`passed=false`, `convicted=true`). |

The faithful structured output, including all error metrics, is preserved in `runs/kimi-k3-situ-p0-abi-capture/gate-faithful.log`; the control output is in `gate-negative-control.log`. The claim ceiling is local SiTU operator correctness and ABI reachability. The gate is not a full K3 request, model-quality judge, production route capture, or performance benchmark.

## ABI result

| Lane | Selector | Evidence status | Result |
|---|---|---|---|
| Plain TVM-FFI/header-JIT SiTU | `hidden_act=situ`, CUDA | Executed direct operator ABI | BF16 dense and row-strided inputs plus FP32-to-BF16 output passed; exact loaded cache artifacts are hashed. |
| Marlin Triton W4A16 SiTU | `moe_runner_backend=marlin` | Source-derived only | Full tensor/weight/scale/allocation/empty-row contract is recoverable; the historical TP2 HTTP smoke is only a containing-path record. |
| DeepGEMM masked SiTU + MXFP8 g128 | `moe_runner_backend=deep_gemm` and `SGLANG_DEEPGEMM_STANDARD_LAYOUT=masked` | Executed postquant subentry only | The task proved the masked SiTU non-packed-scale branch and an empty expert. It did not execute the surrounding grouped GEMMs, production packed UE8M0 scales, or real routing. |
| FlashInfer private trtllm-gen SiTU | `flashinfer_mxfp4`, SM100, precision `default`, valid private pool | Source-derived and unavailable | The private pool variable is absent, `available()` is false, and no private cubin identity was executed. Empty handling remains opaque. |

`runs/kimi-k3-situ-p0-abi-capture/abi-ledger.json` records, for every lane, its entry point, source path/hash, selector, input/output dtype and shape, stride/layout, scale/group semantics, destination owner, empty behavior, compiler/loader, and exact evidence tier. Weight MXFP4 group `32` and activation MXFP8 group `128` are separate facts with separate owners.

## Capture authority conclusion

The lab experiment `k3-situ-bringup-v1` is DRAFT. Its workload, command, measurement, and artifact ledgers are all empty and it has no freeze record. The reduced TP1/TP2 mini systems prove only their bounded HTTP composition claims; their DeepGEMM and FlashInfer failure descriptions lack the command/raw-log/tensor identities required here and remain prose rather than executed ABI evidence.

The lab validator currently rejects every tensor dimension `<= 0`. It can preserve an explicit zero in a histogram or `masked_m`, but it cannot faithfully freeze a real zero-extent tensor and stride. The canonical manager-owned follow-up must permit zero dimensions with defined empty-storage semantics and tests before such a row is frozen.

The smallest lawful seam is a new versioned external adapter/system, not an in-place edit of the already bound adapter or pinned SGLang. It is default-off, observes four stable Python entry points, reuses SGLang's zero-initialized per-pass expert recorder, records only metadata and bounded integer counts, and content-binds the exact JIT/binary/cubin actually loaded. The complete selector, schema, state machine, validation rules, commands, rollback, compatibility behavior, and claim boundary are in `runs/kimi-k3-situ-p0-abi-capture/capture-plan.md`.

## Five-step protocol

1. **MEMORY:** Consulted `recipes/INDEX.md`, both declared recipes, and repository experience. There was no prior Kimi-K3/SiTU target result to reuse. The isolated-block recipe changed the evidence bar: source presence and a containing-path smoke were not accepted as live dependency reachability, so this run bound the actual plain/masked JIT cache artifacts and requires the future capture to bind the selected deployment artifact. This does not claim deploy-time bytes can be removed. The zeros-like recipe did not apply because this task has no persistent `*_like` allocation candidate or `.contiguous()` deletion; exact strides were still recorded, and the independent lab zero-dimension schema gap was not conflated with that recipe.
2. **EVIDENCE:** Audited the target, empty draft experiment, both mini systems, the external adapter, pinned K3 call sites, all four SiTU paths, package/binary identity, GPU/runtime identity, and existing JIT cache objects. Profiling was intentionally not run: this is an archive-only authority task with no performance candidate or headroom claim.
3. **HYPOTHESIS:** The pinned source plus the exact direct operator gate can establish the four-lane ABI and isolate the missing authority, but existing lab records cannot lawfully establish real production row distributions.
4. **TRY:** Ran the faithful gate and corruption control exactly once each, with only physical GPU 0 visible and the pinned SGLang source on `PYTHONPATH`; made no implementation trial.
5. **JUDGE:** The hypothesis held. Operator authority is green and the missing evidence is precisely specified, but the primary evidence SLA is incomplete until a real full-target capture is produced. The required verdict is STOP, with no strategic merge or default change.

## Identity and repository verification

- Task repository branch/head/base: `task/kimi-k3-situ-p0-abi-capture` / `5870a0c3f6b5ce6cebea50b89bf6c6d91f8f2376` / the same commit.
- Pinned SGLang: clean `8d050dd880b8d176d6fa374f8663b6ee4560dc42`.
- K3 lab: clean `1caed13e23f0f5a8d49aff4d5b0b13fa2fa04b0c`.
- Target SHA-256: `c47fd5714b2e249c83571d1a7406e8507ac035888ad3220733d224975e56998b`.
- Device: exactly one visible `NVIDIA B200`, compute capability `10.0`, physical lease 0, UUID `sha256:890ef1fed11af01dd1de49ecdd317702924af4a6e14de76c43e735e4a3a90ea6`.
- Forbidden target variables `ANE_MODEL_DIR`, `ANE_MODEL_REPO`, and `ANE_CONDA_ENV` were absent.
- Initial smoke: PASS. Focused gate suite: 5/5 PASS. Final smoke: PASS.
- Contract v2 validation passed against the authoritative repository root and intake digest. The generated task/base projection lacks the deliberately excluded target intake file, so projection-local validation reported only that missing projection; no contract field drift was present.
- No `Op.variants` entry or implementation was added, so no variant `VERDICT` docstring is applicable.
- `HEAD` remains exactly the dispatch base; tracked/index diffs are empty. Evidence and this result are intentionally untracked for supervisor archival.

Full hashes, runtime/package paths, environment, GPU identity, and resolved artifacts are in `runs/kimi-k3-situ-p0-abi-capture/provenance.json`. The final tree proof is in `final-tree-audit.txt`.

TASK-DONE kimi-k3-situ-p0-abi-capture
