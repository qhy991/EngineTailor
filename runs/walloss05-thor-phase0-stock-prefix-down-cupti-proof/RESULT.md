---
slug: walloss05-thor-phase0-stock-prefix-down-cupti-proof
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: native_fp8_instruction_sites
metric_before:
metric_after:
metric_direction: higher
sla_target:
metric_level: L2
cell: 15
gate_module: omoe.gate_walloss
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-fragment-reachability-gates-fuse=HELD;header-jit-source-fusion=NOT_APPLICABLE;prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun=HELD
direction_id: thor-stock-prefix-down-cupti-proof
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: The exact stock prefix-down symbol launched twice through cuLaunchKernelEx, but the sole permitted CUDA 13 module callback implementation rejected all eight resource payloads before copying a cubin, so no exact-function SASS or native-FP8 count exists and the budget forces STOP.
direction_evidence: RESULT.md
direction_reopen_trigger: A fresh manager-authorized proof must decode the CUDA 13 generic resource callback envelope and validate its module descriptor before the one exact replay; this worker did not retry.
stop_reason: MEASURED_STOP
summary: The exact nvjet prefix-down launch was reached, but the sole callback capture failed before producing module bytes, so native SM110 FP8 remains unproven and the archive-only task stops without integration.
---

# RESULT — Wall-OSS-0.5 Thor stock prefix-down CUPTI proof

## Terminal verdict

**STOP / TESTED_STOP / MEASURED_STOP.** The one legal default-mode injected
replay ran successfully and logged the exact target function twice:

```text
callback_id=652 api=cuLaunchKernelEx
symbol=nvjet_qqsss_256x128_128x5_2x1_2cta_v_bz_TNT
```

The module capture did not succeed. The minimal injection interpreted each
module-resource callback payload directly as `CUpti_ModuleResourceData`.
All eight module events failed its required non-null `pCubin`/nonzero
`cubinSize` check, producing:

```text
INJECTION_FINAL status=error modules=0 launches=10 errors=8
```

The front-matter proof command therefore exited `1`, exactly as its fail-closed
contract required. No callback-captured module bytes existed, so neither
`cuobjdump` nor `nvdisasm` was run on an exact function. The primary metric is
**unmeasured**, not zero: no value is claimed for
`native_fp8_instruction_sites`, and the prior `+14.046336 ms` operator filter
does not qualify.

The TASK pre-registers callback/build/replay failure as an immediate stop. An
EAGER replay is legal only after a clean capture whose default module inventory
lacks the exact function; it is not a retry for a callback decoder error.
Accordingly, this worker did not patch the injection and did not run a second
replay.

The accepted `ANE_WALLOSS_VARIANT=fused_rmsnorm` runtime was unchanged. Its
faithful gate, negative control, guard, strict task contract, and final smoke
all pass.

## Five-step decision protocol

### 1. Memory

I read `.task-contract.json`, `TASK.md`, `PHILOSOPHY.md`, the campaign
OBJECTIVE and complete PLAN, the manager's
`phase0-cupti-cubin-replan.md`, the archived stock scalar-scale RESULT and
native-proof receipts, the installed CUDA 13.0 CUPTI callback header and
official injection sample/README, `recipes/INDEX.md`, relevant
`EXPERIENCE.md` entries, and all three declared recipes.

That memory fixed the scope:

- prior exact-tensor evidence already measured prefix-down
  `M606 K11008 N2048` at `0.382384 ms` FP8 versus `0.772560 ms` BF16,
  cosine `0.999716401`, projecting `+14.046336 ms` over 36 calls;
- the trace already named
  `nvjet_qqsss_256x128_128x5_2x1_2cta_v_bz_TNT`;
- NCU, CUDA-GDB, latency remeasurement, custom kernels, other shapes, and
  tracked edits were forbidden;
- only a same-process launch-to-callback-module-to-exact-SASS chain could
  qualify the direction.

### 2. Evidence

All Python, smoke, compile, replay, model, and GPU commands ran as UID/GID
1000 in container
`ane-walloss05-thor-runtime`
`cd7296279f9092223f664721ba6d9a5ebd891140a11635d101d3bfb66573cc75`,
image
`sha256:516624fe3cc4a36655cca1e0da66fbbe8fb165f4b53634fa196b7e2bac8faec5`.
The lease was exactly `CUDA_VISIBLE_DEVICES=0`. Every compile/replay/model/GPU
command held `/mnt/users/wangxiaojian/shared/thor-gpu.lock`, identity
`66305:31487090`; the pre-proof, pre-gate, and pre-control `pmon` receipts were
quiet.

The manager-pinned installed identities all matched:

| Input | Observed SHA-256 / version |
|---|---|
| `cupti_callbacks.h` | `b2f82221fb03ecb2b2a27afa2d64284babdf49fee1a3a2811258d473285e1105` |
| official injection sample | `4a8333cc3b2fa3ab577e16ff4fb2b1e5a9bfe0108c67a71e7c6a0764017a2137` |
| official injection README | `d90400cf8ff0859476f74eb3de4f081d589de10bf8b5b0a09ae2439e69f6ade9` |
| `libcupti.so.13` | `a55e03ccab21830f5b9d1ca7a02ecd59c557e0d54c769a181ad1140a3cff8ac1`, resolved `libcupti.so.2025.3.1` |
| NVCC | `fbb111f057786ddd10ba723d993cc7dd43abf978b6baa32fedd3c9d806dc79e1`, `V13.0.88` |
| `cuobjdump` | `b73eed3404e7a2f73f4c5dc30b895876ca42d26be58011b7a1029a4542f011c2`, `V13.0.85` |
| `nvdisasm` | `bc40070d596fa49b81c0905ca1d05e457aaec071280f742997d4a0b511781b25`, `V13.0.85` |
| archived replay | `2ec73f3cc0f340ff5813ff032cef1aec879b7d4ed354410b11e3586ac44cb0c4` |

The installed contracts expose `InitializeInjection`,
`CUPTI_CBID_RESOURCE_MODULE_LOADED`, `CUpti_ModuleResourceData`,
`cubinSize`, `pCubin`, launch `symbolName`, `cuptiSubscribe`, and the four
ordinary/PTDS `cuLaunchKernel`/`cuLaunchKernelEx` callback IDs used by the
minimal injection.

### 3. Hypothesis

The falsifiable claim was:

1. the archived exact-shape replay would log the exact `nvjet` launch;
2. the same process's module callback would copy the unique cubin containing
   that exact function;
3. SM110 exact-function output from both installed disassemblers would contain
   at least one `UTCQMMA`/equivalent site;
4. it would contain neither `F2FP.F16.E4M3`-class widening nor FP16 `HMMA`.

Any callback error, missing or ambiguous module/function, architecture
mismatch, absent native instruction, widening evidence, or temporary-file
leak was a pre-registered falsifier.

### 4. Try

The untracked source built one 72,808-byte AArch64 PIC shared library:

| Artifact | SHA-256 |
|---|---|
| injection source | `bc7ce42588231a3cdd29dc0c37d2bcf1c47632bd517f66cb5777e4965fd9c5fc` |
| injection library | `aa59896769f95dc549c8b36dc62a9cb6fdaf0adae783532cc9448d3828a729da` |
| build receipt | `8e4da402a212dd6918be9986f9182c9d027518f006c2bfb5cf014ac3f6b98532` |

`nm` found exactly one exported `InitializeInjection`; `ldd` resolved
`libcupti.so.13`; compilation returned zero. The library enabled only the
module-loaded callback and callback IDs 307, 442, 652, and 653.

The exact front-matter command then ran once in default module-loading mode.
The archived replay returned its required PASS marker, and CUPTI launch
callbacks logged ten launches total, including the exact `nvjet` symbol twice
through callback ID 652. Module callbacks fired eight times, but the direct
module-data cast yielded no valid cubin pointer/size on every event. The
compact launch log SHA-256 is
`4d826e2348b225cfb4f01375f6e89e15e5e7ceca98c2019aff37f61fc999ef30`;
the replay receipt SHA-256 is
`9acfb46e51fd1db03d56518e2a05e33d96eeaa24aa931b7f0f45acd985547dc2`.

The process-unique temporary capture directory was removed on failure. The
capture root is empty, and no `.cubin`, full SASS, or full `nvdisasm` file
exists under `evidence/`, `runs/`, `vendor/`, or Git. The compact terminal
JSON is `evidence/cupti-prefix-down-proof.json`, SHA-256
`4371e43bd87fb86aacf785ba2f61e630933b69b25d5d578b743052038b18a2d7`;
it records `metric.measured=false` and never substitutes a zero.

### 5. Judge

The qualification chain is:

| Requirement | Result |
|---|---|
| exact replay completes | **PASS** |
| exact target launch logged in same injected process | **PASS**, 2 × `cuLaunchKernelEx` |
| callback initialization | **PASS** |
| valid module bytes copied | **FAIL**, 0 of 8 module events |
| unique exact callback module/function | **NOT REACHED** |
| exact SM110 `cuobjdump` + `nvdisasm` | **NOT RUN** |
| explicit native FP8 instruction site | **UNMEASURED** |
| no widening evidence | **UNMEASURED** |
| temporary/raw artifact policy | **PASS** |
| integration/default change | **forbidden and not performed** |

The direct-cast callback decoder is the measured stop mechanism. The installed
generic resource callback interface also exposes
`CUpti_ResourceData.resourceDescriptor`; using and validating that envelope is
a concrete fresh-task hypothesis, not evidence obtained here. This worker does
not self-dispatch or claim that the descriptor path works.

No runtime `Op` variant was created: this task permits instrumentation only,
and its failed untracked injection plus receipts are retained in `evidence/`.

## Acceptance and regression receipts

| Required item | Result |
|---|---|
| strict v2 task contract | **PASS**, metric `native_fp8_instruction_sites`, direction higher |
| initial container smoke | **SMOKE PASS** |
| final container smoke | **SMOKE PASS**, byte-identical SHA-256 `ab9d29aafc81a5e11b8502d433f88c8e8f88aaba224120e59d021bd6252b7b52` |
| oracle guard | **PASS**, judges/oracle untouched |
| configured faithful gate | **GATE PASS** |
| oracle self-consistency | exact; normalized/action max delta `0` |
| accepted `fused_rmsnorm` | rel-L2 `7.023949e-04`, cosine `0.999999821`, max abs `1.542449e-03`, finite `(1,32,26)` |
| configured negative control | **CONTROL PASS** |
| broken control | rel-L2 `2.171872e-01`, cosine `0.978222787`, max abs `3.774543e-01` |
| tracked/default/runtime change | none |

## Declared recipe outcomes

| Recipe | Outcome | Concrete effect |
|---|---|---|
| `native-fragment-reachability-gates-fuse` | `HELD` | Execution reachability, not a configured name, was load-bearing: callback counts proved the exact function really launched twice even though module capture later failed. |
| `header-jit-source-fusion` | `NOT_APPLICABLE` | The target is a black-box stock `nvjet` JIT dispatch and this task forbids source/backend changes; no editable header-JIT fusion precondition exists. |
| `prefill-fp8-board-crippled-by-absent-tip-kernels-and-deepgemm-footgun` | `HELD` | As in the parent census, absent alternative FP8 packages made explicit stock-backend identity and fail-closed no-fallback evidence mandatory; an E4M3 API call or kernel name was not accepted as native proof. |

## Generalizable instrumentation lesson for manager curation

No tracked recipe draft is legal in this measurement task. The transferable
observation is:

> A launch callback and a module-resource callback can both fire while a
> module decoder is still wrong. Validate the callback payload envelope before
> treating it as `CUpti_ModuleResourceData`, and require a copied-byte count
> plus module hash before spending the sole exact replay. Exact launch
> reachability does not validate module capture.

This run falsifies only the direct-cast decoder used here. It does not prove
the untested `resourceDescriptor` interpretation and does not answer whether
the stock function contains native FP8.

## Provenance and delivery boundary

| Item | Value |
|---|---|
| task base | `c2161360753ae9696fb61c9e37163b26132533f5` |
| worker provenance commit | `064f51e0a6015aafef7d71c4fc8d3c7cfe7fe2cd` |
| base / worker tree | both `9a5e22a002eba3364f794d44649b9f73c6909ac7` |
| tracked diff | zero paths; one empty measurement provenance commit |
| proof JSON SHA-256 | `4371e43bd87fb86aacf785ba2f61e630933b69b25d5d578b743052038b18a2d7` |
| faithful gate log SHA-256 | `b0aba40326b3baa5bdc3d73cc2637c2eb96c5b8456708e0a3dd5979e19ab3c86` |
| negative-control log SHA-256 | `b61af46664723c8cce0e8da6c73459039cd711f372244d17be6e3f0a6b5beb81` |

`RESULT.md`, `evidence/**`, dispatch files, and any later `runs/**` archive
remain uncommitted. No package, image, overlay, site-package, Wall-X checkout,
checkpoint, source file, oracle, gate, benchmark, profiler, control plane,
graph, attention path, runtime variant, or default changed.

TASK-DONE walloss05-thor-phase0-stock-prefix-down-cupti-proof
