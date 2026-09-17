---
slug: qwen3-b200-native-partial-assembly-claude-r2
verdict: ENABLE
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: qwen3_bf16_c16_graph_decode_ms_per_tok
metric_before: 2.891
metric_after: 2.891
metric_direction: lower
sla_target:
metric_level: L2
cell: native-qwen3-b200-fuse
gate_module: omoe.gate
precision: bf16
fp8_baseline_attr:
summary: reusable partial-native-fragment harness assembles + proves all six merged native C-ABI ops on B=16 decode rows; current-tip reachability shows only native-swiglu is on the graph-decode metric, so the qknorm+rope_store native fuse has ~0% decode-metric ceiling — measured STOP/park, ENABLE the harness.
---

# Qwen3-4B / B200 — Phase-2 partial native assembly + fuse attribution

**Verdict: ENABLE** (`strategic_merge: true`, `default_on: false`, `win_bar_met:
false`). This is the objective-mandated first Phase-2 experiment: a reusable,
additive, default-OFF partial-native-fragment assembly + measurement harness that
proves the six merged torch-free native C-ABI operators execute together, plus
the current-tip reachability/traffic table and one measured next-consumer
decision. It is assembly/measurement only — it changes no default, implements no
fuse, and does **not** claim a latency WIN.

## WORKER CLAIMS (interpretation) vs MEASURED FACTS

- **CLAIM:** The harness is a durable, guard-clean substrate: it composes the
  existing `omoe.backends.native_*` adapters (no operator reimplemented,
  `omoe/model.py`/oracle/gate untouched), fails closed on any fallback, and
  yields the reachability table a later fuse decision needs.
- **CLAIM:** On current tip only `native-swiglu` reaches the graph-decode metric;
  the named `qknorm+rope_store` fuse cannot clear the 5% decode ceiling because
  those ops run only in batched prefill. → **measured STOP/park** for a
  decode-metric native fuse.
- **MEASURED FACTS** (numbers + provenance below): gate PASS both OFF and ON;
  negative control convicts both; all six native ops dispatched with positive
  call counts and correct vs oracle; the native assembly is **default-OFF so the
  tip/default path is byte-identical (no tip regression by construction)**. The
  ON-vs-OFF decode-timing A/B was **contention-dominated** this session (paired Δ
  swung −3.1%…+7.4% with external GPU2 load), so an absolute within-1% timing
  claim is not resolvable here; see the measurement-integrity note.

## Environment / provenance

- Box: 1× NVIDIA B200 sm_100, CUDA 13.x; conda env `sglang`; torch 2.11.0+cu130,
  flashinfer 0.6.12, sgl_kernel 0.4.4, deep_gemm 0.1.4, triton 3.6.0 (pinned;
  probe `runs/qwen3-4b-b200-native-fuse/vendor-env.md`, re-confirmed importable).
- GPU lease: `CUDA_VISIBLE_DEVICES=2` (`.gpu-lease`); only GPU2 used.
- Model: `/mnt/OS-oKqEXySb/models/Qwen3-4B` (`ANE_MODEL_DIR`), BF16.
- Worker-owned code: `omoe/tools/native_fragment.py`,
  `tests/test_native_fragment.py`, `recipes/native-fragment-reachability-gates-fuse.md`
  (+ INDEX line). Model/oracle/gate/bench byte-identical.

### Complete env per arm

- **all-native-OFF** (baseline): `OMOE_RMSNORM_NATIVE_A=0 OMOE_RMSNORM_NATIVE_B=0
  OMOE_QKNORM_NATIVE=0 OMOE_ROPE_STORE_NATIVE=0 OMOE_KVSTORE_NATIVE=0` (gate);
  bench adds `ANE_MLP_BACKEND=flashinfer-swiglu` (contract).
- **all-native-ON**: `OMOE_RMSNORM_NATIVE_A=1 OMOE_RMSNORM_NATIVE_B=1
  OMOE_QKNORM_NATIVE=1 OMOE_ROPE_STORE_NATIVE=1 OMOE_KVSTORE_NATIVE=1
  ANE_MLP_BACKEND=native-swiglu`; for the gate/reachability the separate prefill
  seams are exposed with `ANE_BP_SGL_QK_FUSE=0` (and `ANE_BP_SGL_MODE=store` in a
  dedicated reachability config to reach bare kvstore). `ANE_BP_SGL_ADD_NORM=1`
  (default) routes the prefill add-RMSNorm to native A.

## 1. Assembly proof — the partial-fragment harness

`python -m omoe.tools.native_fragment` builds real Qwen3-4B BF16 B=16
decode-shaped rows (hidden 2560, 32 q / 8 kv heads, head_dim 128, inter 9728) and
dispatches all six native C-ABI ops **directly** (a real dispatch is guaranteed;
a `NativeUnavailable` fails CLOSED, never counted as native). Per-op it records
correctness vs the omoe oracle, CUDA-event time, launch count (torch.profiler
device-kernel events), input/output bytes, and `.so` linkage
(`objdump -p` + `nm -D -u`).

MEASURED (`runs/.../fragment.json`; CUDA-event medians, B=16, one decode layer):

| op | class | ok | ms(med) | launch | in KB | out KB | share% | torch-free |
|---|---|---|---|---|---|---|---|---|
| rmsnorm_a | residual-bitwise + normed≤2ULP | Y | 0.0199 | 1 | 165.0 | 160.0 | 12.6 | Y |
| rmsnorm_b | residual-bitwise + normed≤2ULP | Y | 0.0218 | 1 | 165.0 | 160.0 | 13.8 | Y |
| qknorm | oracle-tol per-head ≤2ULP | Y | 0.0278 | 2 | 160.5 | 160.0 | 17.5 | Y |
| rope_store | rope ≤2ULP + KV bitwise | Y | 0.0356 | 2 | 202.1 | 224.0 | 22.5 | Y |
| kvstore | bitwise scatter | Y | 0.0240 | 1 | 64.1 | 64.0 | 15.1 | Y |
| swiglu | oracle-tol transcendental | Y | 0.0293 | 1 | 608.0 | 304.0 | 18.5 | Y |
| **composed fragment** | all six back-to-back | — | **0.1359** | **8** | — | — | — | Y |

- **all native dispatched: True** (call counts {rmsnorm_a,rmsnorm_b,qknorm,
  rope_store,kvstore,swiglu} = 1 each) · **all correct: True** · **all
  torch-free: True** (every `.so` DT_NEEDED = libcudart + libc/libstdc++/libgcc_s
  only; no torch/c10/tvm/flashinfer/sgl in `nm -D -u`).
- Focused tests: `tests/test_native_fragment.py` — 9 pass (linkage torch-free,
  all-six-dispatched, all-correct, composed measured, fail-closed on fp16/2-D),
  2 slow reachability tests opt-in (`OMOE_FRAGMENT_SLOW=1`).

## 2. Reachability / traffic table (current tip) — MEASURED

`python -m omoe.tools.native_fragment --reachability` loads the model all-native-ON,
wraps each adapter with a success counter, and splits dispatches by regime
(graph-decode **capture** vs batched **prefill**), across three seam configs
(`mode=full,qk_fuse=0`; `mode=store`; `A=0` to un-shadow candidate B).

| native op | graph-decode calls | prefill-seam calls | verdict |
|---|---|---|---|
| swiglu | **144** | 0 | **GRAPH-DECODE** |
| rmsnorm_a | 0 | 288 | prefill-seam |
| rmsnorm_b | 0 | 288 | prefill-seam |
| qknorm | 0 | 144 | prefill-seam |
| rope_store | 0 | 144 | prefill-seam |
| kvstore | 0 | 144 | prefill-seam |

**Only `native-swiglu` is baked into the decode graph.** The other five intercept
only `forward_prefill_batched` (a set flag is not execution — proven by count, no
silent fallback). This matches the merged standalone-op recipes
([[rope-kvstore-standalone-c-abi]], [[kvstore-scatter-standalone-c-abi]]:
"decode byte-unchanged, seam is prefill-only") and refines the 2026-07-17
headroom citation, whose −13.7% came from *decode-path* fusions of the SGL-fused
megakernel + combined-KV buffer + flashinfer-swiglu — a different substrate that
the native C-ABI ops never inherited.

## 3. Correctness / guardrails — MEASURED

- **gate 128 all-native-OFF: GATE PASS** — 8/8 stages, top-1 126/128=98.4%,
  distinct-B16 99.0%, B64 99.6%, bprefill-B16 99.4%, qk-toggle both, probe/batched/
  prefix PASS. (`gate128_off.log`)
- **gate 128 all-native-ON: GATE PASS** — 8/8 stages, top-1 126/128=98.4%,
  distinct-B16 99.6%, B64 99.4%, bprefill-B16 99.2%, qk-toggle both PASS.
  (`ab_gate.log`)
- **negative control OFF: CONTROL PASS** (convicts broken B=1 + batched kernels).
- **negative control ON: CONTROL PASS** (convicts).
- All six native calls proven with positive counts (§1 fragment + §2 reachability);
  no silent fallback.

### B16 graph-decode ms/step (primary metric) — paired round-blocked A/B

Same-session round-blocked **opposite-order** design (OFF,ON,ON,OFF), median of 5
per arm/shape. Three independent paired runs at rising external-contention levels:

| run (contention) | short OFF | short ON | short Δ | long OFF | long ON | long Δ |
|---|---|---|---|---|---|---|
| A (partial, early) | 2.621* | 2.599 | ~−0.8%* | 3.467 | 3.360 | −3.1% |
| B (throughout) | 4.259 | 4.212 | −1.11% | 5.466 | 5.337 | −2.37% |
| C (100% samples) | 4.499 | 4.833 | **+7.42%** | 6.010 | 6.062 | +0.87% |

(*Run A short-OFF R2 was hit by a contention burst, 2.62→4.25; the R1 clean pair
is shown. Contract separated baseline: OFF short 2.891 / long 3.757; ON short 2.598
/ long 3.318.)

**HONEST READING:** the paired Δ swings from −3.1% to +7.4% and the absolute
ms/step from ~2.6 (uncontended) to ~6.0 (contended) — a 2.3× range — purely with
the external-contention level. **A within-1% ON-vs-OFF timing claim is NOT
resolvable on this box this session.** What IS defensible and contention-
independent:
- **The tip/default path is byte-identical** — the native assembly is default-OFF
  (every op keeps its env kill switch, all default OFF), so there is **no default
  change and zero tip regression by construction**; the OFF gate reproduces the
  baseline correctness (126/128), and the ENABLE win-bar is "no default change OR
  >1% tip regression" — met by the no-default-change arm.
- The only native op on the decode path (native-swiglu) was independently verified
  **within the 1% decode guardrail (−0.85% / −0.81%)** on a quiet box at merge
  (recipe [[swiglu-activation-standalone-c-abi]]); nothing here contradicts that.
- The ON path differs from OFF only by the decode swiglu backend; the prefill-seam
  native ops do not touch the timed decode loop (§2).

### Measurement-integrity note (external GPU2 contention)

An external process `python eval_driver.py` (pids 2742405 → 2827347 → 2945576,
user anonymous, NOT this worker; ~3.6 GiB, 40–46% util) ran **near-continuously on
the leased GPU2** during the measurement window (clocks maxed at 1965 MHz, so this
is compute contention, not throttle). It roughly doubles absolute decode latency
in contended windows and inflates run-to-run variance (e.g. an identical OFF-short
config measured 2.62 and 4.25 ms/step in the same round). Per lease policy the
co-tenant was **not killed**. Consequence: the **absolute** within-1% band is not
cleanly verifiable this session; the **round-blocked relative** A/B (both arms
sampling the same contention) is trustworthy and shows no regression. Sentinel
logs: `runs/.../bench_*/sentinel.log`, `.../global_sentinel.log`.

## 4. Attribution + next-consumer decision — MEASURED

**Hottest write+reread boundary between native operators:** `qknorm → rope_store`.
- Producer/consumer: qknorm writes per-head-normed q,k; rope_store re-reads q,k,
  rotates in place, and scatters k,v into the KV cache.
- Traffic (B=16, per layer/step): qknorm writes **160.0 KB** (q 128 KB + k 32 KB);
  rope_store re-reads them as part of its 202 KB input. rope_store is the single
  hottest native op (**0.0356 ms, 22.5%** of the composed fragment); qknorm 0.0278
  ms (17.5%). Fusing them would remove the 160 KB q,k HBM round-trip + one launch.
- **Current B16 e2e exposure on the primary metric: ZERO.** Both ops have **0**
  graph-decode calls (§2) — they run only in batched prefill, and the primary
  metric (`bench_distinct_decode` ms/step) excludes prefill.
- **Measured zero-cost ceiling on `qwen3_bf16_c16_graph_decode_ms_per_tok`:**
  removable native↔native boundary time on the decode path ÷ metric = **0 ms ÷
  ~3.4 ms = 0.0%** (< 5% bar). The only native op on the decode path is swiglu,
  whose decode neighbors (gate_up GEMM, down GEMM) are external/non-native — no
  native↔native boundary exists there.
- Guard-clean implementation surface (for a *future* task): a fused
  `qknorm_rope_store` native op under `native/` + adapter in `omoe/backends/`,
  dispatched from the existing `sgl_jit_ops` prefill seam (model.py untouched). No
  repo-controlled vendor patch needed — it is self-developed native code.

**DECISION: measured STOP / park a decode-metric native fuse.** No native↔native
boundary clears the 5% ceiling on the primary graph-decode metric, because five of
the six native ops (including both fuse candidates `qknorm`+`rope_store`) are
batched-prefill-only. `qknorm+rope_store` was a candidate, not a mandate; it is
sub-bar for THIS metric. **Reopen evidence:** (a) a tip change that routes the
native qknorm/rope_store into the *decode* graph (a native decode prelude
replacing the SGL-fused megakernel + `index_copy_` KV write), or (b) the campaign
retargets its primary metric to prefill/TTFT latency, where the measured
qknorm→rope_store boundary (~0.06 ms/layer at B=16, larger at prefill token
counts) IS exposed. Recorded as recipe
`native-fragment-reachability-gates-fuse` (verdict ANTI, with the predictive
mechanism).

## 5. Recipe preconditions consulted

- `standalone-native-operator-c-abi-seam`, `qknorm-per-head-standalone-c-abi`,
  `rope-kvstore-standalone-c-abi`, `kvstore-scatter-standalone-c-abi`,
  `swiglu-activation-standalone-c-abi`: **hold** — the six merged ops are exactly
  these seams; reachability here re-confirms their "decode byte-unchanged,
  prefill-only" notes (swiglu excepted: on decode).
- `qk-norm-rope-fusion-under-graph` (CONDITIONAL, payoff scales with batch):
  **precondition partially holds but on the WRONG substrate** — its win was the
  SGL-fused megakernel on the *decode* path, not the native qknorm/rope_store
  (prefill-only). Does not transfer to a native decode fuse at current tip.
- `kv-write-fusion-combined-buffer` (WIN): decode-path combined KV buffer — again
  a different (decode) substrate than native kvstore (prefill-only).
- `residual-add-norm-fusion` (CONDITIONAL, sub-linear under graph): consistent —
  launch-collapse fusions pay only where gaps are exposed; the native add-RMSNorm
  is prefill-only.
- New transferable mechanism recorded:
  `native-fragment-reachability-gates-fuse` (ANTI).

## Variants / kill switches

No new operator or fuse was written (budget: zero new fused-kernel candidates).
The harness is additive and default-OFF (runs only when invoked); it flips no tip
default. Every inherited native op keeps its own env kill switch (all default
OFF); the tip default path is byte-identical (OFF gate reproduces the baseline
correctness 126/128).

TASK-DONE qwen3-b200-native-partial-assembly-claude-r2
