---
slug: qwen35-postcombo-systemd-add-rmsnorm-v5
verdict: FAIL
gate: FAIL
default_on: false
win_bar_met: false
strategic_merge: false
regressions: candidate-on B16 graph tokens and state diverged; selector default remains exact A
metric_name: aggregate_decode_tokens_per_s
metric_before: 1118.1653961512732
metric_after: 1240.1829171715037
metric_direction: higher
sla_target: 1.03
metric_level: L2
cell: qwen35-122b-a10b-postcombo-b16-b32-32k-decode
gate_module: omoe.gate_qwen35_moe
precision: fp8
fp8_baseline_attr: checkpoint_native_block_fp8
recipe_outcomes: inference-mode-view-metadata-not-storage-authority=HELD;residual-add-norm-fusion=DID_NOT_HOLD;walloss-b200-pointwise-portfolio=DID_NOT_HOLD;cross-backend-norm-rope-cast-parity=HELD;closure-inventory-reachability-probe=HELD;native-fragment-reachability-gates-fuse=HELD;attn-backend-gputime-under-graph=HELD;fixed-contract-vla-megagraph-ladder=HELD;single-launch-bytes-set-the-bandwidth-roofline=HELD;ceiling-estimates-expire-when-the-tip-moves=HELD;captured-body-hoist-armed-slot-value-keyed=NOT_APPLICABLE
direction_id: postcombo-add-rmsnorm-systemd-receipts-v5
direction_outcome: TESTED_FAIL
direction_reason_code: CORRECTNESS_FAIL
direction_reason: The exact FlashInfer-only 96-seam candidate cleared the paired latency bar but failed the unchanged candidate-on B16 long-graph gate because its unrounded-FP32 normalization changes tokens and recurrent state relative to source A's BF16-rounded seam.
direction_evidence: RESULT.md,runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/paired-ab.json,runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/evidence/candidate-on-gate-failure.json,runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/evidence/candidate-on-gate-diagnosis.md,runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/evidence/receipt-chain-validation.json
summary: FAIL — paired performance improved 1.109123x, but the exact candidate-on gate failed B16 token/state equality; no default flip or retry occurred.
---

# Qwen3.5 122B detached add/RMSNorm product v5

## Outcome

The sole detached product attempt completed and the candidate was fast, but it
is not correct enough to ship. The fixed five-pair product measurement moved
aggregate decode throughput from `1118.1653961512732` to
`1240.1829171715037 tok/s` (`1.10912296288207x`), with both B16 and B32 above
their row bars. The required unchanged candidate-on FP8 gate then failed at
the first B16 long-graph check:

`AssertionError: B16 graph mismatch tokens=False state=False reset=True`

That post-model correctness red is terminal under TASK section 6. There was no
repair, PDL sweep, second implementation, relaunch, or favorable retry. The
source selector remains literal default-OFF, the configured default benchmark
and default gate were not admitted, and no code from this failed direction is
eligible for the campaign integration lane.

## Immutable identity and bootstrap

`runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/evidence/identity-preflight.json`
records `status=PASS` for the complete construction chain:

- dispatch HEAD/tree:
  `3ce5457528358c32bcf16b053bf0faafa6556a24` /
  `e38deeb2fd5eceb5ab01a6016f5f6407078c34c5`;
- accepted source A/tree:
  `77c88f4e7002eb660d2b03e59eedb345eb156a72` /
  `d252d8a5c8c4dae5fd73406cdb634954d26051cd`;
- frozen candidate `2c03a3cd45622f815e3849ec27cb46092f693839`
  has source A as its sole parent and changes exactly the three declared paths;
- its exact blobs are `be50de6d5177fe842aabfdfc33a48a6bbff9d4a1`,
  `fb080f62d7fabe3b52c04f803b6d9abf2a4ea816`, and
  `eb421408de2d34b0eb9e504b2addf098f3497c62`, producing the precomputed
  substrate-plus-candidate tree
  `90307bd49f88154f43c9d653e4b05aa4664f6fd1`;
- canonical recipe authority
  `e722395a19df832b3f985c2ef1bac02080453915` and its index entry matched;
- objective SHA-256 was
  `9abcc544bcad5a343be2f8b4bc61d6eda74c1937f9ff69780d2c6112b6120a67`,
  TASK SHA-256 was
  `c19f021685b671f085febe78e027ac40a9f47404f89800fc44804b1c41880c41`,
  compiled-contract SHA-256 was
  `8224d245e0ffdb3c2f2c1cece21d905f3d1065959d3bbf411faaea0abaf4321f`,
  and intake SHA-256 was
  `b3f5eb1ddfd713ab5087f61fd95526e08f8b1cc4a3cf7d1812ff3ad503093b43`;
- model snapshot, exact interpreter
  `$HOME/.venvs/sglang-qwen35-122b/bin/python`, package versions,
  installed vendor source hashes, v4 archive identities, and all candidate
  bytes matched the manager evidence; and
- `.gpu-lease`, inherited `CUDA_VISIBLE_DEVICES`, and the only selected device
  were literal `2`, UUID
  `sha256:d0a89d1d2fd60765346f5e7292a0e2fed591703fb9ff324ffe7c1b40df95fda7`. Physical GPU3 was never
  queried, enumerated, selected, or used.

The v4 identities revalidated exactly: RESULT
`4ca85aae11fa80276cbf229ac01a0473275fdfd4713b724f31dc970b7c1b06b6`,
public-storage proof
`8a17e13577e3e117122bb408a92a874ad1e4bdd5160ac81037a21c730d419b82`,
inherited-v3 admission
`d145ce8e5daa4181488df24dcbc6bcdd1fdc0743d9f2ac7a6f2845a0ac0b5a8e`,
paired report
`d2599e654058ab9b8afbb2b23165c0a715c8a67248030875a474e1425444b345`,
and runner
`aa9df8e151e46cf691c84ac274049b03175c50f25e83c25dae360c6f0a5c2b62`.

CPU smoke passed before and after the candidate. The warnings-as-errors oracle
guard passed before and after it. The pinned vendor probe passed without a
package mutation. Focused tests passed `4 + 2 skipped` on CPU and all six on
GPU2 in `24.136s`; their scope was alias/binding/capture plumbing, not the
production kernel's end-to-end numerical equivalence. `git diff --check`,
runner syntax, runner import, and the atomic-receipt preflight also passed.

## Inherited headroom, kept separate

The hash-admitted v3 projection is historical headroom evidence, not a v5
sample. It projected `4.780400 ms` combined recovery and `1.125297x` aggregate
throughput from the exact 96 seams. The v4 public-storage proof separately
established that the rank-2 aliases shared the complete public storage under
`torch.inference_mode()`, including pointers, offsets/spans, layout, pre-write
bytes, and mutation visibility. Neither projection nor alias proof can waive
the e2e gate.

## Frozen v5 runner and detached service

The v5 runner began from the archived v4 runner byte authority. Only the
permitted v5 identity/output substitutions and atomic receipt writer/calls were
added; product/report logic and schema
`omoe.qwen35.add_rmsnorm.paired_ab.v4` stayed unchanged. The frozen identities
are:

- v5 runner SHA-256:
  `59d75a857bdcdd01c67926550e22cb462803ccc8c323b39bccb43ba45cce0422`;
- v4-to-v5 diff SHA-256:
  `4676678e6cd3a70418ea89b87ab79d66750b15f671b7fc310c39c25f5f0f4e51`;
- final paired report SHA-256:
  `c372b2d89830e5780a04384535f49f8fcf38c301dcc799dc86526bcbeb3cfd6c`.

The sole product launch was the following direct-Python user service (line
breaks are presentation only):

```text
systemd-run --user --unit=ane-qwen35-postcombo-systemd-add-rmsnorm-v5.service
  --property=Type=exec --property=RemainAfterExit=yes
  --property=Restart=no --property=RuntimeMaxSec=infinity
  --property=StandardOutput=journal --property=StandardError=journal
  --working-directory=$HOME/ane-qwen35-postcombo-systemd-add-rmsnorm-v5
  --setenv=CUDA_VISIBLE_DEVICES=2 --setenv=ANE_CAMPAIGN_GPUS=2
  --setenv=ANE_MODEL_DIR=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9
  --setenv=TMPDIR=$HOME/ane-data/tmp
  --setenv=ANE_SYSTEMD_UNIT=ane-qwen35-postcombo-systemd-add-rmsnorm-v5.service
  $HOME/.venvs/sglang-qwen35-122b/bin/python
  $HOME/ane-qwen35-postcombo-systemd-add-rmsnorm-v5/runs/qwen35-postcombo-systemd-add-rmsnorm-v5/evidence/run_paired_ab.py
```

Python was the tracked `MainPID=358987`, with invocation
`40aff9d976424af4a34b06a35be8e52f`. It loaded all 74,763 tensors once
(`115.210 GiB`) and exited 0. Before stopping or resetting anything, the unit
was frozen as `ActiveState=active`, `SubState=exited`, `Result=success`,
`ExecMainCode=1` (exited), `ExecMainStatus=0`, `MainPID=0`; the retained unit
remained loaded because `RemainAfterExit=yes`. Full journal SHA-256 is
`a646e2fcd01c1cbc4d5fb6de8762a617a89093c99c00eedf51f7ce5d046842da`.
The final product GPU2 inventory was `0 MiB` with no compute application.

The user manager remained `State=active` with `Linger=no`, its user bus and
private systemd socket present, and the campaign loop, supervisor, and manager
tmux scopes all `ActiveState=active`, `SubState=running`. This proves the
product did not depend on the worker TUI remaining attached.

Exactly 77 same-directory-fsync/replace/directory-fsync receipts form one
contiguous monotonic chain. The first receipt SHA-256 is
`36a74bb33bbd5baa8b5ac491524cf0f3c178ee56cd7f9f68d9f8bc8555586895`;
the terminal receipt SHA-256 is
`311538da181287b3b4faa1a5237578fac031ed3cee9cc7e375ab918bb1b156c8`.
`receipt-chain-validation.json` reports every invariant true: raw hash links,
identity, phase/coordinate inventory, one product model load, no exception
receipt, paired report PASS, final inventory PASS, and terminal PASS.

## Product capture and sample evidence

For each batch, A and B came from the same post-32K snapshot and were captured
separately. Selector A was literal `0`, selector B literal `1`, and replay ran
with environment selector `0`, proving the graph owned the baked arm rather
than re-entering Python dispatch.

For both B16 and B32, A recorded zero fused calls in warm and capture. B
recorded exactly `12,288` calls in each phase (`128 steps * 96 seams`), with
the exact per-phase partition `_gdn=4,608`, `_full_attention=1,536`, and
`_moe=6,144`. Every forward had 96 calls, all public-storage pointer/layout
ledgers were complete, capture Python was not re-entered, allocation stayed
stable during replay, and reference/negative-control/layer-logit paths recorded
zero fused calls.

All synchronized CUDA totals below are retained in the fixed
`AB, BA, AB, BA, AB` pair order; each value covers 128 graph steps. No sample
was redrawn, omitted, or selected:

| Batch | Sequence | Arm/repeat | CUDA total ms |
| --- | ---: | --- | ---: |
| B16 | 0 | A/0 | 2467.527343750000 |
| B16 | 1 | B/0 | 2180.292480468750 |
| B16 | 2 | B/1 | 2180.434814453125 |
| B16 | 3 | A/1 | 2467.599365234375 |
| B16 | 4 | A/2 | 2467.302734375000 |
| B16 | 5 | B/2 | 2180.330566406250 |
| B16 | 6 | B/3 | 2180.414306640625 |
| B16 | 7 | A/3 | 2467.529785156250 |
| B16 | 8 | A/4 | 2467.323242187500 |
| B16 | 9 | B/4 | 2180.470458984375 |
| B32 | 0 | A/0 | 3027.319091796875 |
| B32 | 1 | B/0 | 2773.624511718750 |
| B32 | 2 | B/1 | 2773.693603515625 |
| B32 | 3 | A/1 | 3027.151123046875 |
| B32 | 4 | A/2 | 3027.341308593750 |
| B32 | 5 | B/2 | 2773.816650390625 |
| B32 | 6 | B/3 | 2773.665771484375 |
| B32 | 7 | A/3 | 3027.187500000000 |
| B32 | 8 | A/4 | 3026.976318359375 |
| B32 | 9 | B/4 | 2775.491943359375 |

The registered medians and ratios were:

| Metric | A | B | B/A | Required | Result |
| --- | ---: | ---: | ---: | ---: | --- |
| B16 decode tok/s | 829.9806708069028 | 939.2710338409785 | 1.1316782027319072 | A >= 813.497444; ratio >= 0.98 | PASS |
| B32 decode tok/s | 1353.0711262516775 | 1476.7312419830246 | 1.0913921769019745 | A >= 1326.447775; ratio >= 0.98 | PASS |
| Aggregate decode tok/s | 1118.1653961512732 | 1240.1829171715037 | 1.1091229628820700 | A >= 1084.868486; ratio >= 1.03 | PASS |

The aggregate uses the registered formula
`48000 / (B16_median_ms_per_step + B32_median_ms_per_step)`. GPU2 inventory
immediately before and after every timed block contained only product PID
358987; the paired report records no foreign application.

## Candidate-on gate and correctness falsifier

Only after the green paired product, while the source default was still OFF,
the exact candidate-on command ran under the pinned interpreter and GPU2:

```text
ANE_QWEN35_ADD_RMSNORM=1
ANE_MODEL_DIR=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-122B-A10B-FP8/snapshots/a099dee70ccfcd8d5dda56aaa0b60cb8ecadabc9
ANE_PREFILL_GEMM=fp8
TMPDIR=$HOME/ane-data/tmp
CUDA_VISIBLE_DEVICES=2
$HOME/.venvs/sglang-qwen35-122b/bin/python
  -m omoe.gate_qwen35_moe
  --fp8-baseline-attr=checkpoint_native_block_fp8
```

It exited 1. The gate artifact
`runs/qwen35-122b-a10b-fp8-b200-native-bringup/gate.json` has SHA-256
`2f91d7340758054f2a0151fa10df9da23c79c26aeac1450f599f4aa0f43ae4f9`
and records an empty pre-allocation compute-app inventory, holder PID 439437,
the exact GPU UUID, capacity PASS, fixture completion, and the B16 assertion.
B32 long-graph, teacher-forced agreement, Paris, and negative control were not
reached after the first red stage.

The paired A B16 token/state hashes
`d99b02f9a1f5877a21bba8e0345e0e82ff3bcd03185df89d8902a5d6edf60439` /
`342f769369fad27b183f3a44f948c8f7d65d3bc3082e0a6c55430c33708eea4a`
exactly match the archived green selector-off gate. Candidate B instead had
token/state hashes
`77f392656872bf642303cac5f48153ec0525f878df63c192ae402a06ed608983` /
`6659c9ccc06d1e137d12e9e86241cf44c3a80e01356b235b3e9c74bfa18d7229`.
B16 step 0 was 16/16 equal; the first direct flips were step 1 row 1
`27 -> 1` and row 9 `197 -> 220`. The later free-running cascade is not a
teacher-forced score, but it confirms this is deterministic candidate drift,
not a reset failure.

The mechanism is source-level. Source A stores the residual add in BF16 before
RMSNorm. FlashInfer 0.6.14 stores that same BF16 residual but computes RMSNorm
from its unrounded FP32 add intermediate. The admitted v3 exact-weight probe
had already measured byte-exact residuals alongside 1,069,846/4,718,592 B16
normalized-output differences (maximum two BF16 ULP) and
2,136,555/9,437,184 B32 differences (maximum one ULP), and explicitly left the
full gate authoritative. Repeating this drift across 96 seams changes KV/GDN
state and then argmax tokens; snapshot restoration is orthogonal and remained
exact. The focused spy rounded before normalization, so it proved the binding
contract but did not reproduce the installed kernel's arithmetic.

Because the candidate-on gate was red, the prerequisite for flipping the
default was never met. `ANE_QWEN35_ADD_RMSNORM=0` remains the unchanged default
path by construction; no default benchmark, no default gate, and no separate
rollback qualification were run or claimed. This is `FAIL`, not `ENABLE`.

## Recipe outcomes

- `inference-mode-view-metadata-not-storage-authority=HELD`: public
  pointer/storage/offset/span/bytes and shared mutation—not private view flags—
  admitted the aliases under inference mode.
- `residual-add-norm-fusion=DID_NOT_HOLD`: the launch-saving fusion was fast,
  but its installed arithmetic failed the complete correctness contract.
- `walloss-b200-pointwise-portfolio=DID_NOT_HOLD`: its explicit precondition to
  preserve the BF16-rounded residual seam was violated by the public kernel.
- `cross-backend-norm-rope-cast-parity=HELD`: its warning that cast placement
  can flip a held-out model boundary predicted the gate falsifier.
- `closure-inventory-reachability-probe=HELD` and
  `native-fragment-reachability-gates-fuse=HELD`: exact capture-time calls, not
  selector state, proved all 96 seams reached the measured graph.
- `attn-backend-gputime-under-graph=HELD`: synchronized CUDA events inside the
  captured production path, not eager wall timing, established the speedup.
- `fixed-contract-vla-megagraph-ladder=HELD`: stable graph ownership and paired
  product evidence were established before the unchanged e2e gate stopped the
  direction.
- `single-launch-bytes-set-the-bandwidth-roofline=HELD`: the fresh local
  projection was kept as admission evidence and then tested against the actual
  paired product rather than being promoted as a result.
- `ceiling-estimates-expire-when-the-tip-moves=HELD`: source A, model, vendor,
  recipe, and candidate identities were freshly rebound before measurement.
- `captured-body-hoist-armed-slot-value-keyed=NOT_APPLICABLE`: this candidate
  neither hoisted a value nor introduced an armed fixed-address slot.

The correctness mechanism is already covered by the existing cross-backend
cast-parity and pointwise-portfolio recipes. The frozen three-path task scope
does not permit a recipe transfer edit, so the archive records the deciding
evidence for manager curation rather than adding a duplicate recipe.

## Direction conclusion

This exact FlashInfer-only implementation is tested and failed. Its
`1.109123x` product speedup does not survive the sacred acceptance boundary,
because normalization before versus after the BF16 rounding seam changes
model state and tokens. All artifacts are below 50 MiB, so no evidence was
externalized. No next direction is nominated by this worker.

TASK-DONE qwen35-postcombo-systemd-add-rmsnorm-v5
