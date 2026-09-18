---
slug: mlx-command-buffer-max-policy
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: TTFT +11.436%; request e2e +10.093%
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 8.375926677153195
metric_after: 8.742152066925044
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;compile-fusion-of-parity-mandated-seams=HELD
summary: The fixed 4096-op/512-MB policy cut 21 command buffers to one at unchanged graph and 1,046 dispatches, but the direct product ratio was 1.043724 with five adverse blocks and protected regressions.
---

# MLX maximal command-buffer policy

## Verdict

**STOP — `STOP_PRODUCT`.** The sole authorized candidate,
`MLX_MAX_OPS_PER_BUFFER=4096` plus `MLX_MAX_MB_PER_BUFFER=512`, passed the
unchanged positive gate and exact negative control. It also passed the frozen
mechanism discriminator: both arms issued exactly 1,046 dispatches with
identical kernel and dispatch-sequence hashes, while the candidate reduced
actual command buffers from 21 to one.

The single formal process-isolated product draw nevertheless measured:

- accepted `8.3759266772 ms/token`;
- candidate `8.7421520669 ms/token`;
- candidate/accepted `1.0437235668`, a **4.372357% regression**;
- only one of six block effects negative;
- block-ratio population CV `0.0400649461` (`4.006495%`);
- TTFT ratio `1.1143601576` (`+11.436016%`);
- request-e2e ratio `1.1009327066` (`+10.093271%`).

Every frozen product condition missed. Both `max-ops-100` and
`max-ops-4096-mb-512` remain REJECTED/default-OFF,
`DEFAULT_MLX_COMMAND_BUFFER_POLICY` remains `mlx-default`, and no graduation,
confirmation draw, or progress benchmark was legal. There were no v2 contract
warnings or ambiguous fields.

## Five-step decision record

### 1. MEMORY

The required sources were read before editing: `PHILOSOPHY.md`, `AGENTS.md`,
`.task-contract.json`, `TASK.md`, `recipes/INDEX.md`, both declared recipes,
`EXPERIENCE.md`, BACKLOG `M4CBX`, CAMPAIGNS Cell 14, the campaign objective and
PLAN, `runs/mlx-command-buffer-aggregation/RESULT.md`, and
`runs/mlx-device-quant-role-attribution/RESULT.md`.

- `weight-only-w8-scoped-by-m-metal=HELD`: the accepted product still matches
  the recipe's B=1, M=1, weight-bandwidth-sensitive regime. Its proven
  W8-at-M=1/BF16-at-M>1 implementation and tied W8 output head were preserved
  unchanged. The gate remained 127/128 main and 64/64 B4.
- `compile-fusion-of-parity-mandated-seams=HELD`: the recipe says launch and
  scheduling cuts realize sub-linearly and must be judged e2e. Here the
  structural cut was maximal—21 command buffers to one, with a diagnostic
  device-counter reduction—yet the serial product became slower. Eliminating
  boundaries removed useful overlap rather than product wall.

No new recipe was drafted. This run strongly re-verifies the existing
sub-linearity/overlap warning; it does not establish a distinct transferable
technique.

### 2. EVIDENCE

`.agents/skills/omoe-profiling/SKILL.md` was read in full before coding. CUDA
`nsys`, `ncu`, and the generic CUDA vendor probe are inapplicable to this
Apple MLX/Metal task and were not run.

The inherited actual-product profile named the scheduling bottleneck and
headroom:

- shipping decode: 1,046 dispatches in 21 command buffers;
- the fixed 100-op policy: 12 command buffers and
  `10.4190116457 -> 10.0756051536 ms/token` (`-3.295960%`);
- measured recovery per removed boundary: `38.156 us`;
- projected 4096/512 recovery at two to three buffers:
  `0.687–0.725 ms/token`, or `6.59–6.96%`.

The task-local mechanism then measured the exact candidate at one command
buffer, not merely the projected two to three. Its counter duration changed
`10.373501 -> 7.538875 ms`, but counter/device time was diagnostic only. The
direct product A/B below remained the acceptance authority.

### 3. HYPOTHESIS

Falsifiable claim: applying the historically fixed 4096-op/512-MB policy
before MLX device construction would preserve the complete 1,046-dispatch
product graph, reach at most three actual command buffers, and recover at
least 5% same-session post-first latency without TTFT or request-e2e
regression.

A mechanism count above three, any graph/dispatch drift, B/A above `0.950`,
any non-negative block, CV above 3%, or either protected ratio above `1.03`
would falsify the claim.

### 4. TRY

Reuse commit `216136f48e0320b571f139f76aa61f60295599b2` was cherry-picked
verbatim as worker commit `c8bf800`. It supplied the fail-closed process-start
bootstrap, clean long-lived child runner, archived interposer, evidence
schema, and tests.

Worker commit `6ed841d` then made only the frozen adaptation:

- retained named `mlx-default` and rejected/default-OFF `max-ops-100`,
  including the latter's measured VERDICT;
- added named/default-OFF `max-ops-4096-mb-512` with exact values
  `4096` and `512`;
- preserved bootstrap-before-MLX, explicit `mlx-default` kill switch,
  unknown/conflict/already-imported/already-initialized failures;
- adapted clean-child selection and reporting for the third policy;
- strengthened the mechanism authority to require at most three buffers and
  exact normalized kernel/dispatch-sequence equality;
- retained two clean long-lived children, one model load per child, serial
  request/acknowledgement IPC, exact warmup/block schedule, complete raw
  retention, and no retry;
- updated focused tests without changing the oracle, gate, harness, fixtures,
  existing benchmark/profiler, model graph, arithmetic, shared packages, or
  model snapshot.

### 5. JUDGE

The mechanism claim held more strongly than projected, but every e2e product
bar failed. `max-ops-4096-mb-512` is therefore
**REJECTED/default-OFF**, not WIN, ENABLE, or MERGED-PARTIAL.

The evidence indicates that collapsing all work into one command buffer
reduces isolated device duration while suppressing CPU/Metal overlap and
increasing product latency, TTFT, request wall, variance, and peak memory.
Reopen requires a separately owner-authorized runtime or hardware change that
alters this overlap mechanism. Repeating this draw, tuning a second threshold,
or trying an intermediate/MB-only policy is not reopening evidence.

## Target and immutable environment

- Model: `Qwen/Qwen3-0.6B`, revision
  `c1899de289a04d12100db370d81485cdf75e47ca`.
- Workload: B=1 greedy `/no_think`, prompt 512, output 128, max context 2048,
  BF16 oracle, accepted native
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead`.
- Hardware: Apple M1 Pro, `applegpu_g13s`, 14-core GPU, 16 GiB unified memory,
  Metal 4; MLX reported 17,179,869,184 bytes and recommended working set
  12,713,115,648 bytes.
- OS/platform: macOS 26.0, arm64.
- Python: 3.11.2 at
  `$HOME/Documents/Infinity/Agent4Kernel/SoundMind/.venv/bin/python`.
- Packages: MLX 0.31.2, mlx-lm 0.31.3, torch 2.12.1, transformers 5.12.1,
  tokenizers 0.22.2, safetensors 0.8.0, huggingface-hub 1.20.1.
- Lease: `CUDA_VISIBLE_DEVICES=0`, exactly as `.gpu-lease`.
- Runtime: `TMPDIR=/tmp/ane-cbx-runtime`;
  `ANE_MODEL_DIR=$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`.
- Model manifest: seven files, 1,519,182,365 bytes,
  SHA-256 `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
  311 BF16 tensors / 751,632,384 elements.
- Base source: `d93c1a556d7ee96f5773c0ce7d0a0ddb43eebbbe`.
- Every model/Metal command held `/tmp/ane-m1pro-metal.lock`.
- The shared venv, site-packages, MLX wheel, mlx-lm package, model snapshot,
  oracle, gate, harness, fixtures, and existing benchmarks/profilers were not
  mutated. No package was installed, removed, or upgraded.

## Pre-edit accepted evidence and configured gates

With both MLX scheduling variables absent, the pre-edit accepted product
baseline recorded:

- raw post-first:
  `[8.7959603071, 9.1981955354, 8.9345019685, 9.3742588583, 8.7878038032] ms/token`;
- median post-first `8.9345019685 ms/token`;
- median TTFT `248.3749159983 ms`;
- median request e2e `1384.1088330009 ms`;
- peak memory `2,457,327,324 bytes`.

| Check | Accepted default | 4096/512 candidate |
|---|---:|---:|
| Main teacher-forced | 127/128 | 127/128 |
| Sequential B4 | 64/64 | 64/64 |
| Split prefill | 2/2 | 2/2 |
| Paris | PASS | PASS |
| Gate timing median ms/token | 11.173118 | 18.777429 |
| Gate timing samples ms/token | 11.173118, 11.123142, 11.406733, 11.166824, 32.853272 | 20.738160, 17.984585, 18.777429, 17.916234, 19.202292 |
| Gate peak bytes | 2,457,325,436 | 3,382,918,568 |
| Negative main | 0/128 | 0/128 |
| Negative B4 | 0/64 | 0/64 |
| Authority | GATE PASS / CONTROL PASS | GATE PASS / CONTROL PASS |

The candidate manifest recorded
`name=max-ops-4096-mb-512`, `max_ops_per_buffer="4096"`,
`max_mb_per_buffer="512"`, selection source `exact-ambient-candidate`, and
source default `mlx-default` before MLX device construction.

## Mechanism diagnostic

Both clean mechanism workers loaded one model, ran two full warmups, traced
decode token 126, exited 0 with empty stderr, and reported 66 pipelines,
stage-boundary timestamps, no fatal/initialization error, and no
dispatch-boundary support.

| Arm | Policy | Dispatches | Command buffers | Counter ms | Independent CB GPU ms | Instrumented wall ms |
|---|---|---:|---:|---:|---:|---:|
| A | shipping unset | 1,046 | 21 | 10.373501 | 10.373541667 | 19.668375 |
| B | 4096 ops / 512 MB | 1,046 | 1 | 7.538875 | 7.538874997 | 15.784875 |

Complete command-buffer schedules, in creation order:

- A:
  `51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 52, 51, 51, 51, 51, 25`;
- B: `1046`.

Graph checks:

- normalized kernel-sequence SHA-256, A/B:
  `a998d05b78165f415568ab17040f6f0b86286858d797de5cae89c0ffe0c54542`;
- normalized dispatch-sequence SHA-256, A/B:
  `01eafcde6d25b927144196640d31aca86efdd7c2c8eb1980b64851f6eeed956d`;
- accepted dispatch count exactly 1,046: PASS;
- candidate dispatch count exactly 1,046: PASS;
- candidate command buffers at most three: PASS (`1`);
- kernel sequence unchanged: PASS;
- dispatch sequence, grid, threadgroup, and dispatch kind unchanged: PASS.

The interposer source is byte-for-byte from the archived implementation:
SHA-256 `b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081`.
Apple clang 16.0.0 produced a 123,656-byte dylib with SHA-256
`e14a28113bbf38a2f7797fde80df889ecbbf3ac16898c6e08a2a206706eecbfc`.
Mechanism provenance SHA-256:
`f1ade00ce5a9b1cd7fa69a0f53ea5aa9b228cb58271b659cdd092be35444d259`.

All 22 raw encoder/command-buffer records, kernel sequences, grids,
threadgroups, timestamps, process/policy provenance, child stdout/stderr, and
exit statuses are preserved in the diagnostic JSON/JSONL artifacts.

## Formal product requests

The parent launched A and waited for its one model load, then launched B and
waited for its one model load. It issued one request at a time and waited for
acknowledgement; no Metal requests overlapped.

### Warmups — exact `ABBA`

| Position | Arm | TTFT ms | Post-first ms/token | Request e2e ms |
|---:|:---:|---:|---:|---:|
| 0 | A | 1009.9965419977 | 10.1202194882 | 2295.2644170000 |
| 1 | B | 1148.4553329974 | 8.9258648268 | 2282.0401659992 |
| 2 | B | 368.0465420002 | 9.0571604331 | 1518.3059170013 |
| 3 | A | 686.0155409995 | 8.0242805118 | 1705.0991659999 |

### All 24 timed requests

| Block | Position | Order | Arm | TTFT ms | Post-first ms/token | Request e2e ms |
|---:|---:|:---:|:---:|---:|---:|---:|
| 0 | 0 | ABBA | A | 235.3718749982 | 8.2408080709 | 1281.9544999984 |
| 0 | 1 | ABBA | B | 910.4229169970 | 8.6979219134 | 2015.0589999976 |
| 0 | 2 | ABBA | B | 287.3262079993 | 8.7593074173 | 1399.7582499978 |
| 0 | 3 | ABBA | A | 402.3230410021 | 8.3941017086 | 1468.3739579996 |
| 1 | 0 | BAAB | B | 326.6014999972 | 9.7352765748 | 1562.9816249966 |
| 1 | 1 | BAAB | A | 262.7757919981 | 8.4572083307 | 1336.8412499985 |
| 1 | 2 | BAAB | A | 241.1970829999 | 8.4389576772 | 1312.9447080028 |
| 1 | 3 | BAAB | B | 976.2274169989 | 8.7744547244 | 2090.5831669988 |
| 2 | 0 | ABBA | A | 414.3816249998 | 8.6967896929 | 1518.8739160003 |
| 2 | 1 | ABBA | B | 463.8820410000 | 9.7406768425 | 1700.9480000015 |
| 2 | 2 | ABBA | B | 353.7944589989 | 9.0173772913 | 1499.0013749994 |
| 2 | 3 | ABBA | A | 622.4832919979 | 8.2019573465 | 1664.1318750007 |
| 3 | 0 | BAAB | B | 935.5140000007 | 8.7493559685 | 2046.6822080016 |
| 3 | 1 | BAAB | A | 394.2127499977 | 8.3466768347 | 1454.2407080007 |
| 3 | 2 | BAAB | A | 234.6234580000 | 8.3577516457 | 1296.0579169994 |
| 3 | 3 | BAAB | B | 392.1388339986 | 8.5328018347 | 1475.8046669995 |
| 4 | 0 | ABBA | A | 373.9597919994 | 9.2522447480 | 1548.9948750001 |
| 4 | 1 | ABBA | B | 541.3917920014 | 8.6479806457 | 1639.6853340011 |
| 4 | 2 | ABBA | B | 285.3080829991 | 8.6846476378 | 1388.2583330014 |
| 4 | 3 | ABBA | A | 408.3046249980 | 8.4094429134 | 1476.3038749988 |
| 5 | 0 | BAAB | B | 850.7881250007 | 8.7349481653 | 1960.1265419988 |
| 5 | 1 | BAAB | A | 400.7614160000 | 8.2995800551 | 1454.8080829991 |
| 5 | 2 | BAAB | A | 235.5264590005 | 8.3069947480 | 1290.5147919992 |
| 5 | 3 | BAAB | B | 314.7177090032 | 8.5661276220 | 1402.6159170025 |

### Block calculations

| Block | Order | A median | B median | B-A ms/token | B/A |
|---:|:---:|---:|---:|---:|---:|
| 0 | ABBA | 8.3174548898 | 8.7286146654 | +0.4111597756 | 1.0494333641 |
| 1 | BAAB | 8.4480830040 | 9.2548656496 | +0.8067826457 | 1.0954989014 |
| 2 | ABBA | 8.4493735197 | 9.3790270669 | +0.9296535472 | 1.1100263286 |
| 3 | BAAB | 8.3522142402 | 8.6410789016 | +0.2888646614 | 1.0345853989 |
| 4 | ABBA | 8.8308438307 | 8.6663141417 | -0.1645296890 | 0.9813687466 |
| 5 | BAAB | 8.3032874016 | 8.6505378937 | +0.3472504921 | 1.0418208446 |

Block ratios:
`[1.0494333641, 1.0954989014, 1.1100263286, 1.0345853989, 0.9813687466, 1.0418208446]`.
Population CV: `0.0400649461`.

| Product check | Value | Bar | Result |
|---|---:|---:|:---:|
| Headline post-first B/A | 1.0437235668 | <=0.950 | **MISS** |
| Negative block effects | 1/6 | 6/6 | **MISS** |
| Block-ratio population CV | 4.006495% | <=3% | **MISS** |
| TTFT B/A | 1.1143601576 | <=1.03 | **MISS** |
| Request-e2e B/A | 1.1009327066 | <=1.03 | **MISS** |

## Load time and memory disclosure

| Arm | Policy | Model loads | Runtime load seconds | Active after load bytes | Formal peak bytes |
|---|---|---:|---:|---:|---:|
| A | mlx-default | 1 | 0.6698340410 | 1,514,705,448 | 2,457,327,324 |
| B | max-ops-4096-mb-512 | 1 | 0.9515276670 | 1,514,705,448 | 3,382,918,408 |

Both child models coexisted; combined active residency after load was
3,029,410,896 bytes (`2.8214 GiB`). Candidate peak was 925,591,084 bytes
(`882.712 MiB`) above accepted. Memory is disclosure-only.

Process start-to-ready intervals, including Python/module/tokenizer/model
bootstrap, were kept separate from request timing:

- A: `2026-07-28T23:16:45.916003Z -> 23:16:51.201754Z`;
- B: `2026-07-28T23:16:51.282305Z -> 23:16:56.968427Z`.

Product timing ran from `23:16:45.846540Z -> 23:17:43.042873Z`.
Both children exited 0 with empty stderr. Complete JSON-line stdout
transcripts are embedded in the product artifact.

## Graduation, reproducibility, and progress

- Candidate default-on graduation: **NOT RUN / illegal after product miss**.
- Shipping-default kill switch: implemented and focused-tested.
- Post-graduation default-path smoke/gate/control: **NOT RUN / WIN-only**.
- Mandatory post-graduation confirmation draw: **NOT RUN / WIN-only**.
- `scripts/bench_progress.sh --omoe-only --note
  mlx-command-buffer-max-policy`: **NOT RUN / WIN-only**.

## Validation

- Initial, after-every-edit, and final `python -m omoe.smoke`: PASS.
- `python -m pytest -q tests/test_mlx_command_buffer_policy.py
  tests/test_mlx_command_buffer_product_ab.py`: **23 passed**.
- `python -m py_compile omoe/mlx_command_buffer_policy.py
  scripts/mlx_command_buffer_product_ab.py`: PASS.
- `python -m orchestrate.task_contract TASK.md --strict`: PASS v2.
- `git diff --check` and staged diff checks: PASS.
- Accepted/default positive gate: GATE PASS.
- Accepted/default exact negative control: CONTROL PASS.
- Candidate positive gate: GATE PASS.
- Candidate exact negative control: CONTROL PASS.
- Mechanism comparison: PASS.
- Exact formal benchmark: completed `STOP_PRODUCT`; no sample was deleted,
  reordered, regrouped, restarted, or redrawn.
- A post-completion command invocation was refused at preflight because the
  formal product artifact already existed; it loaded zero models and issued
  zero mechanism, warmup, or timed requests.
- Worker-owned source/tests are committed. `RESULT.md` and `evidence/**`
  remain ignored and uncommitted.

## Source and evidence hashes

Worker sources:

| Path | SHA-256 |
|---|---|
| `omoe/mlx_command_buffer_policy.py` | `ad13aa57fb0cde1193891ec12d319441c2d7d0ba64a1d6c75af20f522ad26ba8` |
| `omoe/mlx_runner.py` | `ee0081ce897510283fc3cdbad9b204f71ca5815d87d1cb2a3a783f6d281150f3` |
| `scripts/mlx_command_buffer_product_ab.py` | `e9ee69268e87a6a84ae1f332582e1de25ae1237c25c1d5598d88fb30e9849fdc` |
| `vendor/mlx_stage_counter/metal_stage_counter.mm` | `b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081` |
| `tests/test_mlx_command_buffer_policy.py` | `a449952996b7d2b79f8e30ecbe274e8c78b4d90ee0d31123067491559d3b4656` |
| `tests/test_mlx_command_buffer_product_ab.py` | `bd4418130a756141409b966f45369e3eb29c899b5e5a2c84067f2653b55c572b` |
| `TASK.md` | `77797f2b8a3147af1c1080c231ceef10e839ef426d571943b2a69daec464e7db` |
| `.task-contract.json` | `dd52ec717ea443b85f014cc0ca948fc7e4931ad0c9469faf7101cc0a54436a9d` |

Evidence:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `evidence/mlx-command-buffer-max-pre-edit-baseline.json` | 9,783 | `ddd81364df79f3b0459b605e04e09b267d3e8d2dfd9262097ff49bfd161a5613` |
| `evidence/mlx-command-buffer-max-pre-edit-gate.log` | 2,809 | `740791f83e8febfb67a17d5827134f55a6215081653ffc4988c76ee87a92e4d5` |
| `evidence/mlx-command-buffer-max-pre-edit-control.log` | 2,398 | `d59f76fee84ed7c3588c241cca007e8a45d7d36333d6909ed5edfcb0ec8c63c3` |
| `evidence/mlx-command-buffer-max-candidate-gate.log` | 3,033 | `68d0d13ecca5c92aa9a927435d0ecf73cab59966a6a0051a4f12d7e060f1bc7d` |
| `evidence/mlx-command-buffer-max-candidate-control.log` | 2,623 | `1e7ac9dd1ba519dd58920dd6fa957e3edb01fbbab93a547a3c7a9dbfa00873eb` |
| `evidence/mlx-command-buffer-max-mechanism-A.jsonl` | 259,367 | `f0f6b6c7dd4995b3253ea06fe14ea9e8f643cad56a87cd801748b25f4477eccd` |
| `evidence/mlx-command-buffer-max-mechanism-B.jsonl` | 241,250 | `15b7722dc9580d6ab251db2bdcc38254bad0b3b42f72a314fa9f620dd2f2e7c5` |
| `evidence/mlx-command-buffer-max-mechanism.json` | 1,045,831 | `ff4dd11d72a4bc06de369e0f9cc149160189b46f0357d5650121251640ee9426` |
| `evidence/mlx-command-buffer-max-product-ab.json` | 55,159 | `8a047d03bae767b0ee193eb5d919ad6c3f4126597d0255d5c452cc8c36d2c5f1` |

## Cost and budget

- Fixed candidates: exactly 1 (`max-ops-4096-mb-512`).
- Fresh accepted product baseline: 1.
- Logged accepted gate/control: 1 each. One earlier accepted-gate invocation
  produced no retained terminal transcript in the live tool stream, so the
  logged invocation was captured as authority; no candidate selection or
  product timing depended on the missing stream.
- Candidate gate/control: 1 each.
- Mechanism comparison: exactly 1 A child + 1 B child, two warmups each, one
  traced token each.
- Formal product draw: exactly 1, two warmups per arm, 24 timed requests.
- Formal mechanism + product interval:
  `2026-07-28T23:16:16.256816Z -> 23:17:43.044360Z`
  (`86.787544 s`).
- Post-graduation draw: 0.
- Second threshold, intermediate value, MB-only policy, model-graph change,
  favorable retry, or sample deletion: 0.
- Total wall remained within the `<=6h` budget.

TASK-DONE mlx-command-buffer-max-policy
