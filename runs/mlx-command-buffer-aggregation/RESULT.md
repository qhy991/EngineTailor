---
slug: mlx-command-buffer-aggregation
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: product_ab_candidate_over_accepted_post_first_ms_per_token_ratio
metric_before: 10.41901164566885
metric_after: 10.075605153554168
metric_direction: lower
sla_target: 0.950
metric_level: L2
cell: 14
gate_module: omoe.gate_mlx
precision: bf16
fp8_baseline_attr:
recipe_outcomes: weight-only-w8-scoped-by-m-metal=HELD;compile-fusion-of-parity-mandated-seams=HELD
summary: The fixed 100-op policy cut actual command buffers 21->12 at unchanged 1,046 dispatches, but its paired product ratio was only 0.9670403966, below the required 5% win.
---

# MLX command-buffer aggregation

## Verdict

**STOP — `STOP_PRODUCT`.** The only authorized candidate,
`MLX_MAX_OPS_PER_BUFFER=100` with `MLX_MAX_MB_PER_BUFFER` unset, passed the
unchanged quality gate and exact negative control. The actual-product mechanism
also passed: both policies issued exactly 1,046 dispatches, while the candidate
reduced command buffers from 21 to 12.

The one formal process-isolated product draw measured:

- accepted `10.4190116457 ms/token`;
- candidate `10.0756051536 ms/token`;
- candidate/accepted `0.9670403966`, a `3.295960%` improvement;
- six of six block effects negative;
- block-ratio population CV `0.0138350960` (`1.383510%`);
- TTFT ratio `1.0100369895` (`+1.003699%`);
- request-e2e ratio `0.9686792821` (`-3.132072%`).

The headline ratio missed the frozen `<=0.950` bar. Per TASK this is terminal:
the named scheduling variant remains **REJECTED and default-OFF**,
`DEFAULT_MLX_COMMAND_BUFFER_POLICY` remains `mlx-default`, there was no
graduation, no post-graduation reproducibility draw, no progress benchmark, no
threshold/MB tuning, and no retry.

There were no v2 contract warnings or ambiguous fields.

## Five-step decision record

### 1. MEMORY

The required memory sources were read before editing: `PHILOSOPHY.md`,
`AGENTS.md`, `.task-contract.json`, `TASK.md`, `recipes/INDEX.md`, both
declared recipes, `EXPERIENCE.md`, BACKLOG `M4CB`, CAMPAIGNS Cell 14, the
campaign objective, and `runs/mlx-stage-counter-attribution/RESULT.md`.

- `weight-only-w8-scoped-by-m-metal=HELD`: the accepted
  `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` path already applies the
  proven M=1 W8/BF16-at-M>1 policy. It was preserved unchanged; no W4/W6 or
  model-graph redraw was attempted.
- `compile-fusion-of-parity-mandated-seams=HELD`: its warning that launch/count
  cuts translate sub-linearly to e2e was directly relevant. The mechanism cut
  command buffers by `42.857%`, while product decode moved only `3.296%`.

No new recipe was added. This result re-confirms the existing sub-linearity
lesson rather than establishing a distinct transferable mechanism.

### 2. EVIDENCE

`.agents/skills/omoe-profiling/SKILL.md` was read in full before coding. CUDA
`nsys`/`ncu` and the generic CUDA vendor probe are inapplicable to this explicit
Apple MLX/Metal target and were not run.

The inherited actual-MLX profile named the relevant wall gap before coding:

- shipping decode: 1,046 dispatches in 21 command buffers;
- twenty boundaries at approximately 51 dispatches, matching MLX 0.31.2's
  `applegpu_g13s` default `max_ops_per_buffer=50` and `buffer_ops > max_ops`
  commit rule;
- instrumented wall median `12.9571 ms/token`;
- device-counter median `9.5315205 ms/token`;
- wall-minus-device upper envelope `3.4201 ms/token`;
- required recovery `0.55585 ms/token`, or `55.585 us` for each of about ten
  removed boundaries, against the locked `11.117 ms/token` anchor.

The full-product direct A/B remained the authority because async submission may
overlap command-buffer progress with CPU encoding.

### 3. HYPOTHESIS

Falsifiable claim: setting only `MLX_MAX_OPS_PER_BUFFER=100` before MLX device
construction would preserve the complete 1,046-dispatch product graph, reduce
actual command buffers from 21 toward 11, and recover at least 5% e2e without
TTFT or request-e2e regression. A mechanism miss, product ratio above `0.950`,
any non-negative block, CV above 3%, or protected regression would falsify it.

### 4. TRY

Worker commit:
`216136f48e0320b571f139f76aa61f60295599b2`
(`Add MLX command-buffer policy discriminator`).

Implemented only the authorized surface:

- named `mlx-default` and `max-ops-100` policy registry;
- process-start bootstrap before any MLX import/device construction;
- conflict/unknown/already-imported/already-initialized fail-closed behavior;
- operational kill switch
  `OMOE_MLX_COMMAND_BUFFER_POLICY=mlx-default`, restoring both MLX variables to
  shipping-unset;
- two clean long-lived product children, one model load each, serial
  request/acknowledgement JSON-line IPC, exact warmup/block schedule, complete
  stdout/stderr/exit/raw timing retention;
- separate clean A/B mechanism children using the exact archived interposer;
- frozen metric, CV, guardrail, mechanism and STOP/WIN evaluators;
- 22 focused tests covering policy, bootstrap, kill switch, scheduling, raw
  retention, serial/no-retry behavior, crash/timeout/malformed failures,
  calculations, mechanism, and graduation/default semantics.

### 5. JUDGE

The mechanism half of the hypothesis held; the 5% e2e claim did not.
`max-ops-100` is therefore **REJECTED/default-OFF**, not ENABLE or
MERGED-PARTIAL. Reopen requires an owner-authorized changed scheduling premise
with independent evidence that its recoverable boundary cost exceeds the
missing product margin. Repeating, retuning, changing the MB threshold, or
redrawing this 100-op candidate does not reopen it.

## Fixed target and immutable environment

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
- Environment: `CUDA_VISIBLE_DEVICES=0`,
  `TMPDIR=/tmp/ane-cb-runtime`,
  exact pinned `ANE_MODEL_DIR`; every model/Metal command held
  `/tmp/ane-m1pro-metal.lock`.
- Model manifest: seven files, 1,519,182,365 bytes,
  SHA-256 `042737e1fdb552bc7cb75b743a1ec5576eaa860eed33d5a25c580ff31734d840`;
  311 BF16 tensors / 751,632,384 elements.
- MLX core extension SHA-256:
  `40c0025e2d1029636d137ef2c8ef332ec6e20cfd2db4ed68b921f4f46c44e434`.
- `libmlx.dylib` SHA-256:
  `2ee6fbd32ff22e22e1301ebe3c3bece95584104ff9cbc900513d41a095211bbd`.
- `mlx_lm.generate.py` SHA-256:
  `270778ad53eaca55a8533d82e6752660fe5d2605c4aa0879b48a50a91f69345f`.
- `mlx_lm.models.qwen3.py` SHA-256:
  `2284df96ecb669109b281df4534470b18f285aa9a5e41735ad682f601f93c639`.
- The shared venv, site-packages, model snapshot, oracle, gate, harness,
  fixtures, and existing benchmark/profile tools were not mutated.

## Pre-edit baseline and correctness authorities

With both MLX scheduling variables absent:

| Check | Pre-edit accepted | Fixed candidate |
|---|---:|---:|
| Positive main teacher-forced | 127/128 | 127/128 |
| Sequential B4 | 64/64 | 64/64 |
| Split prefill | 2/2 | 2/2 |
| Paris | PASS | PASS |
| Gate timing median ms/token | 13.853493 | 13.889989 |
| Negative main | 0/128 | 0/128 |
| Negative B4 | 0/64 | 0/64 |
| Authority | GATE PASS / CONTROL PASS | GATE PASS / CONTROL PASS |

Pre-edit accepted product baseline:

- raw post-first:
  `[10.3745616772, 10.5084685039, 10.7207444173, 10.2972814961, 10.4565895669] ms/token`;
- median post-first `10.4565895669 ms/token`;
- median TTFT `285.0222499983 ms`;
- median request e2e `1616.9601250003 ms`;
- peak `2,457,327,324 bytes`.

The candidate gate manifest explicitly recorded policy
`max-ops-100`, `max_ops_per_buffer="100"`, `max_mb_per_buffer=null`,
selection source `exact-ambient-candidate`, and source default `mlx-default`
before MLX device construction.

## Mechanism diagnostic

Both workers were clean processes, loaded the model once, ran two full warmups,
and traced the matched final decode token (token 126). Both reported 66
pipelines, stage-boundary timestamp support, no dispatch-boundary support, no
fatal/initialization error, and exit status 0.

| Arm | Policy | Dispatches | Command buffers | Counter ms | Independent CB GPU ms | Instrumented wall ms |
|---|---|---:|---:|---:|---:|---:|
| A | shipping unset | 1,046 | 21 | 10.374418 | 10.374542 | 14.038708 |
| B | max ops 100, MB unset | 1,046 | 12 | 9.733165 | 9.733000 | 15.776958 |

Counter time changed by `-6.1811%`, but it is diagnostic-only and was not used
as acceptance. Actual command-buffer count fell `42.8571%`.

Complete command-buffer dispatch schedules:

| Arm | Dispatches per command buffer, in creation order |
|---|---|
| A | 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 51, 52, 51, 51, 51, 51, 25 |
| B | 74, 102, 101, 101, 101, 101, 101, 101, 101, 101, 61, 1 |

Mechanism checks:

- accepted dispatch count exactly 1,046: PASS;
- candidate dispatch count exactly 1,046: PASS;
- candidate reduces actual command buffers: PASS.

All 33 raw encoder/command-buffer records, kernel sequences, grids,
threadgroups, timestamps, process/policy provenance, child stdout/stderr, and
exit statuses are preserved in the diagnostic JSON/JSONL artifacts listed
below.

## Formal product requests

The parent launched A, waited for its one model load, launched B, waited for its
one model load, and then issued one request at a time. No Metal requests
overlapped.

### Warmups — exact `ABBA`

| Position | Arm | TTFT ms | Post-first ms/token | Request e2e ms |
|---:|:---:|---:|---:|---:|
| 0 | A | 719.7330830022 | 10.1571437008 | 2009.6903330013 |
| 1 | B | 817.7027919992 | 10.0305118110 | 2091.5777920018 |
| 2 | B | 286.9036659977 | 10.0419547244 | 1562.2319159993 |
| 3 | A | 414.3396660002 | 10.4157047244 | 1737.1341660000 |

### All 24 timed requests

| Block | Position | Order | Arm | TTFT ms | Post-first ms/token | Request e2e ms |
|---:|---:|:---:|:---:|---:|---:|---:|
| 0 | 0 | ABBA | A | 287.8043339988 | 10.1604343780 | 1578.1795000003 |
| 0 | 1 | ABBA | B | 310.7147919982 | 9.8554176536 | 1562.3528340002 |
| 0 | 2 | ABBA | B | 288.6636670009 | 9.9427388425 | 1551.3915000010 |
| 0 | 3 | ABBA | A | 311.3352079999 | 10.5808412047 | 1655.1020410006 |
| 1 | 0 | BAAB | B | 319.2288340033 | 10.0956092520 | 1601.3712090025 |
| 1 | 1 | BAAB | A | 305.3794579973 | 10.4181387795 | 1628.4830829973 |
| 1 | 2 | BAAB | A | 286.5434579981 | 10.3988595827 | 1607.1986249990 |
| 1 | 3 | BAAB | B | 313.2514999998 | 10.1596863544 | 1603.5316670022 |
| 2 | 0 | ABBA | A | 310.4688749991 | 10.4068362835 | 1632.1370830010 |
| 2 | 1 | ABBA | B | 309.9851250008 | 10.0160065591 | 1582.0179580005 |
| 2 | 2 | ABBA | B | 287.2445000030 | 10.1241879921 | 1573.0163750013 |
| 2 | 3 | ABBA | A | 308.6398330015 | 10.5295961338 | 1645.8985419995 |
| 3 | 0 | BAAB | B | 313.3409170005 | 10.0840042677 | 1594.0094590005 |
| 3 | 1 | BAAB | A | 306.2817499995 | 10.4525974410 | 1633.7616250021 |
| 3 | 2 | BAAB | A | 299.5827500017 | 10.5347047244 | 1637.4902499992 |
| 3 | 3 | BAAB | B | 310.3929579993 | 10.0672060394 | 1588.9281250020 |
| 4 | 0 | ABBA | A | 306.0755000006 | 10.5334891732 | 1643.8286250013 |
| 4 | 1 | ABBA | B | 307.6070000025 | 10.0313658110 | 1581.5904580013 |
| 4 | 2 | ABBA | B | 291.7065000001 | 10.1503366142 | 1580.7992499977 |
| 4 | 3 | ABBA | A | 313.7186249987 | 10.4198845118 | 1637.0439579987 |
| 5 | 0 | BAAB | B | 303.5272090019 | 10.2873041339 | 1610.0148340010 |
| 5 | 1 | BAAB | A | 303.0726670004 | 10.3693759843 | 1619.9834170002 |
| 5 | 2 | BAAB | A | 287.6166659989 | 10.3642985591 | 1603.8825830001 |
| 5 | 3 | BAAB | B | 283.4059159977 | 8.9996522362 | 1426.3617499964 |

### Block calculations

| Block | Order | A median | B median | B-A ms/token | B/A |
|---:|:---:|---:|---:|---:|---:|
| 0 | ABBA | 10.3706377913 | 9.8990782480 | -0.4715595433 | 0.9545293594 |
| 1 | BAAB | 10.4084991811 | 10.1276478032 | -0.2808513779 | 0.9730171110 |
| 2 | ABBA | 10.4682162087 | 10.0700972756 | -0.3981189331 | 0.9619687896 |
| 3 | BAAB | 10.4936510827 | 10.0756051536 | -0.4180459291 | 0.9601620136 |
| 4 | ABBA | 10.4766868425 | 10.0908512126 | -0.3858356299 | 0.9631719803 |
| 5 | BAAB | 10.3668372717 | 9.6434781850 | -0.7233590866 | 0.9302237445 |

Block ratios:
`[0.9545293594, 0.9730171110, 0.9619687896, 0.9601620136, 0.9631719803, 0.9302237445]`.
Population CV: `0.0138350960`.

| Product check | Value | Bar | Result |
|---|---:|---:|:---:|
| Headline post-first B/A | 0.9670403966 | <=0.950 | **MISS** |
| Negative block effects | 6/6 | 6/6 | PASS |
| Block-ratio population CV | 1.383510% | <=3% | PASS |
| TTFT B/A | 1.0100369895 | <=1.03 | PASS |
| Request-e2e B/A | 0.9686792821 | <=1.03 | PASS |

## Load time and memory disclosure

| Arm | Policy | Model loads | Runtime load seconds | Active after load bytes | Formal peak bytes |
|---|---|---:|---:|---:|---:|
| A | mlx-default | 1 | 0.6546097500 | 1,514,763,004 | 2,457,327,324 |
| B | max-ops-100 | 1 | 0.8312840000 | 1,514,705,448 | 2,602,647,228 |

Both child models coexisted; combined active residency after load was
3,029,468,452 bytes (`2.8214 GiB`). Candidate peak was 145,319,904 bytes
(`138.588 MiB`) above accepted. Memory is disclosure-only.

Process start-to-ready intervals also include Python/module/tokenizer/model
bootstrap and were kept separate from request timing:

- A: `22:16:38.671723Z -> 22:16:42.564495Z`;
- B: `22:16:42.615959Z -> 22:16:48.210384Z`.

Both product children exited 0 with empty stderr. Their complete JSON-line
stdout transcripts are embedded in the product artifact.

## Graduation, reproducibility, and progress

- Candidate default-on graduation: **NOT RUN / illegal after headline miss**.
- Shipping-default kill switch: implemented and focused-tested.
- Post-graduation default-path gate/control: **NOT RUN / WIN-only**.
- Mandatory post-graduation reproducibility draw: **NOT RUN / WIN-only**.
- `scripts/bench_progress.sh --omoe-only --note
  mlx-command-buffer-aggregation`: **NOT RUN / WIN-only**.

## Validation

- Initial, after-every-edit, and final `python -m omoe.smoke`: PASS.
- `python -m pytest -q tests/test_mlx_command_buffer_policy.py
  tests/test_mlx_command_buffer_product_ab.py`: **22 passed**.
- `python -m py_compile omoe/mlx_command_buffer_policy.py
  scripts/mlx_command_buffer_product_ab.py`: PASS.
- `python -m orchestrate.task_contract TASK.md --strict`: PASS v2.
- `git diff --check` and staged `git diff --cached --check`: PASS.
- Candidate `python -m omoe.gate_mlx`: GATE PASS.
- Exact Arm-B negative control: CONTROL PASS.
- Exact formal benchmark: completed `STOP_PRODUCT` with exit 2; no data was
  deleted, reordered, regrouped, retried, or redrawn.
- Worker-owned source committed; RESULT/evidence/runs excluded from commit.

The first formal command attempt exposed a pre-measurement child import-root
bug and exited before either model loaded or any mechanism/product request ran.
The zero-byte interposer output and a setup-failure record are preserved.
Child launch was repaired from script-path mode to module mode, smoke and all
focused tests passed, and the still-unconsumed single actual product draw above
was then executed. Counts for the setup fault: zero model loads, zero mechanism
samples, zero warmups, zero timed requests.

## Source and evidence hashes

Worker sources:

| Path | SHA-256 |
|---|---|
| `omoe/mlx_command_buffer_policy.py` | `a832cdae2c42ab243fe6c6f7ebf6253fadac59ead7efd61d86477916ea1a7a8b` |
| `omoe/mlx_runner.py` | `ee0081ce897510283fc3cdbad9b204f71ca5815d87d1cb2a3a783f6d281150f3` |
| `scripts/mlx_command_buffer_product_ab.py` | `5a760b68d26746fcacf500d394581dc3b2d54ee1a0853ac9fa4e41bb51eca3ef` |
| `vendor/mlx_stage_counter/metal_stage_counter.mm` | `b94f04f7fb011541e77d33943e2a1c56a33b82405a6911c548b6e001498df081` |
| `tests/test_mlx_command_buffer_policy.py` | `4979d5466239f09a126b3adbe6ed59d47525d3694bd041ab67fc3f5cb2e45a7c` |
| `tests/test_mlx_command_buffer_product_ab.py` | `c661a6706da271fa0e40960e8cc477e5fd51da8ada2e710cddbe727dcbabd83a` |

The interposer is byte-for-byte from commit `c3636c1`. Built dylib:
123,656 bytes, SHA-256
`485de6c924dee9b9039228543eebbe5a83475055d615e7901e21159e7c1118a3`,
Apple clang 16.0.0. Build stdout/stderr were empty.

Evidence:

| Artifact | Bytes | SHA-256 |
|---|---:|---|
| `evidence/mlx-command-buffer-pre-edit-baseline.json` | 9,787 | `e1919cb5ef277971c6cc40d126f38856a84548f9001dd5ad539b64a2aef6c4e4` |
| `evidence/mlx-command-buffer-mechanism-A.jsonl` | 259,364 | `6cbdc67770de91a60a4d3cbe0f96dd87ab23cfd2154730b683d0d85d19cf7742` |
| `evidence/mlx-command-buffer-mechanism-B.jsonl` | 251,250 | `aa6bcd116141dcedc195ea89477547f16eece5874167791c8c1588f523a64130` |
| `evidence/mlx-command-buffer-mechanism.json` | 1,060,198 | `e2ee6184ab736d936539cd3853378e5a9d5ee741355370ceb763881969cf1c9d` |
| `evidence/mlx-command-buffer-product-ab.json` | 53,957 | `7c30e50e7e3e181039e96fdff059b07fb94353a35c1190f7d6769fe36373be57` |
| `evidence/mlx-command-buffer-setup-failure.json` | 654 | `a3e3571d8ce96c376f5a7f193c21130cf605d7e359dc7e4de56fccc65bf9c3c6` |
| `evidence/mlx-command-buffer-mechanism-setup-failure-A.jsonl` | 0 | `e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855` |

## Cost and budget

- Fixed candidates: exactly 1 (`max-ops-100`).
- Fresh accepted product baseline: 1.
- Pre-edit accepted gate/control: 1 each.
- Candidate gate/control: 1 each.
- Actual mechanism comparison: 1 A child + 1 B child, two warmups each, one
  traced token each.
- Formal product draw: exactly 1, two warmups per arm, 24 timed requests.
- Formal mechanism + product interval:
  `2026-07-28T22:16:15.232297Z -> 22:17:34.951401Z`
  (`79.719104 s`).
- Post-graduation draw: 0.
- Threshold/MB/model-graph candidates or favorable retries: 0.
- Total wall remained within the `<=8h` task budget.

TASK-DONE mlx-command-buffer-aggregation
