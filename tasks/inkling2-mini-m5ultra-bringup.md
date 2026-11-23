---
task_contract_version: 2
change_class: protected_infrastructure
integration_policy: owner_review
source_change_paths: "orchestrate/gate_registry.py,enginetailor/models/inkling2/__init__.py,enginetailor/models/inkling2/contracts.py,enginetailor/models/inkling2/runner.py,enginetailor/models/inkling2/gate.py,enginetailor/models/inkling2/bench.py,enginetailor/models/inkling2/smoke.py,enginetailor/models/inkling2/testdata/inkling2-oracle.json"
model: "thinkingmachines/Inkling-2-Mini, revision b85c3cfa615fc413cc9af3379f491b963f3b586a (weights cached locally, 19.526 GB, NVFP4/MXFP8 experts + BF16 elsewhere)"
hardware: "1x Apple M5 Ultra (Mac17,15), 80 GPU cores, 36 CPU cores (12P+24E), 96 GB unified memory, macOS 27.0 (26A425), Metal 4"
accelerator_count: 1
workload: "real-prompt decode suite, batch 1, greedy: three disjoint windows of this repository's own EXPERIENCE.md at exactly 1024 / 4096 / 16384 tokens, plus the 42 image-and-question cases of the ANEWeave t0311 suite as the non-text arm; 128 generated tokens per request, EOS does not stop, fresh KV per request"
primary_metric: "suite_tpot_ms"
metric_direction: lower
benchmark_command: "python -m enginetailor.models.inkling2.bench --out runs/bench-inkling2 --twin --blocks 5 --arm original"
benchmark_repeats: 5
noise_budget: "not yet calibrated on this chip - the A/A twin must be measured and reported before any claim is made; an unusable twin (drift above 0.5 %) is a STOP, not a smaller gain. Priors: on the M4 (qwen35-dlite review) twin/baseline TPOT stayed within 0.3 % under rank_stats; on bw1100 two identical control legs drifted 1.24 %, which is larger than most single-operator effects, so one control leg is never enough"
metric_level: L2
campaign_phase: correctness_baseline
campaign_cell_status: OPEN
backlog_id: "inkling2-bringup"
backlog_status: ELIGIBLE
floor_item: "0.2"
recipe_ids: "none"
# 0, not 1: Stage-1 runs outside a campaign, so no `cli set-direction` can
# register a direction_id (tasks/TEMPLATE.bringup.md:17-22).
direction_policy_version: 0
win_bar: "ENABLE = pinned-env closure green + exact checkpoint load at both pinned revisions + independent web cross-check agreement reported with the comparison method stated + family gate PASS + median-of-5 baseline + stage profile that separates launch, GEMM and memory traffic. WIN = a stable paired positive gain of >= 5 % suite_tpot_ms against the frozen oMLX eager anchor on the same chip, with the A/A twin usable and GATE PASS. No minimum gain is required for ENABLE"
headroom_citation: "new family bring-up: no EngineTailor tip exists on this chip, so no calibrated recoverable share can be cited yet. The two measured priors that bound the work: (a) the reviewed oMLX entry in targets/qwen35-4b-dlite-m4-bf16-v1/ecosystem/review.md measured oMLX within 1.5 % of stock MLX on a single fresh request, so engine-vs-engine headroom alone is small; (b) Inkling-2-Mini is a 3.4 B-active MoE whose batch-1 decode must stream every weight once per token, so the bench reports the implied bytes-moved rate next to the split of prefill and decode. If the cause is unknown after that profile, propose a bounded diagnostic; do not invent a recoverable share"
budget_limit: "one worker, <= 8h wall, <= 3 optimization candidates; finish ENABLE before any stretch optimization. Bar missed within budget -> record STOP in RESULT.md, do not self-extend or pivot"
gate_module: enginetailor.models.inkling2.gate
gate_command: "python -m enginetailor.models.inkling2.gate"
precision: mlx_affine_q4_mixed_bf16
fp8_baseline_attr: ""
---

# TASK: Bring up Inkling-2-Mini inside EngineTailor on the Apple M5 Ultra

**Slug:** `inkling2-mini-m5ultra-bringup`
**Role:** new model-family lane + correctness oracle + baseline/profile
**Weights:** `~/ApxInf-Model/Inkling-2-Mini` (revision `b85c3cfa…`, 19.526 GB) and
`~/ApxInf-Model/Inkling-2-Mini-oQ4e-mtp` (revision `3eea0427…`, 16.211 GB across four shards)
**Pinned environment:** a venv on the M5 Ultra; `ENGINETAILOR_VENV` is the supported
macOS/MLX path (`orchestrate/spawn.sh:26-32`)

## 0. How this task is run — read first

This is **Stage 1**, and it is a bootstrap exception to the v2 dispatcher.
`enginetailor.models.inkling2.gate` cannot already be registered before the family
exists, so `orchestrate/campaign/dispatch.py:257-261` refuses this task **by
construction** (`change_class: protected_infrastructure`, and
`integration_policy: owner_review` is refused at `dispatch.py:262-265`). It runs
through the owner-review workflow instead, from the minimal-substrate branch:

```bash
python -m enginetailor campaign init --name inkling2-mini-m5ultra-bringup \
  --target-id inkling2-mini-m5ultra-v1 --substrate-ref base \
  --objective campaigns/inkling2-mini-m5ultra-bringup/OBJECTIVE.md
# Work in the state's integration_worktree on campaign/inkling2-mini-m5ultra-bringup.
```

Do **not** use `target/*`: those refs are qualified deployment projections. Do not
send an unregistered judge through the ordinary optimization dispatcher. The
declared change class and exact `source_change_paths` are binding; this branch is
`owner_review` only.

### What the preparation step already landed

The lane and its registration are **in the tree**, they import and run, and the
strict contract check passes:

| path | state |
|---|---|
| `enginetailor/models/inkling2/contracts.py` | the frozen contract: checkpoint content addresses, architecture assertions, prompt suite, sampling, arm definitions, thresholds |
| `enginetailor/models/inkling2/runner.py` | stdlib-only HTTP driver for the oMLX server |
| `enginetailor/models/inkling2/gate.py` | the acceptance gate and its control |
| `enginetailor/models/inkling2/bench.py` | `suite_tpot_ms`, the A/A twin and the stage profile |
| `enginetailor/models/inkling2/smoke.py` | CPU-only structural smoke, no weights, no server |
| `orchestrate/gate_registry.py` | one additive `GATES` entry |
| `targets/inkling2-mini-m5ultra-v1/ecosystem/` | the registered, hash-verified intake |

So the worker's job is **not** to write the lane. It is to make the lane's
prerequisites true and report real numbers: start the server, produce the
independent oracle, and measure. `python -m enginetailor.models.inkling2.gate`
currently fails closed, on purpose, and the failure message names the next step.

### Corrections to `tasks/TEMPLATE.bringup.md` — the template is stale

Three things in the template no longer match the tree. Do not copy them blindly:

1. The template names flat files (its `source_change_paths` is a comma list of
   `model_<FAM>.py`, `loader_<FAM>.py`, `gate_<FAM>.py`, `bench_<FAM>.py` directly
   under `enginetailor/`). No such files exist; families live in lanes at
   `enginetailor/models/<lane>/` (`enginetailor/models/README.md:1-14`), as
   `enginetailor/models/llama/model.py` and `enginetailor/models/qwen3/gate.py`
   show. This task therefore declares the lane paths, not flat ones.
2. The template's §3 points at `enginetailor/hf_crosscheck.py`. **That module does
   not exist.** The live one is `enginetailor/models/qwen3/hf_crosscheck.py`
   (`compare_tokens` / `compare_tensors` / `report`) — and it is aimed at a local
   HF model, which this lane cannot use, because the independent path here is the
   published reference implementation, not a local HF load. See §3.
3. `precision: bf16` in the template is a placeholder. Inkling-2-Mini ships a
   *mixed* checkpoint and none of the six registered precisions
   (`orchestrate/task_contract.py:47`) names its layout. The declared
   `mlx_affine_q4_mixed_bf16` is the closest registered alias, and the mismatch is
   recorded in the intake review rather than papered over. Resolve it with the
   owner before this lane is published.

## 1. Step 0 — environment closure, before anything else

```bash
python scripts/probe_vendor_env.py --require --out vendor-env.md
```

Metal lines may waive the automatic equivalent with
`ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0` (`orchestrate/campaign/dispatch.py:76-80`),
but do not waive the manual probe: the failure mode this guards against
(a dependency imported only after an hour of work) is the default outcome here.
Import every symbol the gate and the bench will touch, in the pinned venv, and
record the result **before** loading weights. This lane needs no MLX import at
all — it is stdlib plus HTTP — so the probe should confirm that a bare
`python -c "import enginetailor.models.inkling2.gate"` neither loads MLX nor
touches the disk.

Environment facts already measured on this host, so they are findings not surprises:

- **A system HTTP proxy runs on `127.0.0.1:7890` and macOS publishes it through
  `scutil`.** `urllib` reads that setting and does *not* honour the system's own
  bypass list, so a plain `urlopen("http://127.0.0.1:…")` is sent to the proxy and
  comes back as an empty `HTTP 503` that has nothing to do with oMLX. The lane's
  runner opts out with an empty `ProxyHandler`; anything else you add that talks to
  the local server must do the same. Diagnose a suspicious 503 by checking
  `urllib.request.getproxies()` before blaming the server.
- **Energy is measurable through exactly one door.** General `sudo -n` is still
  refused, but `/usr/local/sbin/ane-powermetrics <interval_ms 10..10000>
  <samples 1..360000>` is passwordless (root:wheel 440 wrapper plus
  `/etc/sudoers.d/ane-weave-powermetrics`), and it is the only passwordless entry.
  Energy is therefore a **secondary metric available now**, not out of scope:
  measure it if it does not cost more than a few minutes, and report it beside
  latency. Do not widen that sudoers rule; do not ask for a general one.

## 2. Deliverables

The lane is landed. The deliverables of *this* task are the artifacts the lane
verifies plus the numbers it produces:

| Artifact | Contract |
|---|---|
| `enginetailor/models/inkling2/testdata/inkling2-oracle.json` | the frozen independent oracle: for each of the three prompt ids, exactly 128 token strings produced by an implementation of this architecture that is **not** oMLX. Its content address goes into `contracts.ORACLE_SHA256` |
| `vendor-env.md` | produced before weight load |
| `RESULT.md` | hypothesis, commands, numbers, verdict, what was falsified |
| `runs/bench-inkling2/bench-<arm>.json` | per-arm bench evidence written by `bench.py --out` |

Two constants in `contracts.py` are **owner-reviewed edits**, and they are the
only ones you should make there:

1. `ORACLE_SHA256` — set it to the SHA-256 of the oracle you produced. While it is
   empty every gate invocation fails closed, and the failure says so.
2. `ANCHOR_DRAFT_KEYS` / `ANCHOR_DRAFT_ENABLED` — if the server reports none of
   `mtp_enabled`, `dflash_enabled`, `vlm_mtp_enabled` for the anchor model, the
   gate fails and tells you the draft for this architecture is governed by
   something else. Find the real knob and record it there; do not delete the check.

One registry entry already exists and is additive. **No `orchestrate/guard.py`
entry is needed**: the guard's model-module rule keys on
`enginetailor/models/<lane>/model*.py` (`guard.py:39`) and an external lane ships
none. Neither `mlx` nor `llamacpp` appears in `MODEL_SPECS`; this lane follows
them. Do not add a `model.py` under this lane, or the guard will demand a
`MODEL_SPECS` entry (`guard.py:346-352`).

If a family-specific env var is needed at verify time, say so explicitly in
RESULT.md: `orchestrate/campaign/dispatch.py:377-393` must pass it through, or the
gate silently verifies the wrong variant. This lane reads
`ENGINETAILOR_INKLING2_MODEL_DIR`, `…_HOST`, `…_PORT`, `…_TIMEOUT`,
`…_API_KEY`, `…_EVIDENCE`, `…_BLOCK_DELAY` and `…_PEAK_GB_S`.

## 3. The oracle must not validate itself

**Report the agreement of this lane's oracle against an independent
implementation, as a number, in RESULT.md.**

The prompt suite is frozen the same way, one level down. The three windows are
**cut out of `EXPERIENCE.md` and stored in `testdata/inkling2-prompts.json`**,
content-pinned by `PROMPTS_SHA256`, rather than sliced from the live document at
run time. Two measurements forced that, both recorded here because the second
one is easy to repeat: a live slice has no end — `text[offset:]` is the rest of
the file — and `EXPERIENCE.md` is rewritten by the orchestrator after every
verified win, so a run-time pin on it would fail this gate on commits that have
nothing to do with this lane. The window ends were chosen by binary search
against the served tokenizer so each window counts exactly its declared number of
prompt tokens (1 024 / 4 096 / 16 384), which is what lets the gate check the
served tokenizer instead of trusting it. Note that the offsets are **character**
offsets: `wc -c` reports 418 637 bytes for a 325 796-character CJK-heavy file, and
a start chosen from the byte count leaves too little text for the longest window.

The independent implementation is the publisher's own reference for
`Inkling2LoopForConditionalGeneration` — run it on CPU or on this GPU with
`transformers` and the checkpoint as published. `hf_crosscheck.compare_tokens` is
the wrong tool here (it compares against a *local HF load of the same weights
through EngineTailor's own loader*, which shares the failure modes this check
exists to catch), so state plainly in RESULT.md what produced the reference
trajectory, on which device, with which dtype policy, and how many requests.

The comparison itself is fixed by the lane: `runner.agreement` scores positional
top-1 agreement over the 128 generated positions of each prompt. The gate requires
≥ 98 %. Report the number whatever it is. A low number is a finding, not a failure.

This model is also a **vision-language** model (`vision_config` in `config.json`,
`model_type: inkling2_vision`), so the non-text arm needs its own answer to "does
the image path even reach the same forward". The 42 image-and-question cases of the
ANEWeave t0311 suite are the intended corpus; they are **not on this machine yet**
(they live on `haiyan-mac-mini`). Until they are transferred and pinned, the text
arm is the gate's authority and the vision arm is a declared gap that RESULT.md
must name — not a silent omission and not a pass.

## 4. Acceptance

ENABLE requires all of:

1. `vendor-env.md` green, produced before weight load
2. exact checkpoint load at both pinned revisions — which here means the gate's
   content verification of every tensor file against its published content address,
   not merely a successful load
3. independent cross-check agreement reported, with the comparison method stated
4. `python -m enginetailor.models.inkling2.gate` prints `GATE PASS`, and
   `--negative-control` prints `CONTROL PASS`
5. median-of-5 baseline for `suite_tpot_ms` with per-repeat samples, and the A/A
   twin reported with its drift
6. a stage/profile that separates **prefill from decode** and reports the implied
   bytes-moved rate, not one aggregate number

Do **not** start optimization candidates before all six land. Do not change any
threshold to make one land.

## 5. Architecture facts to verify, not assume

Read the actual config and the actual checkpoint header before relying on any of
these. State in RESULT.md which facts you confirmed and which you found wrong.

1. **The checkpoint is mixed, and the registry has no name for it.** Measured from
   the safetensors header, not from the model card: layers 0–19 routed experts are
   **NVFP4** (`U8` codes, `E4M3` block scales, `F32` amax and an
   `outer_scale_denominator`); layers 20–23 experts are **MXFP8** (`E4M3` codes,
   `U8` E8M0 scales, block 32); attention is **BF16** in all 24 layers; the vision
   tower is BF16; `mtp.safetensors` is BF16. `quantization_config` reads
   `{"quant_method": "modelopt", "quant_algo": "NVFP4"}`. Byte census: `U8`
   10.320 GB + `E4M3` 5.351 GB + BF16 3.854 GB + `F32` ≈ 1 MB = 19.526 GB,
   5.92 bits/weight. **`_PRECISIONS` has no exact member for this**;
   `mlx_affine_q4_mixed_bf16` is the closest and is what this task declares. Flag
   the mismatch to the owner — the lane already records it in the intake review.
2. **The text stack is nested, and the loop is a real loop.**
   `config.json` keeps the language model under `text_config`; read it there, not
   at the top level, or every shape reads as `None`. `loop_config` is
   `{core_start: 6, core_end: 18, num_passes: 3, gate_rank: 64, is_varloop: false}`:
   layers **6–17** are applied **three** times, so layer *applications* are
   **48**, not 24. Any per-layer cost model that assumes 24 is wrong by 2×.
   `text_config.n_layers_per_attn_res_block: 6` groups them into attention-residual
   blocks.
3. **Most of the stack is sliding-window, not full attention.**
   `local_layer_ids` lists **20 of the 24** layers, with
   `sliding_window_size: 1024` and `swa_head_dim: 128`; only four layers attend
   over the whole context. A "1 M context" workload therefore does not have a 1 M
   attention cost in 20 of 24 layers — and at 16 384 prompt tokens the four global
   layers are exactly where a naive profile will mis-attribute time. Verify against
   oMLX's loader (`omlx/patches/inkling2/`) before building on it.
4. **There is a short convolution and a relative-position term the naming hides.**
   `sconv_kernel_size: 4`, `d_rel: 16`, `rel_extent: 1024`, plus
   `qk_l2_clip_threshold: 22.627…` and `rel_l2_clip_threshold: 8.0`. These are
   per-token work that has nothing to do with the expert GEMM, and they are
   constant across prompt length, so they show up as an intercept in the
   profile — separate them from the MoE before proposing anything.
5. **There is an MTP head and it is a separate file.** `mtp_config` declares a
   3-layer draft (`intermediate_size: 9216`, `num_key_value_heads: 8`,
   `head_dim: 128`) with `block_size: 8`, `markov_rank: 256`,
   `markov_head_type: "rnn_hidden"`, and `target_layer_ids: [5, 23, 41, 48]`. The
   engine numbers those slots by **layer visit, not by layer**: slot *i* is the
   hidden state *entering* visit *i*, and slot *num_visits* — one past the last
   visit — is the **final-norm output** (`omlx/patches/inkling2/model.py`,
   `Inkling2TextModel.__call__`, plus `layer_schedule()`: 6 prelude visits + 12×3
   core visits + 6 tail visits = **48**). So the deepest slot, 48, is the final
   output and not a layer, and its value is a second, independent confirmation of
   the visit count in item 2. The gate asserts `max(target_layer_ids) ==
   layer_applications`, which is the statement that survives a `loop_config`
   change; it fails if either number moves without the other. It
   ships as `mtp.safetensors` (635,801,416 B), **byte-identical between the two
   pinned revisions** — the community build did not touch the draft. oMLX calls it
   the DSpark draft and its use is a **model setting**, not a request parameter:
   **MTP on/off is a required control arm, not a default**, and a decode comparison
   against a build without the draft (e.g. `mlx-community/Inkling-2-Mini-4bit`) is
   not apples-to-apples.
6. **The two arms are not the same checkpoint at different bits.** See §6.
7. **`generation_config.json` says `do_sample: true, temperature: 1.0`.** Greedy
   decoding is a *contract* decision, not the checkpoint's default, and it must be
   forced explicitly on every request or the oracle comparison is meaningless.
   `eos_token_id` is 200006 (single int, not a list); `pad_token_id` is 199999;
   `vocab_size` is 201024 while `unpadded_vocab_size` is 200058.
8. **`n_shared_experts: 0`** and `route_scale: 8.0`: there is no always-on shared
   expert to absorb the tail, so the routed-expert count is the whole MoE cost.

## 6. Optimization goal

The measured target is **decode throughput** (`suite_tpot_ms`) at batch 1 with real
prompts, with TTFT as a guard. The work this task can remove has to be located by
the profile — do not assume it is the expert GEMM.

Arms (all at the same chip, same prompts, same sampling, same binary):

| arm | weights | why |
|---|---|---|
| `original` | `thinkingmachines/Inkling-2-Mini` | highest-fidelity arm, and the gate's anchor: BF16 attention/embedding/lm_head/MTP, NVFP4 + MXFP8 experts |
| `oq4e` | `mlx-community/Inkling-2-Mini-oQ4e-mtp` | community MLX baseline: affine 8-bit attention/embedding/head, NVFP4 kept on layers 0–19, layers 20–23 requantized to affine 4-bit |
| `oq4e-mtp-off` | same as `oq4e`, draft disabled | makes the MTP claim falsifiable |

The third arm is realized by the server's own draft setting, and the lane
**verifies** it by reading the setting back rather than trusting the label: run
`python -m enginetailor.models.inkling2.bench --arm oq4e-mtp-off` only when the
server reports the draft disabled for that model, or the lane's `draft_state`
check will refuse the arm. Record in RESULT.md which setting it was.

A stable paired gain is claimed only between arms measured in the same window set;
cross-arm absolute numbers are reported as context, never as the win.

### Serving configuration is a lever, not just an arm label

Getting the model up *is* part of the optimization, not throat-clearing before it.
So every candidate is a **declared delta** against one frozen baseline
configuration, and its evidence records

* the full server argv it ran under, and
* the effective per-model settings **read back** from `/admin/api/models` — the
  settings the server reports, not the ones the candidate meant to set.

The baseline configuration is the one the median-of-5 baseline in §4 item 5 was
taken under. A candidate may change it, but then its comparison is against a
baseline **re-measured in the same window set**, never against the stored number.

Decode-relevant knobs the running server exposes, read from the server itself on
2026-11-22 rather than from documentation — confirm each one's key and effect
before building on it:

| where | knob | why it could move decode |
|---|---|---|
| launch | `--hot-cache-max-size`, `--initial-cache-blocks`, `--paged-ssd-cache-*` | where the KV cache lives as context grows |
| launch | `--memory-guard {off,safe,balanced,aggressive}` | how much stays resident when a 20 GB checkpoint competes with a 16 k KV |
| launch | `--max-concurrent-requests`, `--log-level` | background work inside a measurement window |
| settings | `activation_fp16_enabled` | activation precision on the decode path |
| settings | `dflash_block_size`, `dflash_draft_window_size`, `dflash_verify_mode`, `dflash_draft_quant_*` | the draft's own cost and its acceptance rate |
| settings | `index_cache_freq` | how often the sparse-index cache is rebuilt |
| settings | `gpu_power_limit_w` | sustained clock under a long measurement |

Four constraints bound all of them:

1. `--no-cache` and the sampling envelope stay fixed. The workload requires a
   fresh cache per request — the lane refuses any block reporting
   `cached_tokens != 0` — so a configuration that makes a request re-read prompt
   tokens is not a faster workload, it is a *different* workload.
2. `enable_thinking` stays pinned. The workload closes the thinking channel with
   `thinking_budget: 0`; a candidate that reopens it is measuring another request.
3. A candidate that changes the generated token stream is not an optimization.
   The gate's oracle comparison must still hold, and `--negative-control` must
   still convict; a knob that alters numerics is admissible only if both do.
4. A launch knob is not a free win: if it changes the *work* (for example by
   keeping more of the model resident), say so in RESULT.md rather than banking it
   as a speedup. An estimate that is mostly residency is a finding about the
   machine, not about the engine.

Out of scope: prefill-only optimization, batching and serving throughput **as a
measured metric** (serving *configuration* is in scope, above), other chips,
requantizing the model, changing prompt or output length, any speculative decoding
whose outputs differ from the frozen oracle.

## 7. Finish

Write `RESULT.md` (hypothesis, commands, numbers, verdict, what was falsified),
then print exactly:

```
TASK-DONE inkling2-mini-m5ultra-bringup
```

The owner reviews, then lands it:

```bash
git checkout main && git cherry-pick base..target/inkling2-mini-m5ultra-bringup
bash scripts/make_base.sh          # re-project the minimal substrate
```
