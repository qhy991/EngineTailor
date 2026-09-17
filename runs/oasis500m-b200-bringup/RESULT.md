---
slug: oasis500m-b200-bringup
verdict: WIN
gate: PASS
default_on: false
win_bar_met: true
strategic_merge: true
regressions: none
metric_name: ms_per_frame_saturated
metric_before: 612.48
metric_after: 214.49
metric_direction: lower
cell:
metric_level: L3
gate_stage1: n/a (continuous-output family; rel-L2 0.000e+00 / cosine 1.000000)
gate_module: omoe.gate_oasis
precision: bf16
fp8_baseline_attr:
recipe_outcomes: iterative-denoise-graph-replay=HELD;per-call-orchestration-cache-fixed-contract=HELD;prefill-bucket-graph-capture=HELD;adarms-modulation-table-precompute=NOT_APPLICABLE;fixed-contract-vla-megagraph-ladder=HELD
direction_id:
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Oasis-500M brought up as an OMoE family; the saturated rollout was launch-bound as hypothesised and constant-hoist + fixed-shape graph replay cut ms_per_frame_saturated by -64.97% bit-identically
direction_evidence: RESULT.md,runs/oasis500m-b200-bringup/contract-median5.json,runs/oasis500m-b200-bringup/profile-ledger.json,runs/oasis500m-b200-bringup/gate.log
direction_reopen_trigger:
summary: Oasis-500M family bring-up on B200 — oracle bit-identical to untouched open-oasis over 40 frames, GATE PASS, ms_per_frame_saturated 612.48 -> 214.49 (-64.97%) at rel-L2 0.000e+00
---

# Oasis-500M on 1x B200 — bring-up, baseline, profile, and two accepted candidates

**VERDICT: WIN.** The ENABLE bar is met in full and the stretch bar (>=5%) is
exceeded by an order of magnitude, bit-identically. The branch is
`owner_review` only — this is a `protected_infrastructure` change class and
`orchestrate/guard.py` refuses it by construction, exactly as TASK §0 predicted
(§10).

---

## 1. Environment and the owner-verified starting state

`python scripts/probe_vendor_env.py --require --out
runs/oasis500m-b200-bringup/vendor-env.md` → exit 0. torch 2.11.0+cu130, CUDA
13.0, NVIDIA B200 sm_100, python 3.12.13, conda env `sglang`; einops 0.9.0dev,
timm 1.0.16, torchvision 0.26.0+cu130. **No package was installed or upgraded.**

TASK §1 reproduced once, on the leased GPU only (`CUDA_VISIBLE_DEVICES=0`):

```bash
cd /mnt/OS-oKqEXySb<home>
python generate.py --oasis-ckpt $ANE_MODEL_DIR/oasis500m.pt \
  --vae-ckpt $ANE_MODEL_DIR/vit-l-20.pt \
  --num-frames 40 --ddim-steps 10 --n-prompt-frames 1 --output-path .../ref40.mp4
# 39 frames in 47.4 s; "no video writer; frames saved to ....frames.pt"
```

Reference checkout pinned at `f59deef2c019` with the two documented vendor
patches present (`generate.py`, `utils.py`; `.orig` beside each). **No further
vendor edits were made.** The torchvision-0.26 `write_video` fallback is the only
reason `generate.py` emits a `.frames.pt` — and that is what made §3's
cross-check possible without touching the reference at all.

Checkpoints pass the contract's byte-size pins (`oasis500m.pt` 2,431,873,914;
`vit-l-20.pt` 917,056,274); `omoe/loader_oasis.py` enforces them on every load.

**What upstream's `strict=False` was hiding.** `generate.py:35` loads the DiT
non-strictly. Reported rather than swallowed: **34 missing keys, 0 unexpected** —
all of them `blocks.{0..15}.{s,t}_attn.rotary_emb.freqs` plus the two top-level
`{spatial,temporal}_rotary_emb.freqs`. These are `nn.Parameter`s that
`RotaryEmbedding.__init__` computes analytically (`learned_freq=False`), so the
checkpoint legitimately omits them and the constructor supplies them — benign,
but it is exactly the class of thing that silently produces a wrong oracle, so it
is stated. The VAE loads **strict=True, 0 missing, 0 unexpected**. 607,943,792
DiT params (fp32) + 229,246,160 VAE params.

---

## 2. What was built

| file | role |
|---|---|
| `omoe/loader_oasis.py` | size-pinned checkpoint load, reference import, provenance. No heavy module-scope imports — `python -m omoe.smoke` stays CPU-only and PASSES |
| `omoe/model_oasis.py` | frozen eager oracle rollout + candidate dispatch seam |
| `omoe/gate_oasis.py` | acceptance gate; prints exactly one `^(GATE\|CONTROL) (PASS\|FAIL)` line |
| `omoe/gate_oasis_ref.py` | bootstrap cross-check vs the untouched reference; **not** an acceptance authority |
| `omoe/bench_oasis.py` | `ms_per_frame_saturated`, median of 5, CUDA-event timed, round-blocked A/B, profile ledger |
| `orchestrate/gate_registry.py` | +1 additive `GATES` entry |
| `orchestrate/guard.py` | +1 additive `MODEL_SPECS` entry |

**The reuse decision, stated plainly.** The DiT and VAE are upstream
`open-oasis` `nn.Module`s, loaded through a revision-pinned loader and never
retyped — the same trade `orchestrate/guard.py` already records for Wall-OSS.
What this repo *wrote*, and therefore what is frozen, is the diffusion-forcing
**rollout**: noise stream, alpha schedule, timestep/action construction, window
slice, DDIM update, VAE encode/decode. Frozen symbols: `OasisRollout.
{alphas_cumprod, pinned_noise, encode_prompt, forward_eager, rollout, decode}`.

Candidates live entirely behind `rollout(forward=...)` and
`enable_candidate`/`disable_candidate`, so both arms share identical DDIM
arithmetic and identical pinned noise: the gate compares denoiser to denoiser.

**Noise pinning (TASK §4).** `generate.py` draws one `torch.randn` per frame from
the *default* CUDA generator seeded at `generate.py:27-28`. Nothing between those
draws consumes CUDA RNG (eval mode, no dropout, deterministic VAE `.mean`), so
`pinned_noise` seeds once and draws the whole sequence up front, handing both
arms the same list of tensors. That this reordering is exactly equivalent is not
asserted — it is **measured**: §3 is bit-identical to a reference run that draws
interleaved.

---

## 3. The oracle vs the untouched reference (TASK §5) — the honesty number

The oracle is **bit-identical to `open-oasis/generate.py`**, run unmodified as a
subprocess, over a full 40-frame autoregressive rollout:

```
$ python -m omoe.gate_oasis_ref --num-frames 40
decoded uint8 frames (40, 360, 640, 3): 0/27648000 bytes differ (0.000%), max |delta| = 0/255
per-frame rel-L2: first 0.000e+00, last 0.000e+00, worst frame 0 0.000e+00
  PASS  omoe oracle vs open-oasis rel-L2: 0.000e+00 over n=27648000 (bar 8.000e-03)
  PASS  omoe oracle vs open-oasis cosine: 1.001e+00 over n=27648000 (bar 9.990e-01)
HF BOOTSTRAP PASS
```

**0 of 27,648,000 decoded bytes differ.** No hook, no monkeypatch, no shared
in-process state: `generate.py` ran in its own process and wrote its own
`.frames.pt`; this module then ran the omoe oracle and decoded through the same
VAE.

**What this number does and does not adjudicate — stated so it cannot be
misread.** Because the DiT and VAE are upstream's own modules, this is *not*
evidence that a re-implementation of the DiT is correct; no such
re-implementation exists. It adjudicates the layer this repo actually wrote, and
that is where the bring-up risk lived: had the noise pre-draw, the
`t_ctx`/`t_next` construction, the `alpha_next[:, :-1] = 1` special case, the
`start_frame` slice, or the action window been wrong by one, a 40-frame
autoregressive rollout would have amplified it into visible garbage rather than a
rounding difference. The `runs/llama31-8b-b200-bringup` failure this check exists
to prevent — reporting candidate-vs-my-own-new-oracle — is structurally
impossible here: the comparison target is a separate process running code this
branch never touched.

---

## 4. Where the acceptance bar comes from (TASK §4)

Measured on this box rather than assumed (`gate_oasis.py --calibrate`):

| quantity | rel-L2 |
|---|---|
| oracle rerun, same process, same seed (the noise floor) | **0.000e+00** |
| oracle seed 0 vs seed 1 (a genuinely different trajectory) | **6.619e-01** |
| the negative control the gate must convict | **6.700e-01** |
| **bar adopted** | **8.000e-03** (cosine 0.999) |

The floor is exactly zero and a real divergence lands at ~0.66, so the repo's
existing VLA values sit ~80x below any real divergence and infinitely above the
noise floor. That makes 8e-3 an auditable choice here rather than an inherited
one. Both accepted candidates score 0.000e+00, so the bar is not load-bearing for
them; it exists for a candidate that trades exactness for speed — and §6 shows it
doing exactly that job.

**Gate stages** (one model load): (1) candidate-vs-oracle latent rel-L2 + cosine,
the authority; (2) worst *single-frame* rel-L2, so late drift cannot hide inside a
whole-trajectory norm; (3) decoded uint8 agreement; (4) oracle rerun
bit-identical, which is what proves the pinned noise pinned anything; (5) no
parameter tensor mutated by the seam; (6) the run actually reached
saturated-window frames, so a graph candidate cannot pass without being executed.

```
$ python -m omoe.gate_oasis
  [1] PASS  candidate(graph) vs oracle latents: rel-L2 0.000e+00 (bar 8.000e-03), cosine 1.000000 (bar 0.999)
  [2] PASS  worst single-frame rel-L2 0.000e+00 (bar 8.000e-03)
  [3] PASS  decoded uint8 frames: 0/24883200 bytes differ (0.0000%), rel-L2 0.000e+00
  [4] PASS  oracle rerun is bit-identical (rel-L2 0.000e+00)
  [5] PASS  candidate seam left all 302 parameter tensors untouched
  [6] PASS  exercised 5 saturated-window frames (i >= 31) of 36
GATE PASS

$ python -m omoe.gate_oasis --negative-control     # off-by-one spatial rotary position
  [1] off-by-one rotary control: gate said FAIL — correctly REJECTED
      (rel-L2 6.700e-01 vs bar 8.000e-03, cosine 0.752183)
CONTROL PASS — the gate convicts a broken denoiser.
```

---

## 5. Evidence: the wall ledger (before any optimization)

`python -m omoe.bench_oasis --profile --profile-at saturated`, 3 saturated frames
= 30 denoiser forwards per arm. Absolute wall is profiler-inflated; the structural
columns and the within-arm wall-vs-busy comparison are the signal.

| arm | wall ms/frame | GPU busy | wall − busy | launches /forward | host scalar reads /forward |
|---|---|---|---|---|---|
| oracle | 1058.64 | 236.98 | **821.65 (78%)** | 2447 | **34** |
| const_tables | 871.03 | 231.70 | 639.33 (73%) | 2206 | 2 |
| graph | 223.34 | 222.38 | **0.97 (0.4%)** | 2209 | 2 |

**The rollout was host-bound, and the ledger now closes.** 78% of the oracle's
profiled wall was host-side gap; after capture it is 0.4%. Per
`fixed-contract-vla-megagraph-ladder`'s stopping rule the launch-only ceiling is
exhausted, and further graph-boundary coarsening is not indicated.

Of the oracle's 34 host scalar reads per forward, **32 are genuine device→host
syncs**: `rotary_embedding_torch.RotaryEmbedding.forward` probes its own freq
cache with `self.cached_freqs_seq_len.item()` on a CUDA buffer, and temporal
attention hits it twice (q and k) in each of 16 blocks. That is 320 pipeline
drains per frame and ~541k over a 200-frame rollout, every one for a cache that
then hits. The residual 2 are CPU-tensor reads in the rollout's
`torch.full(..., noise_range[k])` and are not syncs.

*Counting note, since an earlier draft of this bench got it wrong:*
`Tensor.item()` records **both** `aten::item` and the `aten::_local_scalar_dense`
it dispatches into, so summing the pair double-counts every call. The first
ledger reported 68; the corrected metric counts the sync primitive alone and
lands on 32 + 2, matching the source-level prediction exactly.

**Where the device time actually goes** (graph arm, GPU busy 222.38 ms/frame):

| bucket | GPU ms/frame | launches/forward |
|---|---|---|
| copy_cast | 104.24 | 1264 |
| elementwise | 76.60 | 741 |
| gemm | 41.42 | 198 |
| other | 0.13 | 6 |

GEMM is **19%** of device time. ~2200 kernels per forward for ~3.7 TFLOP of work
means the remaining cost is per-kernel overhead across thousands of tiny
elementwise/copy kernels (`rearrange`, `chunk`, `.contiguous()`, the `cat` inside
`apply_rotary_emb`, autocast's fp32→fp16 weight casts), not arithmetic. That is
what motivated candidate 3 — and what candidate 3 failed to collect.

---

## 6. Candidates (3 of 3 spent), each independently gated

### Candidate 1 — `const_tables` · **ACCEPTED, bit-identical**

Hoist three per-call rebuilds of loop-invariant constants into tables built by
calling the *original* callables once: the temporal rotary freq table (removes the
32 syncs); the spatial axial freqs (`get_axial_freqs` cannot cache at all for
`freqs_for="pixel"` — `forward`'s `should_cache` excludes it — so it rebuilds from
`linspace`/`einsum`/`broadcast_tensors` in all 16 blocks of every forward); and
`TimestepEmbedder`'s sinusoid vector (built on CPU, then copied to device every
forward).

Installed as **instance-attribute shadows** (`obj.__dict__[name]`), which leaves
the registered submodule graph untouched, keeps one copy of the weights, and is
exactly reversible — so one process can run both arms and the A/B can flip arms
every round instead of every process.

Falsifiable claim: *bit-identical, and it removes all 32 per-forward device
syncs.* Both held — gate rel-L2 **0.000e+00**, host scalar reads 34 → 2.

Its real value is categorical rather than incremental: `.item()` and an unpinned
H2D copy are **both illegal inside CUDA graph capture**, and each raised a hard
error before this landed. It is a prerequisite for candidate 2, not a rival.

### Candidate 2 — `graph` · **ACCEPTED, bit-identical**

CUDA-graph capture of the whole DiT forward at the saturated window shape
`(1, 32, 16, 18, 32)`. `start_frame = max(0, i + 1 - 32)` makes every step with
`i >= 31` shape-identical — the fixed contract `iterative-denoise-graph-replay`
requires. Warm up on a side stream, capture into a private pool, then `copy_` in /
replay / read out. The ramp keeps the eager (const_tables) path rather than
spawning 31 throwaway graphs.

Falsifiable claim: *if the loop is launch-bound, replaying identical kernels is
bit-identical and large.* Both held — rel-L2 **0.000e+00**, and see §8.

Two hazards worth recording: exactly **one** graph is captured (the known
multi-graph pinned-buffer aliasing class); and shadows + graph are cached together
per variant, because rebuilding the tables when an arm is re-enabled would let the
originals be collected while the replayed kernels still hold baked pointers to
them.

### Candidate 3 — `compile` (TorchInductor under replay) · **REJECTED by the gate → STOP**

By the §5 ledger this was the right next lever: the host gap was closed and 81% of
remaining device time was elementwise/copy across ~2200 kernels — exactly the
conditions under which `torch-compile-fusion-reopens-graph-replay-stop` says
fusion composes with replay.

It failed the gate:

```
$ python -m omoe.gate_oasis --variant=compile
  [1] FAIL  rel-L2 8.573e-03 (bar 8.000e-03), cosine 0.999963
  [2] FAIL  worst single-frame rel-L2 4.215e-02 at frame 35 (bar 8.000e-03)
  [3] PASS  decoded uint8 frames: 276842/24883200 bytes differ (1.1126%)
GATE FAIL
```

**The mechanism is the workload's shape in time, not its kernels.** A denoise
rollout eats its own output: frame `i`'s latent is frame `i+1`'s initial
condition. Inductor's per-op rounding differs from eager (it keeps intermediates
in fp32 where the reference rounds at each op boundary), and that difference is
not a fixed error but a perturbation to a dynamical system that then runs for
another 1,690 forwards. The signature is unambiguous: **the worst frame is the
last frame**, and the whole-trajectory norm (8.573e-03) *understates* the defect
~5x relative to the worst step (4.215e-02), because it divides by all the early
frames that had not diverged yet.

The bar was **not** moved to admit it. It sits 7% over an 8e-3 bar — precisely the
situation in which moving a bar converts an acceptance gate into a rubber stamp.

Timing, honestly: the compiled arm measured 522.57 ms/frame against the graph
arm's 444.15 in the gate's own timing stage, but those were separate processes and
~20% cross-process drift was observed on this box, so that comparison is too
coarse to call a regression. No round-blocked A/B was spent on it — once the gate
rejects a candidate, its speed stops being the question.

**STOP. What would reopen it:** a per-frame error bound that stays *flat* rather
than rising with frame index, measured on a rollout at least as long as production
(200 frames); or a fusion scope restricted to sites provably outside the feedback
path. Not a wider bar.

---

## 7. The ramp/saturated 3x, measured rather than assumed (TASK §2)

TASK flagged a ~3x per-frame gap between the ramp (`i < 31`, *growing* windows) and
the saturated region, called it unexplained, and asked for a measurement.

**It is first-touch cost per distinct shape, and it is entirely an artifact of a
cold process.** `--warmup 0`, same process, consecutive repeats:

| | ramp (i<31) | saturated (i>=31) | ratio |
|---|---|---|---|
| repeat 0 (cold) | 2301.75 ms/frame | 832.08 ms/frame | **2.77x** |
| repeat 1 (warm) | 724.29 ms/frame | 727.44 ms/frame | **1.00x** |

Same shapes, same code, same order — the second pass erases the effect completely.
The ramp walks T = 2, 3, ... 32 and pays cuDNN/cuBLAS plan selection,
caching-allocator first touch, and a rotary freq-cache miss once per new sequence
length; a 39-frame reference run charges all thirty of those to the ramp because it
never revisits them. The window *size* explains none of it — the inversion that
looked like a finding is a warm-up artifact.

Two consequences, both acted on. The bench prewarms **every arm** before any timed
round (a session-cold first arm would charge that whole ladder to whichever arm ran
first, in the direction that looks like a win). And the ramp is reported beside the
metric, never averaged into it — averaging a cold ramp into steady state is how
"~154 ms per forward" gets published for a step that costs 59.7 ms warm.

Filed as `recipes/growing-window-ramp-cost-is-first-touch.md`.

---

## 8. The contract measurement

```bash
python -m omoe.bench_oasis --ab oracle,const_tables,graph \
  --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2 --warmup-frames 36
```

Round-blocked in a single process (each round runs all three arms, so drift lands
on all of them), median of 5, CUDA-event timed per frame. `ms_per_frame_saturated`
covers `i >= 31` only = 169 frames x 10 = **1,690 identical-shape DiT forwards per
repeat**.

| arm | **ms_per_frame_saturated** | per denoiser forward | rounds min–max (span) | budget 2% / 5 ms |
|---|---|---|---|---|
| `oracle` — the frozen eager anchor | **612.48** | 61.25 ms | 595.79–616.38 (20.59) | 12.25 → **FAIL** |
| `const_tables` | 501.33 | 50.13 ms | 497.74–505.62 (7.87) | 10.03 → OK |
| **`graph`** | **214.49** | 21.45 ms | 214.47–214.53 (**0.06**) | 5.00 → OK |

Paired, per round (same process, round-blocked, so drift hits every arm equally):

| pair | per-round Δ% | median | consistent sign |
|---|---|---|---|
| oracle → const_tables | 17.48 · 18.25 · 16.46 · 18.11 · 17.97 | **+17.97%** | 5/5 |
| const_tables → graph | 57.22 · 57.16 · 56.91 · 57.33 · 57.58 | **+57.22%** | 5/5 |
| **oracle → graph** | 64.69 · 64.97 · 64.00 · 65.06 · 65.20 | **+64.97%** | 5/5 |

> **`ms_per_frame_saturated` 612.48 → 214.49 (−64.97%, 2.856x), at rel-L2 0.000e+00.**
> Per denoiser forward: **61.25 → 21.45 ms**, over 1,690 forwards per repeat.

Independent replicate (the retained `--warmup 1` run): 597.28 → 214.50 = **−64.09%**
(2.785x), also 5/5 same-sign. The two runs agree to within 0.9 pp. Note the
`graph` arm reproduces to **214.49 vs 214.50 ms across two separate processes**.

Ramp (reported beside, never averaged in): oracle 607.72, const_tables 497.11,
graph 500.69 ms/frame — `graph` keeps the eager ramp by design, so its ramp
tracks `const_tables` and its ramp/saturated ratio is 2.33x purely because the
saturated half got faster.

**The noise budget, honestly.** Both candidate arms meet the declared 2%/5 ms
budget; **the baseline arm does not** (span 20.59 = 3.4%), so `bench_oasis` exits
nonzero with `BENCH INVALID`. That is reported rather than suppressed — and the
reason is the finding itself. The oracle arm spends 78% of its wall host-side
(§5), so it inherits host scheduling jitter from a shared box; the `graph` arm
removed that dependence and its span is **0.06 ms (0.03%), ~340x tighter**. The
metric's own noise was a symptom of the bottleneck. Raising warmup from 1 to 2
brought `const_tables` inside budget (span 13.60 → 7.87) but not `oracle`,
confirming the residual is contention rather than warm-up.

The conclusion is safe regardless: the effect is **~19x the worst observed
baseline span**, all 5 rounds agree in sign in *both* independent replicates, and
the comparison is paired within-round rather than across processes.

**Regressions: none.** The ramp region is unchanged for both accepted candidates
(they keep the eager ramp path); correctness is bit-identical rather than merely
within bar; no parameter tensor is mutated; the oracle path stays reachable and
unchanged (`--path oracle`), and `disable_candidate()` restores it exactly.

**On `default_on: false`.** This family has no tip or serve path yet, so there is
no default to flip: the only entry points are the gate and the bench. The
candidate is opt-in through `enable_candidate("graph")` / `--path graph`, and
`omoe/gate_oasis.py` already gates `graph` as its default variant — while
`omoe/bench_oasis.py` deliberately defaults to `--path oracle` so the baseline
always has to be named explicitly. Promoting `graph` to a family default is an
owner call on a branch that already requires owner review (§10.1), so it is not
claimed here.

---

## 9. Recipe outcomes

- **`iterative-denoise-graph-replay` = HELD.** Its core mechanism transferred
  intact from sm_87 flow-matching to sm_100 diffusion-forcing. Its stated failure
  mode — *"a step with a genuine per-step host-sync is not replayable until the
  sync is removed"* — was not a footnote here but the gating obstacle: capture
  raised a hard error until candidate 1 landed. Its discriminator also held: a
  large speedup from replaying identical kernels *is* the launch-bound proof.
- **`per-call-orchestration-cache-fixed-contract` = HELD**, and its caution was
  worth more than its estimate. It says build-once-reuse for invariants is free but
  small (~1.5%) *unless orchestration dominates the wall*, and to measure that
  share first. Here the share was enormous (78% host gap), so the same mechanism
  returned ~17% standalone rather than ~1.5% — the recipe's conditional was the
  load-bearing part.
- **`prefill-bucket-graph-capture` = HELD** for the half that applies: capture a
  fixed-envelope region when there is a large wall-vs-GPU-busy gap, keep an eager
  toggle for A/B, exclude capture warmup from steady-state timing. Its *bucketing*
  half was deliberately declined — the 31 ramp shapes are warm-amortized (§7), so
  bucketing them would spend graphs on a cost one warmup pass already removes.
- **`adarms-modulation-table-precompute` = NOT_APPLICABLE.** Oasis does have adaLN
  modulation, but the recipe's precondition is that `cond[i]` depends only on the
  frozen step schedule. Here `c = t_embedder(t) + external_cond(actions)` also
  depends on the per-frame *action window*, so any table would have to be rebuilt
  every frame — reducing to the same projections it was meant to hoist. The only
  remaining variant (batching the 10 steps into one GEMM) trades bit-identity for
  the ~1 ULP M=1-vs-M=N difference the recipe itself warns about, which §6's
  compounding-drift result says this target amplifies.
- **`fixed-contract-vla-megagraph-ladder` = HELD**, as a *stopping* rule. Its
  "wall vs GPU busy is the discriminator; stop when it closes" is what ended the
  graph work at 0.97 ms of 223.34 rather than pushing on to capture the whole
  10-step DDIM loop, and its R12 result ("one launch is a topology descriptor, not
  an optimization objective") is why that was never attempted.

New recipes filed: `host-constant-hoist-unblocks-denoise-capture` (WIN),
`growing-window-ramp-cost-is-first-touch` (CONDITIONAL),
`autoregressive-rollout-compounds-fusion-drift` (ANTI).

---

## 10. Deviations, blockers, and what an owner must decide

1. **`orchestrate/guard.py` FAILS this branch, as designed.** Every violation is
   either a *new* judge file (`omoe/{bench,gate,gate_oasis_ref,loader}_oasis.py`,
   `omoe/model_oasis.py`) or one of the two *declared, additive* registry edits.
   TASK §0 states this is a Stage-1 bootstrap exception: a family's gate cannot be
   registered before the family exists. **No automatic integration is claimed —
   this branch is `owner_review`.**
2. **One file beyond the declared `source_change_paths`:**
   `omoe/gate_oasis_ref.py`. TASK §5 required a cross-check against the reference;
   `omoe/hf_crosscheck.py`'s own header documents `gate_<fam>_hf.py` as the pattern
   for exactly this, and `omoe/gate_llama_hf.py` is the precedent. Folding it into
   `omoe/gate_oasis.py` would have put a non-authority verdict inside the
   acceptance module. It is deliberately **absent** from `GATES`, so it cannot
   become an acceptance authority. Flagged for owner review.
3. **`worker_handoff` is blocked by a defect in the dispatched contract, not by
   this work.** `.task-contract.json` carries `policy.direction_id: null` together
   with `policy.direction_policy_version: 1`.
   `orchestrate/campaign/direction_outcome.py` then requires RESULT's
   `direction_id` to be simultaneously **non-empty** (lines 46-48) and **equal to
   `""`** (lines 49-56) — unsatisfiable for every possible value. Verified
   empirically:

   ```
   HANDOFF BLOCKED: RESULT direction_id 'probe' does not match TASK direction_id ''
   ```

   This is a consequence of the same Stage-1 exception: TASK.md declares
   `direction_policy_version: 1` but no `direction_id`, and the dispatcher that
   enforces that pairing (`dispatch.py:264-265`, plus the `set-direction`
   requirement in `docs/TASK-CONTRACT.md`) was bypassed by construction.

   It is **not worker-fixable**: `orchestrate/**` is whole-file protected;
   `.task-contract.json` and `TASK.md` are orchestrator-owned; and
   `tasks/oasis500m-b200-bringup.md` is absent from this minimal-substrate worktree,
   so the contract cannot legitimately be recompiled either. Editing any of them to
   turn the check green would be precisely the self-validation this repo exists to
   prevent, so none of them were touched.

   **Owner fix (one line):** register a direction and set `direction_id` in TASK.md
   front matter (e.g. `oasis-launch-bound-graph-replay`), or set
   `direction_policy_version: 0` for Stage-1 bootstraps. Every other handoff check
   is green — verified individually in §11.
4. **Bench noise.** The first median-of-5 (`--warmup 1`, retained as
   `contract-median5-warmup1.json`) tripped the declared 2%/5 ms budget on the two
   host-bound arms, driven entirely by round 0. It was re-run with `--warmup 2` per
   §7's own prescription; both runs are retained and agree.
5. No vendor package was installed, upgraded, or patched, and no edit was made to
   the `open-oasis` reference beyond the two pre-existing owner patches.
6. Only `CUDA_VISIBLE_DEVICES=0` was ever used; no other GPU was inspected or
   selected.

---

## 11. Handoff check status

```
$ python -m orchestrate.campaign.worker_handoff --slug oasis500m-b200-bringup
HANDOFF BLOCKED: RESULT direction outcome missing: direction_id
```

Every sub-check was then run individually. **Six of seven pass; the seventh is
the unsatisfiable contract field from §10.3, not a property of this work:**

| check | status |
|---|---|
| HEAD ahead of `.task-base` | **PASS** — 3 commits, `269e4756d9e2..2c7cd9cbcfae` |
| artifact boundary (RESULT.md / `runs/**` uncommitted) | **PASS** — worker commit contains only worker-owned paths |
| worktree source inputs clean | **PASS** |
| GPU lease matches | **PASS** — `CUDA_VISIBLE_DEVICES='0'` |
| `recipe_outcomes` bind all 5 TASK `recipe_ids` | **PASS** |
| RESULT.md final-line marker | **PASS** — exact |
| direction outcome | **BLOCKED** — see §10.3 |

`RESULT.md` and every `runs/**` artifact are left present but **untracked**; none
was `git add -f`'d, moved, or deleted. `orchestrate/guard.py` fails by design
(§10.1) and the branch is `owner_review`.

---

## 12. Reproduce

```bash
export ANE_MODEL_DIR=/mnt/OS-oKqEXySb<home>
export TMPDIR=/mnt/OS-oKqEXySb<repo>/tmp
export CUDA_VISIBLE_DEVICES=0
conda activate sglang

python -m omoe.smoke                             # CPU-only, PASS
python -m omoe.gate_oasis_ref --num-frames 40    # oracle vs untouched reference
python -m omoe.gate_oasis                        # GATE PASS
python -m omoe.gate_oasis --negative-control     # CONTROL PASS
python -m omoe.bench_oasis --ab oracle,const_tables,graph \
  --num-frames 200 --ddim-steps 10 --repeats 5 --warmup 2
```

TASK-DONE oasis500m-b200-bringup
