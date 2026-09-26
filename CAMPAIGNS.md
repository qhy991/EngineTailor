# CAMPAIGNS — the cell-status ledger (EXPERIMENT §5c A4)

This file *executes* EXPERIMENT.md §3: a campaign stops when its cell's status
flips here, with a dated closure argument citing EXPERIENCE.md evidence. Agents
propose status changes; **only the owner opens or reopens a cell.** Dispatch is
legal only for OPEN cells, against ELIGIBLE items in [BACKLOG.md](BACKLOG.md).

Statuses: **OPEN** · **CLOSED-ROOFLINE** (§3.2) · **CLOSED-PARITY** (§3.1,
anchor/SLA met) · **CLOSED-SATURATION** (§3.3, 3 cycles < 5%) · **PARKED**
(blocked or owner-deprioritized; not a §3 closure).

Last reviewed: 2026-09-26 (owner requested a bounded Qwen3-0.6B / Apple M2
one-command method reproduction as cell 21. The earlier local rehearsal is
advisory after the repository refactor; this source must be requalified).
Last reviewed: 2026-09-09 (owner opened cell 20 GLM-5.2-FP8 / 8x B300-M3 / omoe
native B=1 engine at 1K and 10K input; SGLang and vLLM are excluded entirely, the
prior BS=128/32K cell-16 checkpoint does not transfer because every decode GEMM is
M=1 here, and workers run as KerSor episodes on Claude opus-5 under gpu-infra
leases).
Last reviewed: 2026-07-29 (owner opened cell 15 wall-oss-0.5 / Thor FP8 via omoe;
mizar-robo PRDs = metric anchors only, no code copy).
Last reviewed: 2026-08-11 (cell 18 mixed-input owner correction independently
closed: exact SM100 registry plus T16/T32 GPU2 probes falsify the omitted
per-tensor callable; its dispatch-verifier defect remains immutable, no source
merged, and the broader cell remains OPEN).
Last reviewed: 2026-08-11 (cell 18 add/RMSNorm v3 independently verified STOP;
the item is PARKED with an owner-only reopen trigger and the table remains OPEN
pending confirmation of the saturation proposal below).
Last reviewed: 2026-08-11 (owner superseded that pending cell 18 closure and
reopened exactly one add/RMSNorm v4 attempt: public observable storage identity
replaces the rejected inference-mode private-view guard; no adjacent direction
or acceptance relaxation is authorized).
Last reviewed: 2026-08-04 (owner opened cell 16 FLUX.1 VAE decoder / B200 /
fixed-shape BF16 decode-only @1024; 2048 and quant remain separate/out of scope).
Last reviewed: 2026-08-11 (owner opened cell 17 Kimi-K3 / B200 / pinned
SGLang SiTU operator; MXFP4 weight g32 and MXFP8 activation g128 remain
distinct target facts, and local evidence is operator-only).
Last reviewed: 2026-08-23 (imported the terminal Qwen3.5-2B / Apple M2
llama.cpp/Metal campaign as cell 19; its historical local ledger used cell 17
before that number was allocated to Kimi-K3 on canonical main).
Last reviewed: 2026-07-30 (owner continued cell 15 for exactly one read-only
`c354103` Thor BF16 source-pin requalification; campaign budget 16→17).
Last reviewed: 2026-07-28 (owner continued Qwen/Llama serve-c16 mechanism
campaigns under fresh successor managers and authorized profile-gated,
scenario-specific megakernel leaves; cells 9 and 10 remain OPEN).
Last reviewed: 2026-07-24 (Mac/MLX M2V recovery registered after owner-landed
exact-v2/quiescence infrastructure; cell 12 remains OPEN with no authoritative
product denominator until that read-only task passes).
Last reviewed: 2026-07-23 (frontier campaign closed: B32s WIN; S1c/B30/B35 STOP).
Last reviewed: 2026-07-23 (owner opened cell 10 pi05/Orin latency; cell 9 serving-c16 still OPEN).

---

## Cell table

| # | cell (model / hw / workload) | status | one-line why |
|---|---|---|---|
| 21 | Qwen3-0.6B / Apple M2 10c / **MLX B=1 512→128 local reproduction** | **OPEN** (owner 2026-09-26) | Requalify the `public` BF16 baseline on current source through one independent campaign task, then profile and close if no measured ≥5% product-path lever exists. On the prior source, the M1-derived `metal-qk-norm-rope` default failed the M2 gate (123/128), while `public` passed 127/128; that verdict does not automatically transfer across the refactor. |
| 20 | GLM-5.2-FP8 / 8x B300 (M3) / **omoe native engine, B=1 decode @1K+10K** | **OPEN** (owner 2026-09-09) | Port GLM-5.2 **into omoe** as a standalone engine — no SGLang/vLLM dependency as candidate, ABI donor, or anchor. omoe's own eager reference is the oracle and its first correct board is the baseline. M1 correctness -> M2 fusion -> M3 megakernel. TPOT primary, TTFT must not regress; 1K and 10K promote independently (`index_topk=2048` makes them different code paths) |
| 19 | Qwen3.5-2B Q4_K_M / Apple M2 / **llama.cpp Metal B=1 decode** | **PARKED** (terminal import 2026-08-23) | Exact Q4 reached 1.026709x and F32 SwiGLU 0.999523x, both 3/6; no candidate cleared the frozen 5% + 5/6 bar, combined headroom was below bar, and defaults stayed unchanged |
| 18 | Qwen3.5-122B-A10B-FP8 / 1x B200 / **native post-32768 B16+B32 graph decode** | **OPEN** (v4 exhausted; closure proposed 2026-08-11) | Accepted composition remains 1118.093 tok/s; the sole public-storage add/RMSNorm attempt is PARKED after an abrupt first-capture exit, no ELIGIBLE item remains, and CLOSED-SATURATION still requires owner confirmation |
| 17 | Kimi-K3 / B200 / **pinned-SGLang SiTU operator, MXFP4w g32 + MXFP8a g128** | **OPEN** (owner 2026-08-11) | First lawful task is read-only ABI/capture evidence; no performance candidate before real prefill/decode rows are cited and frozen |
| 16 | FLUX.1 VAE decoder / B200 / **BF16 B=1 fixed-shape decode-only @1024** | **OPEN** (owner 2026-08-04) | Accepted `torch.compile` tip 24.2932 ms; improve `vae_decode_ms` by ≥5% or ≥1 ms under the frozen continuous gate |
| 15 | wall-oss-0.5 / Thor SM110 / **omoe FP8 B=1 e2e** | **OPEN** (owner 2026-07-29) | Target ~70–72 ms FlashRT/mizar tip class; gate_walloss + FP8 vs BF16 cos floors; **no mizar-robo code copy** |
| 14 | qwen3-0.6b / Apple M1 Pro 14c / **MLX B=1 residual latency** (ASSISTED) | **OPEN** (owner continuation 2026-07-29) | M4QK verified/merged WIN at 626 dispatches; M4QR tests one distinct post-QK residual/RMSNorm composition with a newly calculated 626→399 mechanism and 5.98% conservative product headroom |
| 13 | pi05 / Jetson Orin / omoe native port (B=1 e2e) | **OPEN** (owner 2026-07-23 corrected) | Port Pi05 **into omoe**; mizar-robo = external anchor only. Prior mizar-tip campaign paused |
| 1 | qwen3-4b / B200 / B=1 decode latency (**H1 cell**) | **CLOSED-PARITY** | 2.79 ms/tok gate metric, ahead of on-box SGLang (3.09–3.56); decode-GEMM STOP recorded; host-sync closed |
| 2 | qwen3-4b / B200 / B=1 prefill PP@4k/8k | **OPEN** (owner reopen 2026-07-22) | SLA vs SGL still cleared (B28); reopen is **absolute** PP ceiling — B32 qknorm/rope/KV fuse + B33 norm→quant fold / gate_up DG re-score |
| 3 | qwen3-4b / B200 / batched prefill B≥16 | **OPEN** | bf16 B16×512 **~48.5–50.1 ms**; fp8 DeepGEMM **~33.7 ms** ahead of SGL ~39.5; residual = non-GEMM / B29+ |
| 4 | qwen3-4b / B200 / batched distinct decode B=16/64 | **CLOSED-PARITY** | B=16 gap closed (vllm-decode-gap WIN); B=64 SLA cleared short, long within ~1% (sub-bar) |
| 5 | qwen3-4b / B300 / mixed | **PARKED** | superseded by amendment A3 (anchors back on B200); last gap ~7% vs vLLM; reopen = owner + box |
| 6 | qwen3.5-2b / RTX 5070 / decode throughput (ASSISTED) | **OPEN** (parity goal MET) | ollama beat; Board B tip vs SGL fp8 @4k **~4.6%** behind (2026-07-24 re-anchor; was ~1.2% on 07-22); bf16≈SGL-bf16 parity; residual = weight HBM / mixed lm_head fp8; STOP bf16 GEMV/megakernel |
| 7 | qwen3.5-2b / RTX 5070 / prefill PP (ASSISTED) | **OPEN** | B200 migrate wave: fp8-role-select **SHIP** (auto gate_up **1.136×** opt-in); DeepGEMM/SGL-fuse/FA4/merged-QKV **STOP** on sm_120+partial RoPE; tip default still bf16 |
| 8 | llama-3.1-8b / B200 / B=1 PP+TG (VibeServe Scenario A) | **CLOSED-PARITY** | TG 4.402/4.506 vs SGL 4.385/4.490; **PP now ahead** 43.97/94.47 vs SGL 45.25/100.85 (0.97×/0.94×) after 3 fusions; no >=1 ms lever |
| 9 | qwen3-4b / B200 / **OpenAI serve c16** (VibeSys protocol) | **OPEN** (owner continuation 2026-07-28) | current tip 2882.1 vs SGLang 5579.2 tok/s; 52.5% wall is eager prefill and 70.8% of admit groups are G=1; QS5 is ELIGIBLE |
| 10 | llama-3.1-8b / B200 / **OpenAI serve c16** (VibeSys protocol) | **OPEN** (successor budget ended 2026-07-28) | LS18R merged +7.116%; LS19 valid tip is 3464.8 vs 4171.2 (0.83065×); LS21 was `BENCH_INVALID`, so no closure proposal or eligible next item |
| 11 | qwen3-4b / B200 / **native assemble+fuse** (Phase-2 `tpot`) | **OPEN** (owner 2026-07-25) | Predecessor native-engine done (9 ENABLEs); assemble merged torch-free ops + multi-op fuse toward decode |
| 12 | qwen3-0.6b / Apple M1 Pro 14c / **MLX B=1 local decode** (ASSISTED) | **CLOSED-SLA** (owner-directed 2026-07-25; shipping default flipped w8-scoped → w8-lmhead native same-day) | 15.710 → **11.117 ms/token (89.95 tok/s)** on the w8-lmhead native default (this gate session; synchronized candidate bench 11.935), beating the Ollama q8_0 anchor on both conventions with GATE PASS **127/128 + B4 64/64** + split-prefill 2/2 + Paris and the control convicted (0/128 + 0/64) — strictly better than the scoped default it replaces (126/128 + 63/64, 11.991); no remaining ≥1 ms gate-safe lever |

---

## Closure arguments (dated; cite the ledger)

**Cell 19 — PARKED (terminal import 2026-08-23).** The historical campaign
`qwen35-2b-m2-llamacpp-omoe` was executed on Apple M2 before canonical main
allocated its then-local cell number 17 to Kimi-K3; this import assigns the
distinct workload to cell 19 and leaves the immutable campaign evidence
unchanged. Exact Q4 and F32 SwiGLU both passed same-quant correctness and
prompt guardrails but measured only `1.026709x` and `0.999523x`, each with
3/6 positive blocks. The optional composition had no fresh >=5% headroom and
was not dispatched. The frontier closed `complete_with_skips`; no source,
model-byte, or default-runtime change is promoted. Reopen requires a new
profiled >=5% direction. Authority:
`campaigns/qwen35-2b-m2-llamacpp-omoe/manager-evidence/frontier-closure.md`.

**Cell 18 — corrected mixed-input direction terminal (manager 2026-08-11).**
The corrected task covered the previously omitted
`trtllm_fp8_per_tensor_scale_moe`, and an owner-side reproduction on physical
GPU2 independently closed every required no-model gate. The installed
2,200-entry SM100 registry contains no E4M3-weight/BF16-activation/BF16-output
descriptor; truthful T16/T32 config queries return no tactic, and runtime plus
borrowed public-metadata tactics launch routing then fail before GEMM1. Source
intends direct BF16 GEMM1/SwiGLU output into GEMM2, but no GEMM or activation-
quant kernel executes and graph capture has zero replay. Scalarizing the
checkpoint's 128x128 block scales is non-faithful, while rollback-safe A+B is
47.419 GB over device capacity before KV/workspaces, so no complete 3% path or
model-load admission exists. The dispatch-pinned verifier's missing-torch RED
is preserved as infrastructure history; lifecycle evidence overrides only the
direction projection to `tested_stop/MEASURED_STOP`. No runtime source merged.
The bounded direction is closed, while cell 18 remains OPEN under the existing
A4 argument. Source:
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-moe-mixed-input-v1/manager-evidence/independent-per-tensor-source-probe-closure-20260811.md`.

**Cell 18 — PROPOSED CLOSED-SATURATION (manager 2026-08-11; owner
confirmation required).** After the accepted `46.52%` composition WIN reset
A4, the independently verified norm, mixed-input, and add/RMSNorm cycles
produced at least three consecutive cycles with no verified `>=5%` e2e win.
V3 passed production B16/B32 zero-copy replay and projected `1.125297x` across
the exact 96 sites, but its sole candidate failed during the first B16 warm
before any fused call; there is no product metric, candidate gate, default
flip, or merged source. The owner-bounded 1/1 no-retry budget is exhausted, the
direction is PARKED with an explicit owner-only reopen trigger, and no ELIGIBLE
cell-18 item remains. Propose `CLOSED-SATURATION`; this is budget/saturation
closure, not a roofline or impossibility claim. Sources:
`runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/RESULT.md` and
`runs/qwen35-postcombo-zero-copy-embedding-add-rmsnorm-v3/evidence/evidence/inference-mode-view-alias-adjudication.md`.

**Cell 18 — add/RMSNorm v4 owner reopen (2026-08-11; supersedes the pending
closure proposal above).** The fresh objective reopens exactly the v3
implementation boundary that failed: under pinned PyTorch 2.11 inference mode,
storage aliasing is judged by public pointer, storage, offset/span, layout,
byte-identity, and observed shared mutation; `_base` and `_is_view()` are
diagnostics only. The archived v3 production replay and exact 96-site
projection may be inherited only after their pinned hashes, exact source A, and
installed FlashInfer identities are revalidated. One GPU2 task and one product
attempt may then replace the rejected guard, capture A/B separately, run five
order-balanced B16/B32 pairs, and clear aggregate `>=1.03`, each row `>=0.98`,
and the unchanged full FP8 gate before any default flip. Any scientific red is
terminal and restores exact A; no favorable retry, sub-bar ENABLE, second
direction, package mutation, or adjacent mechanism is authorized. Source:
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-add-rmsnorm-v4/OBJECTIVE.md`.

**Cell 18 — add/RMSNorm v4 terminal; PROPOSED CLOSED-SATURATION (manager
2026-08-11; owner confirmation required).** The selective inference-mode GPU2
proof passed B16/B32 using public pointer/storage/offset/span/layout/byte and
shared-mutation authority even though `_base`/`_is_view()` were false. The sole
product process then crossed the one-load boundary, completed B16 32K prefill
and snapshot, and exited abruptly before the first A graph-capture report. It
produced no paired sample, B32 row, product metric, candidate gate, default
flip, or merged source. The supervisor's RED was the independently known
source-A missing-recipe bootstrap defect and occurred before any verification
GPU command; it is not a scientific candidate verdict. The direction is
PARKED as incomplete with a fresh-owner plus root-cause reopen trigger, and the
1/1 no-retry budget is exhausted. No cell-18 backlog item remains ELIGIBLE.
Re-propose `CLOSED-SATURATION`; this is an owner/budget and repeated-cycle
proposal, not parity, roofline, or mechanism impossibility. Sources:
`runs/qwen35-postcombo-public-storage-add-rmsnorm-v4/RESULT.md` and
`campaigns/omoe-qwen35-122b-a10b-fp8-b200-1gpu-32k-postcombo-add-rmsnorm-v4/manager-evidence/terminal-capture-stop-20260811.md`.

**Cell 17 — OPEN (owner-directed 2026-08-11).** Optimize the Kimi-K3 SiTU
operator from pinned SGLang commit `8d050dd880b8d176d6fa374f8663b6ee4560dc42`
on one leased physical B200 GPU 0. The K3 lab target is the geometry and claim
authority: routed-expert weights are MXFP4 with group size 32, while the
reached DeepGEMM SiTU post-quant activation handoff is MXFP8 with group size
128. The first direction is source/ABI/capture evidence only. It may establish
an executable capture seam or STOP precisely, but may not invent route
distributions, claim a performance WIN, edit the pinned SGLang/lab checkouts,
or imply full-model quality/throughput on this host. A performance direction
opens only after cited real prefill/decode workload rows are frozen and a
synchronized upstream baseline exists. Authority:
`campaigns/templates/OBJECTIVE.kimi-k3-b200-sglang-situ-v2.md` and
`$HOME/kimi-k3-kernel-lab/target/target.json`.

**Cell 16 — OPEN (owner-directed 2026-08-04).** The active manager Goal opens
exactly the FLUX.1 AutoencoderKL decoder-only BF16 B=1 fixed-shape 1024px cell
on one B200. The accepted bring-up tip is **24.293184 ms** from
**80.834496 ms** eager. Correctness remains the independent Diffusers
continuous gate (rel-L2 ≤8e-3, cosine ≥0.999) plus its convicted negative
control; the bar may not move. 2048px, quantization, full DiT/txt2img, and
PRO 6000 are separate or out of scope. The first legal direction is read-only
current-tip attribution before any custom candidate because the pre-compile
eager profile no longer ranks the residual frontier. Sources:
`campaigns/flux1-vae-b200/OBJECTIVE.md` and
`runs/flux1-vae-b200-bringup/RESULT.md`.

**Cell 16 — PROPOSED CLOSED-PARITY (manager 2026-08-04; owner confirmation
required).** The independently verified default-on up3 and native
mid-attention wins move the accepted post-bring-up tip from **24.293184 ms** to
**18.285440 ms**, saving **6.007744 ms / 24.7302%** and exceeding the registered
`>=5%` or `>=1 ms` objective without changing the continuous-output oracle.
The exact integration tip `1aa88078` then passed the archived read-only
qualification: guard, smoke/tests, faithful gate, convicted control, both
rollback gates, fresh median-of-5 timing (`19.677696 ms`, `noise_ok=true`), and
one bounded production trace. All 6 directions and all 83 memory entries are
terminal; no legal residual clears the fresh `0.983885 ms` or `1 ms` bar.
TPOT/TTFT are absent, batching changes the B=1 tuple, and quantization lacks the
required quality contract. The table row intentionally remains **OPEN** until
the owner confirms this one-time status flip. Sources:
`campaigns/flux1-vae-b200/manager-evidence/phase6-saturation-closure.md` and
`runs/flux1-vae-b200-terminal-qualification/RESULT.md`.

**Cell 16 — retrospective checkpoint (2026-08-09; status remains OPEN).** A
read-only audit of the legacy SGLang worktrees, OMOE campaign state, local Git
refs, and 258 pre-existing Codex rollouts found no OMOE-accepted GLM-5.2 win:
the old `+5.66%` stack remains requalification evidence, the `+7.66%` SwiGLU
arm remains correctness-blocked, and the OMOE campaign has produced no
fixture, formal baseline, or optimization worker. The decisive transferable
reject is path reachability: the single-GPU W13 M16/M32 winner had zero
candidate hits when actual DP8 serving routed local M1/M2. Full evidence and
the minimal restart proposal are archived in
`runs/glm52-b300-local-retrospective-20260809/RESULT.md`.

**Cell 15 — OPEN (owner-directed 2026-07-29).** New Thor campaign
`walloss05-thor-fp8`: optimize Wall-OSS-0.5 **inside omoe** on NVIDIA Thor
(SM110), FP8 tip path, frozen omoe board (448×448, H=32, 10 flow steps).
External latency ambition ≈ **70–72 ms** (FlashRT / mizar FP8 PRD tip);
correctness = `omoe.gate_walloss` (+ FP8 vs BF16 cos floors from PRDs).
mizar-robo is **metrics-only** — workers must not copy that codebase.
Campaign artifacts: `campaigns/walloss05-thor-fp8/OBJECTIVE.md`.

**Cell 15 — campaign budget terminal without cell closure (manager,
2026-07-29; table remains OPEN).** The 16-task Thor campaign ends at an
accepted checkpoint-native-BF16 `fixed_index_capture_native_gqa` default:
faithful gate/control PASS, `292.478055 ms` median-of-five, down
`52.077632%` from the accepted Phase-0 `610.316370 ms` baseline. Phase 0
measured the complete legal SM110 FP8 portfolio and found no accepted FP8
consumer. The final fixed-vision graph qualification failed its exact
pre-capture metadata contract (`window_index` is CUDA int64 on the resolved
Thor source versus retained int32); independent verification reproduced the
same failure, so no candidate gate or latency claim exists and nothing
merged.

The final accepted profile measures `297.312533 ms` wall,
`273.547769 ms` summed GPU busy, and a `23.764764 ms` (`7.993193%`) gap.
No coherently attributed residual role clears 5%, but `95.1092%` of GPU busy
is deliberately unattributed, so this is not a roofline or impossibility
claim. Only one no-WIN cycle follows the last >=5% native-GQA win; section
3.3's three-cycle criterion is not met. The remaining profiled-kernel-fusion
bucket is therefore budget-deferred at task 16/16, and Cell 15 stays OPEN
rather than being falsely labelled CLOSED-SATURATION. A successor requires
owner authority plus fresh budget and >=5% role-complete headroom or an exact
pre-registered fusion consumer. Sources:
`runs/walloss05-thor-phase6-vision-graph/RESULT.md` and
`campaigns/walloss05-thor-fp8/manager-evidence/final-saturation-closure.md`.

**Cell 15 — OWNER CONTINUATION / loader-pin BF16 requalification
(2026-07-30).** The owner confirms landing `c354103` and directs one
read-only requalification of `thor-phase0-pin-bf16`. The original failure was
an environment-admission failure in the host venv, not a BF16 correctness or
performance verdict. The exact owner landing is present unchanged at current
`main`; the focused loader suite and host/container smoke are green; and the
qualified immutable container with pinned FlashAttention plus two read-only
overlays has already recorded faithful gate/control PASS. That changed
precondition reopens only this source-pin direction. The campaign budget is
amended from 16 to exactly 17 tasks for the archive-only qualification; no
optimization direction, source edit, default change, FP8 retry, or Phase-6
consumer is admitted. Cell 15 remains OPEN, and its prior saturation evidence
and accepted native-GQA default are unchanged. Authority and verification:
`campaigns/walloss05-thor-fp8/manager-evidence/owner-bf16-requalify-reopen.md`.

**Cell 15 — owner BF16 requalification complete (manager, 2026-07-30; table
remains OPEN).** The sole seventeenth task independently verified and archived
as `STOP / TESTED_STOP / MEASURED_STOP`: exact `c354103` tree and immutable
runtime identities, 11/11 focused tests, initial/final smoke, faithful
`GATE PASS` (rel-L2 `7.023949e-4`, cosine `0.999999821`), and deliberate
`CONTROL PASS` are green. Quiet BF16 medians are eager `632.886274 ms` and
explicit `fused_rmsnorm` `609.650005 ms`. Worker source diff is empty, tip
defaults remain unchanged, and the supervisor reports `verify ALL GREEN`.
This closes only the owner-directed qualification and exhausts 17/17 tasks; it
does not change the accepted `fixed_index_capture_native_gqa` default, create
a performance WIN, reopen any optimization direction, or satisfy Cell 15's
scientific saturation criteria. Sources:
`runs/walloss05-thor-owner-bf16-requalify/RESULT.md` and
`campaigns/walloss05-thor-fp8/manager-evidence/owner-bf16-requalify-closure.md`.

**Cell 15 — OWNER CONTINUATION / profiled fusion + B200 transfer
(2026-07-30; table remains OPEN).** Owner extends `max_tasks` **17 → 25** and
reopens `thor-profiled-kernel-fusion` (budget-deferred, not scientifically
closed). Manager must continue from tip ~292–293 ms using already-classified
INDEX recipes and B200 wall-oss experience as **Thor remesurement hypotheses
only**. Exhausted FP8 routes stay closed unless a new Thor-local consumer
appears. Source:
`campaigns/walloss05-thor-fp8/manager-evidence/owner-fusion-continuation-reopen.md`.

**Cell 15 — OWNER CONTINUATION / B200 PTX-SASS transfer (2026-07-30).**
Merged `origin/main` WallOSS B200 layout-glue / pointwise / compile-ladder
recipes. Budget `max_tasks` **25 → 35**. Remesure on Thor tip ~281 ms; B200
absolute ms are hypotheses only. Source:
`campaigns/walloss05-thor-fp8/manager-evidence/owner-b200-ptx-sass-transfer-reopen.md`.

**Cell 15 — OWNER RESUME after pause (2026-07-30).** Resume
`stopped_incomplete` and continue `thor-postfix-compile-transfer` on tip
~281 ms. Source:
`campaigns/walloss05-thor-fp8/manager-evidence/owner-resume-2026-07-30.md`.

**Cell 15 — profiled-fusion continuation complete (manager, 2026-07-30; table
remains OPEN).** The Thor-local standalone SwiGLU child is independently
verified and merged default-ON. Fresh paired medians are explicit accepted
`294.698489 ms` versus candidate `280.747941 ms`, saving `13.950548 ms`
outside the `5.893970 ms` noise threshold; the exact benchmark is
`283.560767 ms`, below its pre-registered `290.0 ms` SLA. Guard, smoke,
faithful gate, negative control, source/artifact identity, corrected 395-call
invariant, graph topology, no-fallback, and explicit native-GQA rollback are
green. The other owner-named transfer seams are now evidence-disposed: this
model has no per-head Q/K norms; native GQA has no adjacent two-write KV-store
seam; and under the action graph residual-add/norm fusion can remove only the
`0.914102 ms` add pass while retaining `2.332007 ms` norm work, below the
1 ms admission anchor and e2e noise floor.

The continuation frontier is therefore fully covered at 16/16 directions and
61/61 recipe dispositions after 23/25 tasks, with no active worker. This
legitimately terminates this campaign loop, but it does **not** propose a Cell
15 status flip: the external 70–72 ms ambition is not met and a fresh verified
WIN resets the three-no-WIN-cycle saturation count. Sources:
`runs/walloss05-thor-phase6-swiglu-container-reverify/RESULT.md` and
`campaigns/walloss05-thor-fp8/manager-evidence/phase6-residual-add-norm-ceiling.md`.

**Cell 14 — OPEN (owner-directed 2026-07-28).** This is a bounded reopen of
closed Cell 12, not permission to replay its exhausted search. The recorded
precondition has flipped by owner decision: repair the product A/B schedule
from unbalanced `3×ABBA + 2×BAAB` to balanced `3×ABBA + 3×BAAB`, preserving
the oracle, workload, metric, warmups, and acceptance semantics. Only after the
null instrument is centred and repeatable may the campaign re-score the
bit-identical residual elementwise lane, previously measured at approximately
**3.7% e2e** inside a **±2.6%** systematic, or dispatch a different candidate
with newly profiled **≥5%** recoverable headroom. Fixed target remains
Qwen3-0.6B, Apple M1 Pro 14-core GPU, MLX B=1, prompt 512 / output 128 /
max-context 2048, greedy no-think. The shipping native `w8-lmhead` path
(GATE PASS 127/128, B4 64/64; synchronized 11.934547 ms/token) is arm A.

**Cell 14 — PROPOSED CLOSED-SATURATION / measured hardware floor
(manager, 2026-07-28; owner confirmation pending).** The bounded reopen has
now resolved every freshly measured coherent B=1 decode bucket without a
stable ≥5% consumer. Native W4 reported apparent MLP savings up to **8.980%**,
but failed the frozen five-round sign test and had role-ratio CVs
**24.06–48.41%**. The residual/RMSNorm MegaKernel's candidate-only model
explained only **25.369%** of excess variance versus the required 50%, while a
spread-imbalance instrument effect reproduced in both balanced nulls and
bounded the residual below the accepted null floor. The owner-authorized
native affine-W6 follow-up admitted **zero** stable roles at group sizes 64
and 128 (CVs **10.23–52.34%**), so it created no model candidate and leaves no
legal task-4 consumer. All three STOPs passed independent supervisor
verification and were archived with the native
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default unchanged.

This satisfies the objective's stop condition: all freshly measured coherent
buckets are below the stable **5%** bar or non-attributable at the calibrated
instrument floor. Proposed ledger action: flip Cell 14 from OPEN to
**CLOSED-SATURATION**. Do not treat this paragraph as owner confirmation; the
table row intentionally remains OPEN until the owner confirms the flip.
Reopen would require repository-backed changed-precondition evidence such as
device-side per-role timing, while preserving the recorded five-round,
gate/control, and balanced-product bars. Sources:
`runs/mlx-w4-mlp-gap-recensus/RESULT.md`,
`runs/mlx-megakernel-variance-forensics/RESULT.md`,
`runs/mlx-affine-w6-qmm-search/RESULT.md`, and
`campaigns/qwen3-06b-m1pro-mlx-metal-limit/PLAN.md`.

**Cell 14 — OPEN successor (owner continuation 2026-07-29).** The owner chose
to continue along the prior closure proposal's explicit changed-precondition
trigger: device-side per-role timing. A read-only capability audit established
that this M1 Pro exposes non-zero monotonic
`MTLCommandBuffer.GPUStartTime/GPUEndTime` and compute ICB support, while MLX
0.31.2's Python API exposes neither. The successor campaign may therefore
build one measurement-only, MLX-ABI-pinned timestamp extension and use it to
re-attribute the parked W4/W6 real-weight roles. This is not permission to
replay their noisy host-wall profiles or the archived residual/RMSNorm
MegaKernel. A W4/W6 consumer becomes legal only if the device instrument first
passes its true-null calibration and identifies a coherent five-round scope
whose device saving projects to at least 5% of the same-session native-default
wall. The public workload, gate/control, balanced product A/B, and shipping
`w8-lmhead` default remain unchanged. Backlog item: `M4T`.

**Cell 14 — PROPOSED CLOSED-SATURATION / device-timer floor
(manager, 2026-07-29; owner confirmation pending).** The owner-authorized
changed precondition has now been exercised at both relevant scales. The
single-QMM command-buffer probe returned valid timestamps but failed the
frozen W8 true-null ratio-CV ceiling at **25.4709%**. A distinct successor
retained four complete 28-layer `gate_up` passes per arm—112 real W8 QMMs—on
exactly one Metal command buffer per arm, with valid device durations of
**4.1085–16.17575 ms**. Its five-round ratio median was **1.028903** outside
`[0.98,1.02]`, and ratio CV was **13.1992%** versus the fixed 5% ceiling.
Because the prerequisite instrument failed, the task correctly stopped before
W4/W6 attribution and no product consumer became legal.

Both STOPs passed independent supervisor guard, smoke, gate/control
verification, were archived, and hit the two-consecutive-STOP budget. The
native `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default is
unchanged; no source candidate merged. Proposed ledger action: flip Cell 14
from OPEN to **CLOSED-SATURATION**. The table intentionally remains OPEN until
the owner confirms. Reopen requires owner-authorized evidence from a
**different authoritative Metal device-timing primitive** that independently
passes the same repeated-role true-null; more repetitions or host-wall timing
do not qualify. Sources: `runs/mlx-device-timestamp-calibration/RESULT.md`,
`runs/mlx-device-quant-role-attribution/RESULT.md`, and
`campaigns/qwen3-06b-m1pro-mlx-device-timestamp/PLAN.md`.

**Cell 14 — OWNER CONTINUATION / direct-product W4 discriminator
(2026-07-29).** The owner directed the work to continue rather than confirming
the preceding saturation proposal. The changed premise does not rehabilitate
the failed device timer or replay its role attribution. Instead it uses the
one decision surface that has not been exercised for W4: a real model
candidate under the complete balanced product A/B and teacher-forced gate.
The archived roofline measured a W8-to-W4 transformer increment of
**0.923 ms/token**, **8.30%** of the locked 11.117 ms/token anchor, while the
later role recensus observed similar magnitude but failed to rank isolated
arms stably. Backlog `M4P` therefore admits one fixed group-64, M=1-only W4 MLP
candidate with W8 attention/lm-head and BF16 prefill unchanged. There is no
post-hoc scope/group search or favorable retry. A post-W4 Metal MLP MegaKernel
is legal only after a verified W4 product WIN and a fresh >=5% incremental
headroom census. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w4-megakernel.md`.

**Cell 14 — CLOSED-SATURATION / direct-product W4 quality floor
(owner-conditioned close, 2026-07-29).** The owner continuation above
pre-authorized one exact group-64, M=1-only W4 MLP product candidate and
required closure if native W4 stopped. That condition is now met. The fresh
accepted W8 default baseline was 127/128 main and 64/64 sequential B4; the
fixed W4 candidate fell to **117/128** and **54/64**, while split-prefill
remained 2/2, Paris passed, and the negative control convicted 0/128 and 0/64.
The immutable gate therefore rejected W4 before speed. Per contract, no
six-block product A/B or native graduation ran, so there is no W4 performance
claim. Independent supervisor guard/smoke/default-gate/control verification
was green, the STOP was archived, and no source/default change merged.

Because native W4 did not become the verified default, the objective makes both
the fresh post-W4 headroom census and Metal MLP MegaKernel consumer illegal.
No alternate group, role scope, W6 arm, device-timer retry, or archived
residual/RMSNorm candidate is reopened. The shipping
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default remains unchanged.
Sources: `runs/mlx-native-w4-mlp-product/RESULT.md` and
`campaigns/qwen3-06b-m1pro-mlx-w4-megakernel/PLAN.md`.

**Cell 14 — OWNER CONTINUATION / direct-product W6 discriminator
(2026-07-29).** The owner again directed optimization to continue. This does
not retry the failed W4 candidate or rehabilitate the unstable host/device
timers. It changes the decision level for a distinct numerical mechanism:
native affine W6 previously stopped before candidate creation, so it has no
teacher-forced quality verdict and no product result. Archived real-weight
packs give an **8.65%** nominal all-projection ceiling against the locked
11.117 ms/token anchor, while the noisy raw role medians land near the strict
5% product bar. Backlog `M4W6` therefore admits exactly one fixed group-64,
M=1 all-role W6 product candidate with BF16 M>1 unchanged. There is no group,
role, layer, or threshold search. Gate precedes one balanced six-block product
A/B; quality failure or stable gain below 5% closes the campaign. A Metal
MegaKernel remains conditional on a verified W6 default plus a fresh coherent
incremental >=5% residual bucket. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w6-product.md`.

**Cell 14 — PROPOSED CLOSED-SATURATION / direct-product W6 quality floor
(manager, 2026-07-29; owner confirmation pending).** The owner-authorized
fixed group-64, M=1 all-role native affine W6 product candidate has now been
exercised. A fresh accepted W8 default scored **127/128** main and **64/64**
sequential B4; the identical-scope W6 candidate scored **122/128** and
**62/64**, below the frozen 126/128 and 63/64 floors. Split-prefill remained
2/2, Paris passed, and the selected-candidate negative control convicted
0/128 and 0/64. Gate-before-speed therefore stopped the task before its
six-block product A/B or native graduation, so there is no W6 performance
claim.

Independent supervisor guard, smoke, unchanged-default gate, and control
verification were green; the default-OFF attempt was archived with no merge.
The shipping
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default is unchanged.
The campaign hit its pre-registered one-STOP budget, and the conditional
post-W6 Metal-native task is illegal because no verified W6 default exists.
The table row intentionally remains OPEN pending owner confirmation. Reopen
requires owner-authorized MLX/backend or hardware evidence that recovers at
least four main and one B4 agreement at the identical bits=6, affine group-64,
all-seven-role M=1 scope before any new product draw. Sources:
`runs/mlx-native-w6-all-role-product/RESULT.md` and
`campaigns/qwen3-06b-m1pro-mlx-w6-product/PLAN.md`.

**Cell 14 — OWNER CONTINUATION / GPTQ-corrected W6 discriminator
(2026-07-29).** The owner goal remains optimization to the M1 Pro hardware
limit rather than confirmation of the preceding closure proposal. This does
not redraw plain affine W6 or relax its gate. It changes the numerical
precondition once: MLX's native six-bit QMM accepts externally prepared
packed/scales/biases, so a fixed offline GPTQ/error-feedback pass may reduce
quantization error without changing packed bytes, dispatch count, role scope,
or Metal execution. Backlog `M4W6Q` admits exactly one calibrated artifact at
the predecessor's bits=6, affine group-64, all-seven-role M=1 scope, with BF16
M>1 unchanged.

Calibration corpus/hash, seed, split, damping, and tied-table objective are
frozen before dispatch and may not use gate tokens. The candidate must first
recover the missing quality to main >=126/128 and B4 >=63/64; only then is one
balanced six-block product A/B legal. The unchanged runtime retains the
**8.65% nominal byte roofline**, while prior 4.8–4.9% noisy role medians and
the unpaired −2.30% full-gate movement remain non-authoritative. A gate miss,
stable product gain below 5%, or instability confirms
**CLOSED-SATURATION** with no W4, AWQ-folding, mixed-bit, role/layer-mask, or
MegaKernel retry. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-w6-gptq.md`.

**Cell 14 — PROPOSED CLOSED-SATURATION / GPTQ-W6 tied-table quality floor
(manager, 2026-07-29; owner confirmation pending).** The final
owner-authorized discriminator has exercised its one frozen artifact and one
STOP budget. The accepted W8 baseline scored **127/128** main and **64/64**
sequential B4. GPTQ-corrected W6 scored **121/128** and **61/64**, below the
immutable 126/128 and 63/64 floors; split-prefill remained 2/2, Paris passed,
and the selected-candidate negative control convicted 0/128 and 0/64. Gate
before speed therefore correctly forbade the six-block product A/B and native
graduation, so there is no W6 latency claim.

The failure has a frozen numerical mechanism, not merely a red score. The
single tied table serves both `lm_head.as_linear` and input embedding gather.
Calibration reduced tied-output normalized MSE from **4.774208e-4** to
**2.391453e-4**, but worsened the same packed table's gather MSE from
**4.453550e-4** to **6.580029e-4**. The objective pre-registered only the
output objective and forbids changing calibration, tied objective, role/layer
scope, bits, group, or drawing another artifact. Independent supervisor
guard/smoke/default-gate/control verification was green; the STOP was archived
with no merge and the native
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default unchanged.

This meets the objective's terminal rule. Proposed ledger action: flip Cell 14
from OPEN to **CLOSED-SATURATION**. The table intentionally remains OPEN until
the owner confirms. A future reopen requires an owner-authorized changed
precondition that explicitly addresses both tied-table consumers—such as an
untied runtime policy or a pre-registered multi-consumer calibration
mechanism—not a seed/damping/split retry, favorable redraw, role mask, W4,
AWQ, or MegaKernel. Sources:
`runs/mlx-native-w6-gptq-product/RESULT.md`,
`campaigns/qwen3-06b-m1pro-mlx-w6-gptq/PLAN.md`, and the
`mlx-native-w6-gptq-product` entry in `EXPERIENCE.md`.

**Cell 14 — OWNER CONTINUATION / actual-MLX stage-counter attribution
(2026-07-29).** The standing owner goal remains optimization to the M1 Pro
hardware limit. This does not redraw W4/W6 quality candidates or reinterpret
the private 2 GiB GPU capture. It exercises a newly proven, independent Metal
measurement primitive against the actual MLX graph: this M1 Pro supports the
timestamp counter set at compute stage boundaries, and a real concurrent
compute pass resolved a **10,375 ns** interval exactly equal to its completed
command buffer's **10.375 us** GPU interval. Dispatch-boundary sampling is
explicitly unsupported. MLX 0.31.2's existing `MLX_MAX_OPS_PER_BUFFER=0`
post-primitive commit policy supplies a diagnostic isolation boundary, but
changes batching/fences/concurrency and therefore is not an authoritative
shipping schedule.

Backlog `M4SC` authorizes one task-local interposer plus a five-round balanced
shipping-default true-null under MLX's natural encoder policy. Split
primitive timing may nominate a bucket but cannot authorize it. A product
successor is legal only if an actual candidate or pre-registered
shape/dependency-preserving counterfactual under the natural encoder policy
reduces the complete stage-counter interval by at least **0.55585 ms/token**,
5% of the locked 11.117 ms/token product anchor. Otherwise the manager must
return a dated `CLOSED-SATURATION` proposal. CUDA persistent grids, host-wall
role timing, W4/W6 retries, private trace parsing, and generic MegaKernel/ICB
experiments remain excluded. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-stage-counter.md`.

**Cell 14 — PROPOSED CLOSED-SATURATION / actual-MLX natural-stage floor
(manager, 2026-07-29; owner confirmation pending).** The final authorized
changed precondition has now been exercised against the shipping MLX graph.
The task-local interposer compiled and confirmed the public Metal timestamp
counter set, compute stage-boundary support, explicit lack of dispatch-boundary
support, and 840/840 finite, monotonic natural-encoder intervals consistent
with independent completed-command-buffer `GPUStartTime/GPUEndTime`
durations. Its five-round identical-default B/A median was centered at
**1.0059975** inside `[0.98,1.02]`, but population ratio CV was
**9.134447%**, above the frozen **5%** ceiling.

The prerequisite instrument therefore failed before split mode. No category
was nominated, no shape/dependency-preserving natural-policy admission draw
was legal, and admitted headroom remained **0.0 ms/token** versus the required
**0.55585 ms/token**. Independent supervisor guard, smoke, unchanged
gate/control verification was green; the STOP was archived with the native
`cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` default unchanged. The
campaign's one-STOP budget fired, and the dependent product slot is legally
unreachable.

This satisfies the objective's terminal rule. Proposed ledger action: flip
Cell 14 from OPEN to **CLOSED-SATURATION**. The table intentionally remains
OPEN until the owner confirms. Reopen requires owner-authorized repository
evidence for a changed Metal/MLX counter or scheduling precondition that makes
the same frozen five-round natural-policy identical-default null achieve ratio
CV at most 5% with complete stage coverage and independent GPU-duration
consistency. More repetitions, retry, sample deletion, regrouping, host-wall
substitution, split counts, W4/W6 quality redraws, and generic MegaKernel/ICB
experiments do not qualify. Sources:
`runs/mlx-stage-counter-attribution/RESULT.md` and
`campaigns/qwen3-06b-m1pro-mlx-stage-counter/PLAN.md`.

**Cell 14 — OWNER CONTINUATION / MLX command-buffer aggregation
(2026-07-29).** The owner continued the standing M1 Pro hardware-limit goal,
and repository/upstream evidence satisfies the prior closure proposal's
changed-scheduling trigger without retrying its failed timing null. The
archived interposer's 40 natural shipping-token samples are structurally
identical: 1,046 dispatches in 21 command buffers, with twenty boundaries at
approximately 51 dispatches. Installed MLX 0.31.2 selects
`max_ops_per_buffer=50` for `applegpu_g13s` and commits only after
`buffer_ops > max_ops`; the source rule and observed boundary match exactly.
Neither the unexecuted zero-op split diagnostic nor the earlier synthetic
owned-buffer use of `4096/512` is a product A/B.

Backlog `M4CB` authorizes one single-variable candidate:
`MLX_MAX_OPS_PER_BUFFER=100` with the MB threshold unset. Its measured upper
bound is the actual trace's 3.4201 ms/token wall-minus-device envelope; reducing
about ten boundaries needs a net 0.55585 ms/token, or 55.585 microseconds per
removed boundary, to meet 5%. Because coarser submission can also lose CPU/GPU
overlap, acceptance is exclusively an unchanged gate/control plus a
process-isolated six-block balanced product A/B with B/A <=0.950, every block
negative, and ratio CV <=3%. The command-buffer count is mechanism evidence,
not a speed claim. No threshold sweep, MB change, stage-null retry, W4/W6
redraw, ICB, or MegaKernel is authorized. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-command-buffer.md`.

**Cell 14 — PROPOSED CLOSED-SATURATION / MLX command-buffer aggregation floor
(manager, 2026-07-29; owner confirmation pending).** The final authorized
changed scheduling premise has now been exercised at the complete-product
level. With unchanged gate/control (127/128 main, 64/64 B4, split 2/2, Paris,
control 0/128 + 0/64), `MLX_MAX_OPS_PER_BUFFER=100` preserved all 1,046
dispatches and reduced actual command buffers from 21 to 12. The balanced
six-block product draw was coherent—six of six effects negative, population
ratio CV **1.3835%**, TTFT **+1.0037%**, request e2e **-3.1321%**—but decode
B/A was only **0.9670403966** (**3.295960%**), missing the fixed 0.950/5% bar.

Independent supervisor guard, smoke, unchanged gate/control verification was
green. The default remained `mlx-default`, the rejected scheduling variant
stayed default-OFF on its archived branch, no source candidate merged, and the
campaign hit its one-STOP budget. This meets the objective's terminal rule.
Proposed ledger action: flip Cell 14 from OPEN to **CLOSED-SATURATION**. The
table intentionally remains OPEN until the owner confirms. Reopen requires an
owner-authorized scheduling precondition with independent evidence that closes
the missing product margin; repeating or retuning the 100-op policy, changing
the MB threshold, retrying the failed stage null, or reopening W4/W6, ICB, or
MegaKernel does not qualify. Sources:
`runs/mlx-command-buffer-aggregation/RESULT.md` and
`campaigns/qwen3-06b-m1pro-mlx-command-buffer/PLAN.md`.

**Cell 14 — OWNER CONTINUATION / maximal historical MLX buffer policy
(2026-07-29).** The owner continued the hardware-limit goal after the verified
100-op STOP. This is not an in-task retry or a threshold chosen after seeing
that result: `MLX_MAX_OPS_PER_BUFFER=4096` plus
`MLX_MAX_MB_PER_BUFFER=512` was fixed and exercised earlier by the archived
synthetic owned-role timer, but never by complete-product A/B.

The 100-op run supplies independent product calibration that closes the prior
missing-margin condition. Removing nine boundaries recovered 0.3434065
ms/token with six negative blocks and 1.3835% CV. A mechanism-gated 2–3-buffer
schedule removes 18–19 boundaries and projects 0.687–0.725 ms/token,
6.59–6.96% of the same-session 10.4190 ms/token default. Backlog `M4CBX`
therefore authorizes exactly one `4096/512` discriminator using the already
verified clean-child runner. It must preserve 1,046 dispatches and reach at
most three buffers before one formal product draw. No 200/256 intermediate,
sweep, retry, or alternate MB policy is authorized. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-command-buffer-max.md`.

**Cell 14 — PROPOSED CLOSED-SATURATION / maximal MLX buffer overlap inversion
(manager, 2026-07-29; owner confirmation pending).** The sole historical
`4096 ops / 512 MiB` policy passed the unchanged positive gate and exact
negative control. It preserved the complete 1,046-dispatch graph and collapsed
21 command buffers to one; its diagnostic GPU interval fell
`10.373501 -> 7.538875 ms/token`. Direct product behavior moved in the opposite
direction: decode `8.375927 -> 8.742152 ms/token` (`B/A=1.043724`), only one
of six block effects was negative, ratio CV was `4.006%`, TTFT regressed
`11.436%`, and request e2e regressed `10.093%`. The run therefore proves that
maximal aggregation removes useful CPU/Metal overlap on this runtime rather
than recovering product latency. Independent supervisor guard, smoke, and
gate verification passed; the policy remains REJECTED/default-OFF and the run
is archived at `runs/mlx-command-buffer-max-policy/`.

**Cell 14 — OWNER CONTINUATION / Q/K RMSNorm→RoPE Metal MegaKernel
(2026-07-29).** The owner again directed optimization toward the M1 Pro
hardware limit instead of confirming the preceding scheduling closure. This is
not a redraw of either rejected command-buffer policy or the archived
residual/add-RMSNorm MegaKernel. The newly archived actual-MLX trace exposes a
different, layer-local seam in the shipping graph: each of 28 layers executes
four Q RMSNorm, four K RMSNorm, four Q RoPE, and four K RoPE dispatches. One
combined Q+K threadgroup-local kernel per layer can therefore replace 448
dispatches with 28, removing exactly **420 dispatches/token** while preserving
W8 QMV, KV copies, SDPA, cache, mask, and model arithmetic.

At the measured `2.908506 us/dispatch` calibration, the structural ceiling is
`1.221573 ms/token`, **11.72%** of the same-session 10.419 ms product anchor;
even a conservative 65% realization is **7.62%**, above the fixed 5% bar.
Backlog `M4QK` authorizes exactly one `metal-qk-norm-rope` candidate with one
fixed TG256/head-dim-128 geometry, decode-only routing, and complete prefill and
fallback preservation. It must first reach the exact mechanism count (626
total dispatches, 28 custom calls, old Q/K norm/RoPE grids absent) before one
process-isolated balanced product A/B. No residual fusion, KV/SDPA/QMV fusion,
geometry search, retry, MTL4, function stitching, ICB, or command-buffer policy
change is authorized. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-qk-norm-rope-megakernel.md`.

**Cell 14 — M4QK VERIFIED WIN / new default (manager, 2026-07-29; owner status
decision pending).** The exact owner-authorized TG256/head-dim-128 candidate
preserved the accepted BF16 cached RoPE-table cast/order, reduced the shipping
graph `1,046 -> 626` dispatches with all protected counts exact, and passed
gate/control at 127/128 main, 64/64 B4, split 2/2, Paris, and 0/128 + 0/64
control. The one balanced product draw measured
`9.198436516 -> 7.960358760 ms/token` (`B/A=0.865403457`, −13.46%), 6/6
negative blocks, 1.8837% CV, TTFT ratio 1.01311, and request-e2e ratio 0.89403;
the sole default-on confirmation reproduced `B/A=0.863896671`. Supervisor
verification was ALL GREEN, the candidate merged as the native default, and
`OMOE_MLX_METAL_QK_NORM_ROPE=0` preserves rollback. The campaign ended at its
fixed one-task budget with no newly measured, unconsumed `>=5%` direction.
Cell 14 is therefore eligible for owner closure review, but this narrative
does not flip the owner-controlled OPEN status. Source:
`runs/mlx-metal-qk-norm-rope/RESULT.md`.

**Cell 14 — OWNER CONTINUATION / post-QK residual/RMSNorm composition
(2026-07-29).** The owner directed the hardware-limit search to continue and
explicitly keeps Cell 14 OPEN. This is not permission to rerun the archived
`metal-megakernel-lite` arm against its old W8/lm-head base. The accepted
engine has materially changed to the independently verified
`metal-qk-norm-rope` default: the exact graph is now 626 dispatches and the
default-on confirmation measured 7.173209 ms/token. Its trace still contains
56 residual Adds and 57 non-Q/K norm chains of four dispatches each. A new
incremental composition that leaves the 28 Q/K MegaKernel calls intact and
replaces only those 284 remaining dispatches with 57 width-1024 residual/norm
calls therefore targets **626 -> 399**, a net cut of 227.

At the measured `2.908506 us/dispatch` calibration, this is
`0.660231 ms/token`, **9.204%** of the new confirmation denominator; the
standard 65% realization discount still projects **5.983%**, above the 5%
admission bar. This new graph, denominator, composition order, and required
measurement instrumentation are the owner-recognized changed precondition
under the variance-forensics reopen discriminator. Backlog `M4QR` authorizes
one `metal-qk-residual-rmsnorm-tg128` candidate only. It must compose from the
current QK default, reuse only the repaired width-1024 TG128 arithmetic and
real fixture from `8b37fad`, and first pass a balanced current-default true
null with per-request candidate-route, compile/cache, host, and allocator
fields. The old branch's W8-base installer, width-128 Q/K takeover, old
product draw, and any geometry search remain forbidden. Objective:
`campaigns/templates/OBJECTIVE.qwen3-06b-m1pro-mlx-post-qk-residual-megakernel.md`.

**Cell 14 — M4QR VERIFIED MECHANISM STOP / owner closure review
(manager, 2026-07-29; owner status decision pending).** The sole fixed
candidate passed the calibrated A=A null (`B/A=1.002568568`, CV `1.586178%`),
the unchanged quality gate (`127/128`, B4 `64/64`, split `2/2`, Paris), and
the exact negative control (`0/128 + 0/64`). Its decisive actual-MLX trace,
however, stayed `626 -> 626` dispatches: residual custom calls were `0`, the
old 56 residual Adds and all four 57-count non-Q/K norm grids survived, and
the protected Q/K, W8 QMV, SDPA, and KV counts were unchanged. The harness
therefore stopped before product timing; no latency result exists and nothing
merged. Supervisor verification was ALL GREEN and the run was archived.
Direction `mlx-metal-qk-residual-rmsnorm-tg128` is PARKED as a route-inactive
implementation, not abandoned as a disproven mechanism. Reopen requires a
new owner decision plus a repository-backed pre-product route probe proving
the exact 399-dispatch composition before any new product draw. Source:
`runs/mlx-metal-qk-residual-rmsnorm-tg128/RESULT.md`.

**Cell 14 — OWNER CONTINUATION / packed-embedding route repair
(2026-07-29).** The owner explicitly requested fresh verification and
authorized merging only if the residual MegaKernel has a genuine end-to-end
WIN. Read-only code inspection supplies a changed precondition rather than an
unchanged redraw: archived M4QR checks that the accepted tied embedding's
resident weight is BF16, but the accepted W8 engine stores that table as packed
`uint32` while producing BF16 activations. That predicate makes every eligible
decode call fall back and predicts the observed zero custom calls exactly.
Backlog `M4QRR` therefore authorizes one packed-embedding-aware live-seam
candidate. The actual route probe and exact `626 -> 399` stage-counter result
remain mandatory before product timing; code-level diagnosis is not accepted
as performance evidence. One formal A/B may run only after route, mechanism,
fixture, null, gate, and control are green. A supervisor-verified `>=5%` WIN
may auto-merge; any miss returns the cell to closure review with defaults
unchanged.

**Cell 14 — PROPOSED CLOSED-SATURATION / live-seam product inversion
(manager, 2026-07-29; owner confirmation pending).** The authorized changed
precondition was exercised completely. The real accepted tied table has packed
`uint32` resident storage and BF16 gathered activations, the repaired route
reached exactly 57 custom residual/norm calls, and the matched actual-MLX graph
fell from 626 to 399 dispatches while preserving Q/K 28, W8 QMV 169, SDPA 28,
and KV copy 56. Fixture, true null, unchanged gate/control, route, and every
mechanism check passed.

The sole formal product draw falsified the expected realization: post-first
latency moved `7.730667 -> 8.107697 ms/token` (`B/A=1.048770653`), only four
of six block effects were negative, and population ratio CV was `8.237930%`.
The candidate remained default-OFF; supervisor guard/smoke/gate/control
verification was ALL GREEN, the STOP was archived, and the one-task/one-STOP
budget ended the campaign with native `metal-qk-norm-rope` unchanged. This
tests the fixed direction but does not establish a universal impossibility
mechanism; an unchanged redraw, more repetitions, sample regrouping, or a
threshold change is not a changed precondition. Proposed ledger action: flip
Cell 14 from OPEN to **CLOSED-SATURATION**. The table intentionally remains
OPEN until the owner confirms. Source:
`runs/mlx-metal-qk-residual-rmsnorm-live-seam/RESULT.md`.

**Cell 12 — OPEN (owner campaign 2026-07-23; M0C closed 2026-07-24).** This is a distinct target
cell, not a transfer of the CUDA Qwen3-4B campaign: model scale, Apple Metal
execution, unified memory, MLX lazy evaluation, and the B=1 local-deployment
SLA all differ. The owner selected `Qwen/Qwen3-0.6B`, Apple M1 Pro (14 GPU
cores, 16 GiB), BF16-first MLX, prompt=512 / output=128 / max-context=2048,
greedy non-thinking decode. Owner-reviewed neutral infrastructure landed as
`73b997d`; the post-hoc `fused-qkv-short-context` bootstrap default was
rejected. Exact r3 recovery then uniformly aligned RMSNorm+RoPE cast/order,
passed independent supervisor guard/smoke/gate/control, and merged in event
22 (`f1773c9`, archive `9b7ba04`). The public path now scores main 126/128 and
B4 63/64, both 98.4375%, so M0C is closed. Stock
`mlx_lm.generate_step` measures 11.887089 ms/token, but no stock bottleneck or
>=5% recoverable share is yet established; custom teacher-forced runner phase
shares do not authorize performance work.
Parallel Codex workers may diagnose independently, but all benchmark and gate
commands share `/tmp/ane-m1pro-metal.lock`; concurrent Metal timing is invalid
evidence. Objective:
`campaigns/qwen3-0.6b-m1pro-mlx/OBJECTIVE.md`.

**Cell 12 — superseded pre-reopen stop record (2026-07-24).** Independent
projection work exhausted three uniform remedies at the same B4 `62/64`; its
strict matrix also rejects universal QKV because K/V are not bit-identical.
A separate uniform oracle-ordered RMSNorm+RoPE adapter twice produced worker
gate evidence of main `126/128`, B4 `63/64`, split-prefill/Paris PASS, and
convicted controls while preserving preregistered boundary counts. It did not
merge: supervisor verification stopped before its acceptance gate on two
macOS Bash-3.2 portability faults (`mapfile`, then empty-array expansion), and
the deterministic counter ended the campaign at three consecutive stops.
Verifier repairs `1f54ebc` and `0da5847` are on `main`, but they do not
retroactively supply independent candidate verification. This is **not** a
§3 closure: only one optimization seam genuinely STOPped, no stock-path
headroom was measured, and M0C remains unresolved on `main`. Sources:
`runs/qwen3-06b-m1pro-mlx-{projection-parity,norm-cache-parity,norm-rope-land-r2}/`
and campaign events 6–16. Owner-reopen event 17 and verified merged event 22
supersede only the false terminal/“M0C unresolved” conclusion; the projection
reject evidence remains valid.

**Cell 12 — Phase 0 exit / Phase 1 entry (2026-07-24).** Recovery r3 reused the
archived source-identical RMSNorm+RoPE patch, preserved all held-out counts,
and received fresh supervisor acceptance before sanitized integration. Phase 0
is therefore green. Cell 12 remains OPEN because hardware saturation has not
been established. The sole next item is M1P, a measurement-only profile of the
actual stock `mlx_lm.generate_step` path. No speed hypothesis is eligible until
that profile attributes at least 5% recoverable product-path headroom to a
specific consumer.

**Cell 12 — Phase 1 measurement-integrity blocker (2026-07-24).** M1P added a
default-OFF stock profiler, passed independent guard/smoke/gate/control, and
merged as `94b063a` (archive `14074c8`). It reported
`NO_QUALIFYING_CONSUMER`: the only exact zero-cost boundary was
`0.928666 ms/request`, `0.007636%` of its measured request wall. This does not
close the cell or establish hardware saturation. Its untouched stock median
was `79.386327 ms/token`, `6.678x` the owner `11.887089` anchor, with analogous
TTFT/e2e drift. The unchanged benchmark waits the default stream at request
end while installed `generate_step` uses a distinct thread-local generation
stream, so the absolute denominator is backpressure-sensitive. Campaign event
27 stopped at the configured non-win budget. Owner event 28 corrected the
counter to the single genuine projection STOP and reopened exactly one final
slot for M1R: an exact-stream, uncontended rebaseline with zero speed
candidates. No speed candidate is eligible before that reconciliation.

**Cell 12 — CLOSED-SLA (owner-directed 2026-07-25).** Campaign
`qwen3-06b-m1pro-mlx-opus5`, 16 tasks. The external SLA is met on the merged tip
and independently re-gated after integration: **GATE PASS top1 126/128, batch
sequential 63/64, split-prefill 2/2, Paris, negative control convicted 0/128 +
0/64**, variant `cached-norm-rope-gate-up-compiled-w8-scoped`, median
**11.990569 ms/token = 83.399 tok/s**, peak 2607370100 B. Against the owner's
Ollama `qwen3-0.6b-q8` Q8_0 anchor that is **−14.54%** on eval-token (14.030) and
**−21.72%** on the like-for-like wall-token (15.317); the campaign opened at
15.710 ms/token, above both.

**What landed:** order-preserving `mx.compile` fusion of the parity-mandated
RMSNorm/RoPE seams (−677 of 1748 primitives/token, −13.393% e2e, `e718f0f`); the
gate/up residency release (**−352 321 536 bytes exactly**, bit-exact, `f5ea9f1`);
weight-only **W8 scoped by M** — quantized at M=1 decode, BF16 at M>1 prefill —
graduated into a native variant spec; and `w8-lmhead` (scoped W8 plus the tied
`lm_head`) as a staged opt-in lane at **11.934547 ms/token**, gating **127/128
and B4 64/64**, *better* than the default it extends. Merged as `72e1746`.

**Saturation argument (floor G10 / 6.4) — every class measured, none ≥1 ms.**
At an ~12 ms step, 1 ms is 8.3%:

| lever class | outcome |
|---|---|
| host dispatch | closed by the predecessor at ~4.7%, hidden by `async_eval` |
| kernel count (BF16 lane) | **landed**, −38.7% primitives → −13.393% |
| kernel count (residual) | built bit-identically, **5.73% of kernels → ~3.7% e2e** (65% realisation, G7) |
| bytes: transformer W8 | **landed**, −20.94% decode |
| bytes: tied `lm_head` W8 | **verified**, −22.08% vs the wall-token anchor |
| bytes: W4 | ruled out — dequant-limited, 64–73% realisation vs 3.556× |
| bytes: KV8 | ruled out with a number — 4.3% at ctx 640, a **workload-dependent reopen** |
| memory: redundant gate/up | **landed**, bit-exact |

**Reopen premises, recorded so they can be re-scored rather than rediscovered:**
KV8 crosses the 5% bar at longer contexts (it scales with context; weights do
not). And the acceptance instrument carries a **±2.6% per-run systematic** from
an unbalanced 3×ABBA + 2×BAAB block schedule — six blocks would balance it, and
until then no candidate below roughly 5% can be resolved on this box, which is
precisely why the 3.7% residual could not be separated from noise.

Transferable lessons: `recipes/compile-fusion-of-parity-mandated-seams.md` and
`recipes/weight-only-w8-scoped-by-m-metal.md`. Campaign synthesis:
`campaigns/qwen3-06b-m1pro-mlx-opus5/PLAN.md`.

**Cell 12 — M1R terminal record, still OPEN (2026-07-24).** M1R used its one
authorized paired set and closed all ten equations
`legacy e2e + exact-stream residual = exact e2e` with `0.0 ms` error. The five
exact-attributed samples were `10.670465`, `10.485190`, `11.519379`,
`10.406355`, and `11.487446 ms/token`; the observed median was
`10.670465 ms/token`, exact e2e `1578.185042 ms`, and residual
`9.361396 ms/request`. The result correctly ended
`UNRECONCILED reason=host_contention`: pre-run load stayed `23.82–32.34` with
persistent unrelated CPU/GUI and compressed-memory pressure. Supervisor also
failed the branch at the first guard for changing protected `mlx_stock.py`,
so its worker gate has no independent authority and no source merged. Events
32–33 archived the run and exhausted the old campaign's 8-task budget. This is
not CLOSED-ROOFLINE, CLOSED-PARITY, or CLOSED-SATURATION; only projection
parity is a genuine speed-hypothesis STOP. Cell 12 remains OPEN but has no
ELIGIBLE speed item until an owner-controlled measurement-surface resolution
and a fresh quiescent exact-stream run receive independent verification.
Source:
`runs/qwen3-06b-m1pro-mlx-stock-stream-reconcile/{RESULT.md,evidence/}`.
**Cell 11 — OPEN (owner campaign 2026-07-25).** Owner authorized
`qwen3-4b-b200-native-fuse` after the prior native-engine campaign hit
`max_tasks` with a full env-gated seam library (RMSNorm A/B, q/k-norm,
RoPE+KV-store, KV-store, SwiGLU) but no default-path WINs. Goal: Phase-2
partial assembly + in-source multi-op fusion. Backlog `NE1`. Does not reopen
cells 1/2/9 latency claims.

**Cell 10 — OPEN (owner campaign 2026-07-23).** The owner-created
`llama31-8b-b200-serve-cbatch` objective broadens the closed Llama B=1 cell
into a distinct serving workload. The objective's “cell 9” shorthand refers
to the serving floor lane, but ledger cell 9 is the already-closed Qwen
campaign, so this Llama target is registered separately as cell 10. Measured
bring-up is **882.3 tok/s**, TTFT p50 **683.5 ms**, and batched-admit groups
**39/101**, versus same-box SGLang **4001.6 tok/s**. Phases 0–3 are measured
SKIPs from the green vendor probe, Llama gate, graph decode, and PP/TG
CLOSED-PARITY evidence. Phase 4 starts with LS0 exclusive-GPU attribution;
no kernel task is legal until LS0 names a >=5% headline or >=1 ms serving
lever. Sources:
`runs/llama31-omoe-vibesys-cbatch-enable-20260723/RESULT.md`,
`runs/llama31-vibesys-protocol-20260723/RESULT.md`, and
`docs/TIP-SCOREBOARD-llama31-8b-b200.md`.

**Cell 10 — OPEN progress (2026-07-23).** LS0 independently verified and
archived measurement-only with tip defaults unchanged. Fresh sequential
same-GPU medians are omoe **1464.039 tok/s** versus SGLang **4140.463 tok/s**.
Capacity padding is saturated (98.881% of decode steps at B=16), while the
G=1 admission fallback owns **2846.461 ms / 13.91%** of the serialized engine
ledger (**+16.16% ideal headline ceiling**) and still calls the eager oracle
instead of accepted `forward_prefill`. LS1 is the sole next consumer. Current
main B=1 TG measured above the archived accepted number even though LS0 changed
no product code; LS1 must establish a same-session current-tip baseline and
show no candidate regression. Archive:
`runs/llama31-b200-serve-cbatch-attribution/`.

LS1 then merged a verified Llama-only G=1 consumer WIN: weighted admission
wall **33.100 -> 16.330 ms**, exact opposite-order c16 pair gains
**+5.37%/+6.76%**, pooled **1429.140 -> 1504.106 tok/s (+5.25%)**, gate and TG
guards green. Merge `e4100e8`; archive
`runs/llama31-b200-serve-g1-prefill-fast/`. The WIN resets the saturation
counter. Cell 10 remains OPEN because 1504.1 tok/s is not parity with the last
same-box SGLang 4140.5 anchor and the post-G1 residual has not yet been
qualified. LS2 is eligible for merged-tip re-attribution; the old decode role
ceilings are sufficient to justify measurement, not a preselected code task.

LS2 then exhausted its fixed three-hour cap before retaining a complete fresh
post-G1 anchor, ledger, trace, or gate. It independently verified and archived
unchanged at `runs/llama31-b200-serve-postg1-residual/`, with `NEXT: none`.
The residual therefore remains unqualified rather than disproven; stale LS0
ceilings cannot authorize a consumer and the task may not auto-respawn.
Phase 4 is resolved with LS1 as its sole accepted win, and the campaign
advances in order to the Phase-5 quant-policy decision.

**Cell 10 — Phase-5 measured SKIP (2026-07-23).** The recommended Llama c16
serving path is BF16 (`serve_openai` loads BF16 weights and `model_llama` has
no quantized serving contract); its accepted gate is 127/128, with
`ANE_SERVE_LLAMA_G1_PREFILL=0` as the LS1 rollback. Derived post-LS1 ledger
wall is 19,217.507 ms and the entire G≥2 padded-admission bucket is only
1,611.823 ms (8.387%): even an impossible 2× whole-bucket speedup yields
+4.38%, below the +5% dispatch bar. LS2 provides no current decode-quant
metric. With no OPEN+ELIGIBLE cell-10 quant item, no FP8 board is claimed and
the campaign advances to Phase 6.

**Cell 10 — PARK-GAP-UNQUALIFIED (manager disposition 2026-07-23).** LS3
refreshed current-tip omoe and SGLang on the exact exclusive c16 protocol:
**1526.586 vs 4196.609 tok/s**, so omoe is **36.38%** of anchor and
**2670.024 tok/s (63.62%)** short. Both historical anchors reproduced within
1.5%, accuracy passed on both servers, and Llama gate/control plus independent
verification are green. LS3 had zero candidates and cannot rebuild LS2's
missing attribution; no current executable seam is eligible. This is a PARK,
not saturation, parity, or a roofline closure.

The final TG guard is noise-valid but performance-red at
**4.910837/5.067751 ms/token** versus accepted-tip ×1.01 limits
**4.445773/4.551309**. Because LS3 changed no product code, this is a
current-main guardrail finding. Its ~0.51/~0.56 ms/token drift is below the
objective's ≥1 ms threshold for reopening closed B=1 work, so it is surfaced
without manufacturing another task. Reopen cell 10 only with a newly
authorized post-LS1 attribution budget that can qualify a current executable
seam; do not reuse interrupted LS2 output or stale LS0 role shares. Archive:
`runs/llama31-b200-serve-final-scoreboard/`.

**Cell 10 — CLOSED / BF16-SATURATED (owner park 2026-07-25, campaign
`llama31-8b-b200-serve-structural`).** The owner-authorized structural reopen
consumed the remaining bf16 decode gap and closed it at the bf16 guard-safe
floor. Three verified consumer WINs merged, all default-ON with byte-identical
rollbacks and green gate/control/service-parity/TG guards:
- **LS5 retirement-overlap** (`ANE_SERVE_DECODE_RETIRE_OVERLAP`): device-feedback
  decode loop collapsed a causally-isolated **3.726 → 0.306 ms/step** host-serialized
  inter-graph gap → c16 **1558.2 → 2357.6 (+51.30%)**. Merge `1199a107`.
- **LS7 batched q+k RoPE fusion** (`ANE_LLAMA_BATCH_ROPE_FUSED`): the same faithful
  fusion LS4 built, re-landed **guard-safe** (function-local import in
  `forward_static_batched`) once LS5 un-masked it → c16 **2255.9 → 2529.2
  (+12.11%)**, 0.5662 ms/step decode saving. Merge `d7fb5e2`.
- **LS8 decode-attention context bucketing**: scale KV read to real context (not
  `max_len=2048`) → c16 **2511.4 → 2741.7 (+9.17%)**, 0.611 ms/step, 1920/1920
  graph-faithful + 40/40 service parity. Merge `0a7725e`.

Net: omoe c16 **1526 → 2798 tok/s** on the exact same-box protocol, parity
**0.364× → 0.677×** vs a fresh same-session SGLang **4130.92** anchor. The Phase-6
audit (**LS9**) proved this is a **same-precision** comparison — SGLang runs fully
bf16 (`quantization=None`, cuBLAS GEMM, `trtllm_mha` bf16, bf16 KV) — so the
residual 1.476× gap is **~100% structural, ~0% precision** (1.396× per-token ×
1.058× occupancy). The deep kernel-aligned probe (**LS10**) localized it: GEMMs are
the identical cuBLAS nvjet kernels (omoe 2.969 vs SGLang 2.963 ms/step); the whole
~0.51 ms/step non-GEMM gap is **KV-management +0.484** (omoe dense `index_put` +
transpose→contig SDPA-read copy vs SGLang paged `store_kvcache`) + unfused
SwiGLU/residual +0.122. **No single guard-safe bf16 sub-lever clears ≥0.50 ms/step**;
the only reachable bundle (combined-KV write + fused silu_and_mul + fused_add_rmsnorm
+ sub-128 attn bucket) has an *optimistic* full-removal ceiling ~0.37 ms/step /
~5.9% c16 (realized likely <5%, fails the alternate ≥0.50 ms/step bar) — sub-bar;
and ~0.32 ms/step is SGLang's paged-KV / `trtllm_mha` **memory architecture, not
portable guard-safe at bf16**. Reopen cell 10 only via **Phase-5 fp8** (weight quant
on gate/up+down, the two large GEMM roles; ceiling ~0.88 parity, necessary-not-
sufficient) — owner-gated and razor-risk (needs a Llama-specific B=16 fp8
faithful-at-98% gate; the qwen3-4b fp8 prior is a razor STOP). Counters: wins=3,
consecutive_stops=1. Archives: `runs/llama31-b200-serve-postoverlap-rope-reland-r2/`,
`runs/llama31-b200-serve-postoverlap-attn-scale/`,
`runs/llama31-b200-serve-postattn-scoreboard/`,
`runs/llama31-b200-serve-struct-gap-probe/`; plan
`campaigns/llama31-8b-b200-serve-structural/PLAN.md`.

**Cell 9 — CLOSED-PARITY (2026-07-23, residual exhausted).** S1b pad-bucket
WIN already beats VibeSys (~1723 vs ~1571 frontier). Absolute residual S1c
indexed KV scatter STOP-parity (+0.5% <5%); S1d capacity-bucket graphs STOP
(`active_hist` 98.8% at B=16 —
`runs/qwen3-4b-b200-frontier-20260723/FRONTIER.md`). Archives:
`runs/qwen3-4b-b200-serve-{cbatch-pad,kv-scatter-pad}/`.

**Cell 9 — OPEN successor (owner continuation 2026-07-28).** The old closure
was against the VibeSys stretch anchor and predates the same-session SGLang
denominator plus the inherited serving wins. Current-tip S2 measured omoe
**2882.1** versus SGLang **5579.2 tok/s (0.517×)**. Decode graph replay is only
**47.5%** of the c16 wall; eager prefill owns **52.5%**, and **70.8%** of admit
groups remain G=1. S3 then independently landed context-bucketed attention
**2803.6→3191.3 (+13.83%)**, proving this reopened cell is not saturated.
Continuation is restricted to `QS5` singleton-prefill/admission first; the
decode-fp8 transfer remains parked behind its ~0.19× envelope discount and
quality razor. After QS5, owner-authorized `QS7/QS8` may build a finite
scenario dispatch table only where a fresh leaf-level profile projects ≥5%
c16; the old universal B=1 decode megakernel STOP remains binding. Evidence:
`runs/qwen3-4b-b200-serve-tip-remeasure/RESULT.md` and
`runs/qwen3-4b-b200-serve-attn-context-bucket/RESULT.md`.

**Cell 9 — owner-reopen after infrastructure-only stop accounting
(2026-07-28).** QS5 is a valid reproduction STOP, but both attempted QS5P
profiles produced zero c16 samples: one contract required an unmerged health
field and R2 suffered a worker/process stall past budget. The generic campaign
counter therefore overstated three qualified STOPs. On explicit owner
continuation, `owner-reopen` corrected the count to one and authorized exactly
one `gpt-5.6-sol/xhigh`, non-Fast QS5P-R3 measurement. QS6/QS7/QS8 remain
blocked until that profile names a guard-safe ≥5% exact-c16 consumer.

**Cell 9 — owner megakernel continuation after R3 release (2026-07-28).**
QS5P-R3 also produced zero evidence: after more than six hours it had no
RESULT, no source/evidence file, and no GPU child process. The owner explicitly
ordered GPU release and continued optimization along the megakernel frontier;
R3 is archived as infrastructure FAIL and does not increment the qualified
STOP count. QS7 is now ELIGIBLE as one profile-first scenario task. It may
implement a finite G=1 prefill graph/fusion portfolio only after its own
current-tip B200 discriminator conservatively sizes ≥5% served-wall headroom.
Persistent/CLC is conditional on ≥2×SM tiles or an independent multi-problem
queue; Orin performance numbers and sm_87 choices do not transfer.

**Cell 9 — QS7 two-graph WIN merged (2026-07-28); cell remains OPEN.**
Independent verification accepted the fixed B=1/T=64 admit Graph A plus the
existing B=16/K=256 decode Graph B: exact c16 pooled throughput improved
**3078.559→4654.812 tok/s (+51.20%)**, gate was **126/128 (98.4%) PASS**, and
rollback, accuracy/path, negative control, guard, and B=1 PP/TG were green.
QS8 is PARKED because the entire residual Graph A replay projects only
**3.53%** served wall, below the 5% dispatch razor. This result reaches about
**0.834×** the registered same-session SGLang 5579.2 anchor, so neither the
within-5% anchor closure nor the three-genuine-STOP closure criterion is met.
No successor dispatch is legal without a newly measured ≥5% consumer. Source:
`runs/qwen3-4b-b200-serve-two-graph-r2/RESULT.md`.

**Cell 10 — OPEN successor (owner continuation 2026-07-28).** The old
`llama31-8b-b200-serve-structural` control plane exceeded its wall budget and
lost the LS13–LS18 state tail, so it is not resumed. Its first-party run
evidence remains valid input: async SSE delivered +12.03%, block-scaled fp8
decode +7.24%, and the post-FP8 board reached **3103.12** versus SGLang
**4156.70 tok/s (0.7465×)** with a GPU-bound step. The completed-but-unmerged
LS18 branch reports combined-KV write plus fused-add-norm at
**4.2848→3.9123 ms/step** and **2921.71→3332.27 tok/s (+14.05%)**, but it lacks
fresh supervisor verification on current tip. Successor item `LS18R` must
requalify that exact mechanism before `LS19` may profile the remaining gap.
Owner-authorized `LS20` is a post-LS19, exact-shape batched-prefill
megakernel leaf, not permission for a whole-layer persistent kernel.
Evidence: `runs/llama31-b200-serve-postfp8-board/RESULT.md` and
`runs/llama31-b200-serve-nongemm-fusion-bundle/RESULT.md` (worker claim only).

**Cell 10 — successor campaign terminal without cell closure (manager
2026-07-28).** `llama31-8b-b200-serve-mechanism` freshly reconstructed LS18R
and merged the last WIN at **3066.663→3284.878 tok/s (+7.116%)**. LS19 then
established the latest valid framework authority at **3464.807 versus
4171.200 tok/s (0.83065×)** and isolated one guard-safe ≥5% mechanism. LS19C
fully tested that combined-KV producer continuation, removed all 32 scatters,
and saved 0.252122 ms/step, but its reverse-order retry was timing-invalid and
only +4.0229% nominal, so it remained default-OFF. The terminal LS21 board
also exhausted its sole retry without two valid opposite-order pairs (omoe
spans **6.341%** and **6.493%**); independent verification was green and the
complete board is archived, but its `BENCH_INVALID` diagnostic values are not
a performance conclusion. The campaign correctly stopped at three
consecutive STOPs and recorded Phase 6 as a measured SKIP. This is **not** a
`CLOSED-PARITY`, `CLOSED-SATURATION`, or `CLOSED-ROOFLINE` proposal: cell 10
remains OPEN, with no ELIGIBLE backlog item; LS20 remains BLOCKED at 2.1072%
ideal. A future dispatch requires a newly ELIGIBLE, current-tip, guard-safe
named mechanism with measured ≥5% headroom or a materially changed SLA.
Archives: `runs/llama31-b200-serve-{nongemm-bundle-recovery,post-ls18-attribution,kv-scatter-producer-fusion,terminal-saturation-audit}/`.

**Cell 1 — CLOSED-PARITY (2026-07-23, B30 probe STOP).** Brief owner frontier
reopen authorized weight-only only; B30 found no path that is both gate-green
and ≥0.15 ms/step. Flip back to CLOSED-PARITY. Archive
`runs/qwen3-4b-b200-tg-weight-only-probe/`.
**Cell 10 — OPEN / beat-PhyAI DONE, now pushing ~200 ms (owner override 2026-07-25).**
Pi05 ported **into omoe**; mizar-robo external anchor only. **Beat-PhyAI milestone MET
& MERGED: tip 316.0 ms < remeasured same-session PhyAI fair 332.54 ms (by 16.5 ms
median / 22.9 ms min), gate PASS @8e-3 (relerr 3.906e-3), verify ALL GREEN.** Owner
**declined the stop-proposal** and set a **new goal: ~200 ms cold tip.** Attribution
localized the gap to the **A-stage** (omoe already beat PhyAI on L by 57 ms, V by 4 →
vision/lean-L refuted). Beat-PhyAI stack (all default-ON, bit-identical-or-more-faithful):
**#2 adarms −15.4, #3 orch −5.08, #4 fused-a −31.55** (fixed-cost/launch-bound
kernel-count fusion, recipe `fused-expert-glue-kernel-count-floor-sm87`). Arc: 866 →
383.9 (mizar cold parity) → 316.0 (beats PhyAI) = 2.74×. **Path to ~200:** (1)
remaining A-glue whole-layer fused runner (gated-residual FMA + KV-cat, ~7 ms, if
net-positive); (2) **A-stage QUANT cell (owner reopen)** as the main lever (bf16 GEMM
+ attn already at the sm_87 floor). Profile-first, gate 8e-3, clean-room. 7 WIN / 5
ENABLE / 6 STOP. Settled-dead: FI single-kernel swap, whole-step/LA graph, GeGLU,
hd256 hand-flash, naive INT8 `_int_mm`, prefix-reuse/fewer-steps/unpad-M,
vision-static-graph, lean-lprefix-runner.

**Cell 9 — OPEN (owner 2026-07-23).** Authorizes serving-surface continuous-batch
work under the VibeSys OpenAI HTTP protocol (`concurrency 16 / duration 20 /
max_tokens 128 / temperature 0`). S1 landed **ENABLE** (FIFO
`prefill_slots` default-ON; microbench 7–18×; e2e not ≥5% under mixed
lengths — see `runs/qwen3-4b-b200-serve-cbatch-ttft/RESULT.md`). Same-day
VibeSys stretch anchor **~1592 tok/s**. Dispatch now against **S1b**
(pad-to-bucket). Guardrails: `omoe.gate` PASS + B=1 TG regress ≤3%.
*Close when:* within 5% of same-day VibeSys c16 **or** three genuine sub-5%
optimization cycles (CLOSED-SATURATION) with no ≥5% lever left.
Spec: `tasks/qwen3-4b-b200-serve-cbatch-pad.md`.

**Cell 8 — OPEN (owner 2026-07-22).** The independent recovery established a
green external-HF bootstrap and full Llama gate, including prefix, distinct
B=4, Paris, and rejecting negative controls (EXPERIENCE 2026-07-22
`bringup-independent-recovery`). Opening authorizes the Phase-0 exclusive-GPU
headroom task L0. It does **not** pre-judge launch-boundness: L1 stays BLOCKED
until the resulting wall/`nsys` artifact attributes at least the 5% WIN bar to
capturable overhead.

**Cell 8 — OPEN progress (2026-07-22).** Exclusive L0 evidence fired L1, and
the commit-backed `Llama.forward_static` adapter merged as a default-OFF ENABLE
(`ddad121`; archive `runs/llama31-b200-cuda-graph-land-r3/`). It is correct at
128/128 graph steps for both 4k and 8k and retains a green 98% gate/control.
The default-on runtime subsequently qualified and merged (`8311b66`): exclusive
paired wall 24.442->4.744 ms/token at 4k and 21.634->4.900 at 8k, graph
agreement 128/128 at both depths, full 98% gate/control green, eager kill
switch retained. The cell remains OPEN for Phase-2 residual attribution and a
fresh same-day SGLang anchor; close at parity with no >=1 ms lever, or after
three genuine sub-bar optimization cycles.

**Cell 8 — CLOSED-PARITY (2026-07-22).** The measurement-only post-graph run
and independent owner verification passed guard, smoke, and the full Llama
gate (126/128 = 98.4%; B=4/prefix/Paris PASS; negative controls convicted).
On the same exclusive physical B200, omoe measured **4.401755/4.506246
ms/token** at TG@4k/8k versus same-day SGLang 0.5.15 at
**4.385269/4.489926 ms/token**: only **0.016487/0.016320 ms** behind
(0.376%/0.363%), inside the 0.3 ms noise allowance. The largest executable
residual seam, RoPE plus K/V store, is only **0.652/0.656 ms/token** even at
its zero-cost ceiling, below the objective's >=1 ms post-parity continuation
rule. PP remained on its preserved eager path and served as a no-regression
guardrail. Archive: `runs/llama31-b200-postgraph-profile/`. *Reopen trigger:*
a same-manifest anchor moves TG behind by >=1 ms, or a gate-safe measured seam
with >=1 ms recoverable headroom appears.

**Cell 8 — PP scope CLOSED-PARITY (2026-07-23, campaign `llama31-8b-b200-pp`).**
The owner reopened the deferred **prefill** gap (Phase-0 provisional ~1.35× vs
SGLang). Attribution found B=1 BF16 prefill **COMPUTE-BOUND** (busy 96.7/99.0%,
launch gap 1–3% → bucketed-graph ANTI), fresh tip 58.99/124.98 vs SGLang
47.10/98.74. Three faithful, guard-clean, kill-switch-guarded fusions merged
default-ON: **SwiGLU epilogue** `64a769d` (−13%; DeepGEMM re-specialized N=28672),
**RoPE q+k fusion** `cc9ff8f` (−9–10%; flashinfer cos/sin-cache, 320→32 kernels),
**lm_head last-token slice** `84dbbe9` (−4.4/−5.0%; bit-identical for `logits[-1]`).
Final same-day exclusive parity (`runs/llama31-b200-pp-final-parity/`, verify ALL
GREEN, 9/9 clean/depth): omoe **43.97/94.47 ms** vs SGLang **45.25/100.85** =
**0.97×/0.94× — omoe ahead at both depths**, SLA (≤ SGLang×1.01 same-session) met.
Gate 126/128 = 98.4%, negative control convicts, TG untouched (guardrail held).
Residual saturated — SDPA cuDNN-flash near-roofline (FA4 ANTI), bf16 GEMMs
irreducible at B=1, block-scale fp8 ANTI at B=1 (stage-1 razor G9) — no gate-safe
≥1 ms lever remains. *Process note:* two merge branches (`…-swiglu-epilogue-land`
`64a769d`, `…-lmhead-slice` `84dbbe9`) committed mislabeled RESULT.md files (a
graph-decode doc and the rope doc respectively); the merged **code** is correct
and guard-verified, and the authoritative numbers are the postfuse-confirm +
final-parity RESULTs. *Reopen trigger:* a same-manifest anchor moves PP behind by
≥1 ms, or a gate-safe measured prefill seam with ≥1 ms recoverable headroom appears.

**Cell 1 — CLOSED-PARITY (2026-07-18).** Pinned metric graph decode ms/tok:
2.79–2.80 at gate, omoe 8–20% ahead of same-box SGLang TG (EXPERIENCE
2026-07-17 pp-tg / 2026-07-14 prefill-ttft anchor notes). The remaining
mechanism is GEMM bitwidth at M=1: gemm-headroom cycle (2026-07-14) recorded
STOP — ideal headroom exists (o_proj 2.97x) but **no installed kernel
converts** (TinyGEMM stalls under gate, FP8 act-quant slower, int8 unsupported
sm_100). Host-sync ledger closed (replay-vs-step delta 0.068 ms). Sub-bar tail
levers recorded sub-linear under graph (launch-count, qk-fusion ~1%).
*Reopen triggers:* a Marlin-class M=1 W8A16 GEMV importable on sm_100 (kept
variants in `omoe/backends/gemm.py` re-score via selftest); or a vLLM/SGLang
anchor overtaking omoe on the pinned metric at the same-manifest rerun.

**Cell 2 — CLOSED-PARITY (2026-07-22) → OPEN (owner 2026-07-22, same day).**
bf16 sub-claim was already CLOSED-ROOFLINE (2026-07-18; GEMMs ~99% cuBLAS
peak). The fp8 apples-to-apples SLA closed with **B28 selective DeepGEMM on
`down` alone** (default-on `d3f80af`): omoe FP8 PP **23.67 / 52.95** ms vs
SGLang FP8 **24.71 / 54.92**. Live board:
`docs/TIP-SCOREBOARD-qwen3-4b-b200.md`. Owner reopened for **absolute** PP
ceiling beyond SLA: explore-8 8/8 + Kernel-Harness transfer nominate B32
(B=1 qknorm+RoPE+KV fuse port) and B33 (B=1 norm→group-128 quant fold +
gate_up DG re-score = B29 reopen). B29 raw second-role remains STOP without
the fold. *Re-close triggers:* both B32/B33 resolve (WIN or STOP) and no
≥1.0 ms @8k lever remains; or owner parks.

**Cell 4 — CLOSED-PARITY (2026-07-18).** B=16 distinct decode 2.71 ms/step
closed the vLLM-class gap (vllm-decode-gap MERGED WIN, 2026-07-17); B=64 fair
distinct: short SLA cleared (3.34 vs ≤3.55, fair-distinct-v2 2026-07-16), long
6.15 vs ≤6.10 — a ~1% residual, below the 5% bar. Gate coverage for B≥16/64
merged (gate-b64-coverage). *Reopen trigger:* an SLA change or anchor move >5%.

**Cell 5 — PARKED (2026-07-18).** A3 (2026-07-16) returned the anchor
comparison to B200; the B300 ladder (2.61 ms/tok vs vLLM 2.44, ~6.5%) is
above the effect bar but the cell is owner-deprioritized and the box is
allocated elsewhere. *Reopen:* owner decision + B300 access; backlog items
retained.

**Cell 6 — OPEN, parity goal MET (2026-07-18).** Campaign goal (≥ ollama-F16
at 4k and 8k) exceeded: 71.6/68.6 t/s = 1.07x/1.05x, sync-free generate
(EXPERIENCE 2026-07-16). `lm_head` fp8+top4+dot is default-on. Path sits near
its measured weight-bandwidth ceiling — §3.2 territory. **Board B re-anchor
2026-07-24:** tip (mixed lm_head fp8) gen **76.9** vs SGLang fp8 **80.58**
@4k ≈ **4.6%** behind (was ~1.2% on 07-22 same-day; session absolute rates
vary — cite Δ). Fair bf16 ≈ SGLang bf16 parity. Residual = body weight HBM /
full-stack fp8 gap. ASSISTED cell (A3): no H1 claim. Archive
`runs/qwen35-2b-rtx5070-omoe-vs-sglang-20260724/`.

**Cell 7 — PARKED env-blocked (2026-07-18).** After the FlashInfer
chunk_gated_delta_rule win (1.35x/1.45x PP, 2026-07-17), two consecutive
REJECTED-STOP probes: residual top buckets mlp.gate_up ~18–20% / mlp.down ~15%
/ gdn.conv1d ~12% are real headroom, but every reuse candidate is blocked by
the box (sgl-kernel needs libnvrtc.so.12; cuDNN lacks
cudnnCausalConv1dForward) and custom kernels are out of reuse-first scope.
Not CLOSED-SATURATION (only 2 sub-bar cycles since the last ≥5% win).
*Reopen triggers:* env upgrade restoring either import, or owner widening
scope to custom kernels.

**2026-07-29 owner-facing closure proposal for cells 6–7.** Campaign
`qwen35-2b-rtx5070-beat-sglang` reached deterministic
`complete_with_skips` with 3/3 directions terminal, 61/61 recipes covered,
and no active task. Propose cell 6 → **CLOSED-PARITY**: independently measured
warm-steady decode is ~91.4 versus same-day SGLang fp8 88.73 (~1.03x), and the
preferred FlashInfer/cuDNN tail regressed 8.7%. Propose cell 7 →
**CLOSED-SATURATION (external SLA missed)**: the strongest verified
gate-safe widened board reaches 11315.5 versus SGLang fp8 14066.0 (0.804x);
residual down masks are 125/128, the passing `full_o` subset is −1.6%,
residency is PP-flat, and the exact preset recovery missed the strict repeated
bar at +4.9028% in one ordering. Tip defaults remain unchanged. Reopen only
for a measured ≥5% sm_120 FP8 GEMM/numerics mechanism, larger-VRAM owner
authorization, or a changed external contract. Evidence:
`campaigns/qwen35-2b-rtx5070-beat-sglang/REPLAN-2026-07-29-c14-closure.md`.
The table status remains owner-controlled until confirmation.

**2026-07-29 owner reopen supersedes the cell-7 closure proposal.** Cell 6
remains evidence-closed at decode parity. Cell 7 remains **OPEN** because the
owner explicitly reopened the unmet 0.804x Board-B result for a new
profile-led sm_120 FP8/numerics direction under `gpt-5.6-sol` max. This does
not reopen the exhausted C13/C14 mask-only, residency, or preset work. The
bounded eligible item is BACKLOG C15; its falsifier is three new candidates
without a gate-safe ≥5% C13-relative result or Board B ≥0.95x.

**2026-07-29 post-reopen owner-facing cell-7 closure proposal.** C15 consumed
the authorized three-candidate sm_120 FP8/numerics portfolio. Per-row MSE
scales and exact output-row repair both failed at 125/128. Sparse exact
K-column repair restored 252/256, but its initial +9.64%/+6.93% result did not
survive byte-exact recovery: the independently verified replay measured only
**+1.24%/+3.75%**, below the strict 5% bar in both orderings, and was archived
default-off. No source was merged; the canonical Board-B stretch therefore
remains **11315.5/14066.0 = 0.804x**, below 0.95. Propose cell 7 →
**CLOSED-SATURATION (external SLA missed)**. Reopen only for a supported
sm_120 backend with measured ≥1.193x applicable-kernel speedup and ≥5% e2e
projection, replicated ≥5% gate-safe numerics evidence, different hardware,
or a changed contract. Evidence:
`campaigns/qwen35-2b-rtx5070-beat-sglang/FRONTIER-2026-07-29-c15-closure.md`.
The deterministic campaign control plane accepted manifest `a17d2211fd0a` and
closed `complete_with_skips`; the table status remains owner-controlled until
confirmation.

---

## Protocol queue — what "done" means for the paper

The experiment ends when this list is empty (EXPERIMENT §7 + A4 governance),
not when optimization ideas run out. Optimization dispatch competes with these
for compute only by owner decision.

1. **H2 transfer test** (§5b): freeze the 5070+B200 source snapshot, declare
   the unseen target pair, run cold / recipes / full-transfer arms with fresh
   gate calibration. Primary endpoint: time-to-first verified win.
2. **Rubric discriminating power + outside-substrate cycle**:
   `tasks/llamacpp-transfer.md` (Part A score llama.cpp on the FORMALIZATION
   rubric; Part B one comprehend→change→verify→measure cycle there — a
   verified REJECT is a successful outcome).
3. **Ablations A–D** (§5): `orchestrate/ablate.sh`; C and D already have
   observational evidence, the runs make them controlled.
4. **B200 same-manifest, same-day vLLM+SGLang anchor rerun** (§7 PARTIAL) —
   required before the final production-anchor claim.
5. **Serving-metrics observation**: `tasks/qwen3-4b-war-peace-serving-metrics.md`
   (measurement only; cross-checks synthetic shapes against a real prompt).
6. **Quality-eval bring-up** (A5): `tasks/eval-quality-bringup.md` implements
   [docs/QUALITY-EVAL.md](docs/QUALITY-EVAL.md). **Precondition for any
   further semantic-class (fp8/quant) claim reaching a board** — including
   the results of backlog items B1/B2/B4.
7. **Ollama Q8_0 deployment board** (A5, cell 6):
   `tasks/qwen35-2b-rtx5070-ollama-q8-anchor.md` — the real-world deployment
   anchor; depends on item 6 for the ppl slice and Tier-2 harness (timing
   board is self-contained). Expected finding: ollama-Q8 may beat omoe-bf16
   on t/s; that defines the target for quant coverage, it does not reopen the
   cell-6 parity closure.
