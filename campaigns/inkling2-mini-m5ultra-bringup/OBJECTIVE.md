# Inkling-2-Mini Apple M5 Ultra controlled bring-up

The user requested that EngineTailor adapt and optimize `thinkingmachines/Inkling-2-Mini`
on this local Metal machine, with the worker agents driven by Kimi K3
(`infini-ai/kimi-k3` through the magpie gateway on `127.0.0.1:3425`) rather than by
the default Claude routing group, and with the naive provider
(`naive/naive-n0.5-lite`, `naive/naive-n0.5-flash`) available as an alternative
agent. This preparation lane qualifies a new model family and its target before any
separate optimization campaign starts.

Target: `thinkingmachines/Inkling-2-Mini` revision
`b85c3cfa615fc413cc9af3379f491b963f3b586a`, weights cached locally at
`~/ApxInf-Model/Inkling-2-Mini` (19.526 GB); Apple M5 Ultra (`Mac17,15`), 80 GPU
cores, 36 CPU cores (12P+24E), 96636764160 bytes unified memory, macOS 27.0
(26A425), Metal 4, one accelerator. Workload: real text prompts cut from this
repository's own documentation at exactly 1024, 4096 and 16384 tokens, plus the 42
image-and-question cases of the ANEWeave t0311 suite as the non-text arm; batch one,
greedy, 128 generated tokens, EOS does not stop, fresh KV per request. Freeze the
prompt assets, the chat envelope and all sampling and stopping rules before trials.

The engine lane is **external**: Inkling-2-Mini runs in oMLX 0.8.2 and EngineTailor
does not reimplement its kernels. This is forced, not chosen — `mlx-lm` has no
`inkling2_loop` architecture on `main` (the upstream PR is `ml-explore/mlx-lm#2086`,
open and unmerged), oMLX ships the only implementation (`omlx/patches/inkling2/`),
and the published `mlx-community` oQ build was produced by oMLX's own oQ quantizer.
The lane follows the shape of the existing `enginetailor/models/mlx` and
`enginetailor/models/llamacpp` integrations: a gate, a bench, a smoke module, a
runner that imports its heavy dependencies lazily, and one additive `GATES` entry.
No `MODEL_SPECS` entry is added, because an external lane ships no
`enginetailor/models/<lane>/model*.py`.

The parent orchestrator owns controlled bootstrap on `campaign/*` and trusted judge
review. No optimization worker or persistent manager starts in this preparation
lane. Establish an independently cross-checked oracle, the unmodified oMLX path,
complete outputs, a corrupt negative control, a stock latency and stage profile, and
source-bound bootstrap evidence. Never change an existing oracle or claim an
unmeasured speedup. Runtime source stays in the campaign branch until final
independent target qualification.

Three arms are measured in the same windows and reported together, because they are
not the same checkpoint at different bit widths: the original `thinkingmachines`
checkpoint (NVFP4 experts on layers 0-19, MXFP8 on 20-23, BF16 attention, embedding,
head and draft), `mlx-community/Inkling-2-Mini-oQ4e-mtp` revision
`3eea042751cd296b7266628a8342c1749242e1fe`, and the same oQ build with its MTP draft
disabled. The measurement discipline is inherited from ANEWeave's EF0 locked-window
harness — both locks held in order, an A/A twin in every run before any paired
claim, and a cold KV per request — adapted to drive oMLX over HTTP instead of the
Clef worker binary. Cross-arm absolute numbers are context, never the win.

Two host facts were measured before the lane landed. General `sudo -n` is still
refused, so no unattended command can be escalated; energy is reachable through one
fixed-argument door only, the root-owned `/usr/local/sbin/ane-powermetrics`
wrapper plus its `/etc/sudoers.d/ane-weave-powermetrics` rule, which is why energy
is a secondary metric the work *can* measure rather than one it cannot. The second
fact is a trap rather than a limit: a system HTTP proxy on `127.0.0.1:7890` is
published through `scutil` and `urllib` honours it without honouring the system's
own bypass list, so a localhost request comes back as an empty `HTTP 503` that
looks like a broken server. The lane's runner opts out of proxies; anything added
later that talks to the local server must do the same.

Preparation is not an optimization result. Preserve prior experiments and all
downloaded assets. Do not push remote refs.

## Optimization stage (owner-authorized 2026-11-22, supersedes the earlier plan)

The bring-up acceptance items are closed (evidence:
`runs/inkling2-mini-m5ultra-bringup/phase0/`): teacher-forced GATE PASS 99.740%,
CONTROL PASS 49.740%, SEMANTIC PASS 7/7 with both controls convicted, a stored
baseline, A/A noise, and a timeline profile. The owner replaced the earlier
"Kimi-only, 8 h, three candidates" plan with the stage below.

**Goal.** Minimize end-to-end latency on the formal workload. Primary metric is
`suite_request_latency_s` from `python -m enginetailor.models.inkling2.e2e`: the
sum over cells of the median request latency (TTFT + generation time), equal
weights over e1k/e10k/e100k × o1024/o8192, batch 1, greedy, `ignore_eos`,
thinking budget 0, cold cache. Prefill tok/s, TTFT, TPOT and MTP acceptance are
reported for every cell. The stored baseline is measured once on the
unmodified oMLX path and every candidate is compared against it, bracketed by
sentinels; it is re-measured only when a sentinel says it is stale.

**Admission.** A candidate is admitted only when all of these hold on the
candidate itself, measured by the controller, not by the worker:

1. `python -m enginetailor.models.inkling2.gate` prints GATE PASS (teacher-forced
   top-1 >= 98%) and `--negative-control` prints CONTROL PASS.
2. `python -m enginetailor.models.inkling2.semantic` prints SEMANTIC PASS.
3. 0 garbled requests in the E2E run.
4. `suite_request_latency_s` improves beyond the A/A noise, and no single cell
   regresses beyond it (TTFT/prefill ~1%; TPOT and MTP acceptance ~3%, so a
   decode-side claim needs > 4%; `docs/CALIBRATION.md`).
5. A change of weight, KV or activation precision also reports reference NLL
   of the candidate output against the baseline output.

No threshold, oracle, gate, reference pin, prompt set or sampling envelope may
change. A lever that only keeps more of the model resident is a finding about
the machine, not a speedup.

**What may change.** Anything on the serving path: oMLX model settings, arm
choice, MTP depth and drafting, the shipped oMLX and mlx-vlm Python (patched on a
copy, never in `/Applications/oMLX.app`), Metal kernels, scheduling, precision
(weight, KV, activation, re-quantization), and new GPU+ANE execution. The manager
chooses directions, builds each task's flow, picks the models per task, and
keeps iterating from profile evidence; workers may start their own subagents.

**Required direction: GPU + ANE co-execution on the M5 Ultra.** The stage must
seriously explore using the GPU Neural Accelerators and the ANE together for
full compute use and latency hiding. It must not copy designs over. ANEWeave
(`~/Research/ane-weave`: `CONTENT.md` D-1..D-5, P-1..P-3) is the design
reference: intra-layer column split with a GPU-side merge, a placement ledger and
qualification gate, the marginal-trade rule, doubling-based critical-path
sensitivity, warm-keeping. The M5 Ultra probe (`~/Research/m5-probe/REPORT.md`)
fixes what transfers:

- one ANE per process (~18 TF); the second ANE needs a second process (~36 TF);
- a cliff above 128 tokens per call;
- an operator above ~32 MB of weights collapses;
- compute-bound GPU+ANE do not interfere, but bandwidth-bound work is zero-sum
  at ~1.07 TB/s;
- M1/M4 shares do not transfer (ceilings ~14% single ANE, ~25% dual).

oMLX already ships an ANE prefill path for qwen35 (`qwen35_ane_prefill_*`), a
layer-split prefill helper with an Inkling2 adapter, and NAX (GPU Neural
Accelerator) kernels — reuse what fits. The measured profile says decode is
host/launch-bound (GPU executes ~15% of decode wall), so the ANE's natural
consumers are token-parallel work (prefill, MTP verify), while decode needs
fewer encoders per token. Those are measured facts for planning, not a
prescribed design; offload counts only when it shortens the GPU critical path
end-to-end.

**Method.** Every task follows timeline → bottleneck op → per-op → per-layer →
end-to-end acceptance. It loads and cites the profiling skills
(`enginetailor-profiling`, `metal-profile-report` with its M5 notes,
`enginetailor-measurement-design`, `apple-ane` for ANE work) and the Metal
KernelWiki (`$ENGINETAILOR_METAL_KERNELWIKI/mwiki query ...`, cite page ids).

**Budget and boundaries.** 24 hours from launch, then the campaign stops: no
self-extension. At most two workers at a time on the one GPU; every model load,
benchmark and profile runs under the shared accelerator lock, and the stored
baseline server stays on port 8123. The trusted evaluators, gate, reference pin,
oracle and stored baseline are protected inputs. Do not push remote refs; do not
request general sudo; never print credentials.
