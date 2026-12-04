# Qwen4-35B-A3B-FP8 Apple M5 Ultra controlled bring-up

The user requested that EngineTailor adapt and optimize `Qwen/Qwen4-35B-A3B-FP8` on
this local Metal machine, with the work driven automatically and the framework's own
automation validated in the process. This preparation lane qualifies a new model
family and its target before any separate optimization campaign starts.

Target: `Qwen/Qwen4-35B-A3B-FP8` revision
`7e689cc8aa1658cac9c3186dacd502852f312385`, weights cached complete in the Hugging
Face hub cache (33/33 shards, 60.16 GB as stored); Apple M5 Ultra (`Mac17,15`), 80
GPU cores, 96 GiB unified memory, macOS 27.2.1, Metal 4, one accelerator, mlx
0.32.4, oMLX 0.8.2 (0.8.5 is the version that published the Qwen4 M5-Ultra-80c
benchmarks). The checkpoint is not copied into `~/ApxInf-Model`: the hub snapshot is a
farm of relative symlinks into the shared `hub/blobs/` directory, so it is kept in
place and pinned by revision. Workload: real text prompts cut from this repository's
own documentation at exactly 1024, 4096 and 16384 tokens, the same frozen windows the
inkling-2 lane used; batch one, greedy, 128 generated tokens, EOS does not stop,
fresh cache per request. Freeze the prompt assets, the chat envelope and all sampling
and stopping rules before trials.

The engine lane is **external**, and here that is a choice rather than the constraint
it was for Inkling-2-Mini. Qwen4 has day-0 upstream support in `transformers`,
`llama.cpp`, `vLLM` and `SGLang`, and runs on Apple Silicon through `mlx-lm` and
`mlx-vlm`. oMLX is still the reference because it is the most Qwen4-specific Metal
implementation available — it carries Qwen4 Metal kernels for QSA and the gated
residual, PLE-to-SSD offload, and MTP — because the published `mlx-community` arms
are oMLX artifacts, and because the inkling-2 lane's measurement tooling already
drives oMLX over HTTP. The lane follows the shape of the existing
`enginetailor/models/mlx` and `enginetailor/models/llamacpp` integrations: a gate, a
bench, a smoke module, a runner that imports its heavy dependencies lazily, and one
additive `GATES` entry. No `MODEL_SPECS` entry is added, because an external lane
ships no `enginetailor/models/<lane>/model*.py`.

The parent orchestrator owns controlled bootstrap on `campaign/*` and trusted judge
review. No optimization worker or persistent manager starts in this preparation
lane. Establish the unmodified oMLX path, a content-addressed Frozen Golden Capture,
a corrupt negative control, a stock latency and stage profile, and source-bound
bootstrap evidence. Never change an existing oracle or claim an unmeasured speedup.
Runtime source stays in the campaign branch until final independent target
qualification.

The checkpoint decides what can be resident. It is blockwise fp8: 31,616 `F8_E4M3`
weights, each with a 128x128 `F32` `weight_scale_inv`, 64,361 tensors in all.
mlx 0.32.4 has an fp8 e4m3 dtype and Metal fp8 kernels, but its only packed fp8 mode
is `mxfp8` at group size 32, and every fp8 load path in the oMLX bundle dequantizes
first. Resident cost is therefore the bf16 graph, 113.65 GB, against 96 GiB, which
does not fit. The official fp8 checkpoint stays in the cache as the canonical
source and is not what the lane runs. One further correction to the parked scoping
doc, which states that only routed-expert weights are `F8_E4M3`: 137 tensors under
the PLE n-gram embedding are fp8 too, and they are 20.52 GB stored, 41.00 GB at
bf16 — 34 % of the stored weight bytes. oMLX ships a lever aimed at exactly this
(`qwen4_ple_ssd_offload`).

Three arms are measured in the same windows and reported together, because they are
not the same checkpoint at different bit widths: the official `Qwen/Qwen4-35B-A3B-FP8`
revision `7e689cc8aa1658cac9c3186dacd502852f312385` as the canonical source,
`mlx-community/Qwen4-35B-A3B-oQ4e-mtp` (pin the exact revision once resolved), and
the same oQ build with its MTP draft disabled, which is the paired baseline every
optimization claim is made against. An `oQ8e-mtp` arm is added if its measured peak
leaves headroom for the KV cache and activations. Cross-arm absolute numbers are
context, never the win. MTP is the largest published Metal-side lever for this model
(llama.cpp reports 22 % faster generation on an Apple M5 with GGUF Q4_K_M and three
draft tokens), so the record must say plainly that round 1 measures MTP-off and that
MTP-on is a later round's candidate, so no reader mistakes the round-1 gain for the
model's headroom.

This lane has **no independent oracle**. The inkling-2 lane's teacher-forced top-1
gate against an independently reproduced reference is unavailable, because a
113.65 GB bf16 graph cannot be resident on a 96 GiB box. The gate anchors on a
content-addressed Frozen Golden Capture taken from oMLX's own unmodified path, plus
teacher-forced top-1 over the frozen windows, and the follow-on win bar must say
that this anchor is strictly weaker.

Two host facts are carried from the inkling-2 lane and still hold. General `sudo -n`
is refused, so no unattended command can be escalated, and energy is reachable only
through the root-owned `/usr/local/sbin/ane-powermetrics` wrapper and its
`/etc/sudoers.d` rule, which is why energy is a secondary metric the work can
measure rather than one it cannot. A system HTTP proxy on `127.0.0.1:7890` is
published through `scutil`, and `urllib` honours it without honouring the system's
own bypass list, so a localhost request returns an empty `HTTP 503` that looks like a
broken server; the runner must opt out of proxies.

The external Peer Anchor is llama.cpp with `ggml-org/Qwen4-35B-A3B-GGUF` at Q6_K,
and the same with `--spec-type draft-mtp --spec-draft-n-max 3`, recorded with the
exact build named. If llama.cpp is not installed, record the anchor as unavailable
rather than substituting a number from elsewhere.

Preparation is not an optimization result. Preserve prior experiments and all
downloaded assets. Do not push remote refs.

## Budget and boundaries

Six hours wall, at most two measurement rounds, one worker, and it runs under the
parent orchestrator rather than a persistent campaign manager. Every model load,
benchmark and profile runs under the shared accelerator lock
(`/tmp/enginetailor-metal.lock`, the lock minimax-h3 stage3 holds), so Qwen4
measurement serializes against the live campaign; residency does not serialize, and
running two resident models on this box is the thin margin to watch. Round 1 lands
the external lane, the registrations, the arms and the Frozen Golden Capture. Round
2 runs the 4-check calibration and writes the owner sign-off bundle, which is the
two things the parked optimization contract needs to dispatch: the `GATES` entry and
the intake sha256. The trusted evaluators, the gate, the reference pin and the frozen
capture are protected inputs. Do not push remote refs; do not request general sudo;
never print credentials.
