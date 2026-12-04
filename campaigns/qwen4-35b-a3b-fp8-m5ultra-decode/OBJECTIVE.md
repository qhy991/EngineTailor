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
benchmarks). The checkpoint is kept in the hub cache, pinned by revision, and is not
copied, converted, repacked or re-downloaded. It runs as it is. Workload: real text
prompts cut from this repository's own documentation at exactly 1024, 4096 and 16384
tokens, the same frozen windows the inkling-2 lane used; batch one, greedy, 128
generated tokens, EOS does not stop, fresh cache per request. Freeze the prompt
assets, the chat envelope and all sampling and stopping rules before trials.

The engine lane is **external**, and here that is a choice rather than the constraint
it was for Inkling-2-Mini. Qwen4 has day-0 upstream support in `transformers`,
`llama.cpp`, `vLLM` and `SGLang`, and runs on Apple Silicon through `mlx-lm` and
`mlx-vlm`. oMLX is still the reference because it is the most Qwen4-specific Metal
implementation available — it carries Qwen4 Metal kernels for QSA and the gated
residual, a dedicated `qwen4_exp` checkpoint path, PLE handling and MTP — and because
the inkling-2 lane's measurement tooling already drives oMLX over HTTP. The lane
follows the shape of the existing `enginetailor/models/mlx` and
`enginetailor/models/llamacpp` integrations: a gate, a bench, a smoke module, a
runner that imports its heavy dependencies lazily, and one additive `GATES` entry.
No `MODEL_SPECS` entry is added, because an external lane ships no
`enginetailor/models/<lane>/model*.py`.

The parent orchestrator owns controlled bootstrap on `campaign/*` and trusted judge
review. No optimization worker or persistent manager starts in this preparation
lane. Establish the unmodified oMLX path, a content-addressed Frozen Golden Capture,
a corrupt negative control, a stock latency and stage profile, and source-bound
bootstrap evidence. Never change an existing oracle or claim an unmeasured speedup.
Runtime source stays in the campaign branch until final independent target
qualification.

The checkpoint runs without conversion, and that is a correction to the earlier
reading of it. oMLX ships `omlx/patches/mlx_vlm_qwen4_exp_compat/`, a path written for
this exact layout, whose `virtual_ple.py` names "the official FP8 checkpoint" and
exposes the raw `F8_E4M3` PLE shards as streaming virtual tensors rather than
materializing them. Run against the local checkpoint, oMLX's own residency estimator
returns `supported: True`, 60.17 GB checkpoint, 20.48 GB PLE n-gram table, **63.17 GB
resident**, 41.67 GB with the PLE mmapped, and it does not force the PLE SSD offload at
a 96 GiB ceiling. oMLX's model of residency is the checkpoint's stored size plus five
percent, so the weights stay at their stored width and this fits with room for the
cache and activations. The estimator is header-based, so a real load is round 1's
proof, and the failure mode to watch is the allocator's peak on top of the 63 GB, not
the weight bytes. One byte fact still corrects the parked scoping doc, which says only
routed-expert weights are `F8_E4M3`: the PLE n-gram embedding is fp8 too, 20.48 GB, 34
% of the stored weight bytes, and that is what the `qwen4_ple_ssd_offload` knob targets.

Two runtime configurations of the one checkpoint are measured in the same windows and
reported together: MTP disabled, which is the paired baseline every optimization claim
is made against, and MTP enabled, the checkpoint's embedded native draft head. No
separate artifact exists per configuration. MTP is the largest published Metal-side
lever for this model (llama.cpp reports 22 % faster generation on an Apple M5 with GGUF
Q4_K_M and three draft tokens), so the record must say plainly which configuration each
round measures, and that a round-1 gain under MTP off is not the model's headroom.

This lane has **no independent oracle**. The inkling-2 lane's teacher-forced top-1
gate against an independently reproduced reference is unavailable, because the bf16
reference graph is 113.65 GB and cannot be resident on a 96 GiB box. The gate anchors
on a content-addressed Frozen Golden Capture taken from oMLX's own unmodified path,
plus teacher-forced top-1 over the frozen windows, and the follow-on win bar must say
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
the external lane, the registration, the Frozen Golden Capture and a real load of the
fp8 checkpoint. Round 2 runs the 4-check calibration and writes the owner sign-off
bundle, which is the two things the parked optimization contract needs to dispatch:
the `GATES` entry and the intake sha256. The trusted evaluators, the gate, the
reference pin and the frozen capture are protected inputs. Do not push remote refs; do
not request general sudo; never print credentials.
