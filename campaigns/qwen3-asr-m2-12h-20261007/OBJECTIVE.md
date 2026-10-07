# Qwen3-ASR-1.7B / Apple M2 Metal / twelve-hour optimization

Owner request, 2026-10-07: download Qwen3-ASR from ModelScope and run EngineTailor
optimization for twelve hours locally on Metal; use gpt-6.1-sol xhigh and compare
against SGLang-Omni. Preparation is a distinct controlled bring-up lane.

## Fixed target and ownership

Target qwen3-asr-17b-m2-bf16-offline-v1: Qwen/Qwen3-ASR-1.7B, original BF16
ModelScope weights bound by targets/qwen3-asr-17b-m2-bf16-offline-v1/modelscope-manifest.json.
The weight/config revision is d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec; exact per-file
revisions and hashes govern artifact identity. Hardware is this Apple M2 with
17179869184 bytes unified memory, macOS15.7.3, one Metal GPU. Runtime MLX0.31.2;
independent reference qwen-asr0.0.6 / Transformers4.57.6 / PyTorch2.12.1.
Use the pinned environment.lock and local snapshot via ENGINETAILOR_MODEL_DIR.

Workload: six distinct real-speech clips, three Chinese and three English,
batch one, complete offline transcription, supplied language hint, empty context,
greedy decoding, maximum256 tokens, checkpoint EOS151643/151645, no heuristic
loop stop, no timestamps, no quantization. Exact inputs, preprocessing and
stopping protocol are owned by suite.json and the protected family contract.
No synthetic/repeated audio replaces the real-input gate. This bounded suite
is not a public ASR benchmark and cannot establish broad WER/CER quality.

The selected forward and generation live in enginetailor/models/qwen3_asr on
campaign/* and task/* only. Trusted contract, oracle, gate, semantic collector,
benchmark and source guard are reviewed independently. No worker changes them.
No unqualified runtime source enters main. No remote push is requested.

## Acceptance and measurement

Before search, freeze this experiment's official-reference trajectories and
original unoptimized MLX transcripts, complete token IDs/raw text/finish reasons,
source/model/audio hashes and settings. Never replace originals with accepted
candidate answers. Gate requires teacher-forced top1>=98% overall AND in each
language, on identical original trajectories, with corrupt output control.
Read every original/candidate transcript pair, record named semantic review of
omissions, inserted/replaced words, changed numbers/entities, gibberish and
truncation. Numerical PASS cannot replace semantic review. Unresolved pairs
block acceptance. Preserve unchanged baseline mistakes as baseline behavior.

Primary: equal-language geometric mean complete fixed-trajectory request
latency, from audio-file decoding/preprocessing through encoder, LM prefill and
decode. Model load and one full-suite warmup are excluded. Every request has
fresh KV state. Report complete free-running latency separately when output
length differs; shorter wrong answers are not speedups. Keep raw samples,
TTFT, decode time, audio preparation time and peak MLX memory.

Prospective stable-gain protocol: ten alternating ABBA/BAAB quartets, each arm
one warmed full-suite pass, repeats1, same immutable baseline/candidate source,
weights, inputs and settings. One paired log ratio per quartet compares the
two A and two B observations. Require overall ratio<1 and upper one-sided95%
Student-t confidence bound on mean paired log ratio<0, no case median latency
regression>3%, and all correctness/semantic gates. Require fresh independent
confirmation. Calibrate A/A before source search; if it fails, document a new
prospective protocol and re-calibrate without dropping failed evidence.
Any stable positive gain is eligible ENABLE; >=5% is only a major-WIN label.
Never lower a threshold or redraw a failed sample set after observing results.

SGLang-Omni external comparison must pin source, runtime path, precision and
same checkpoint/audio/prompt/stopping rules. Same-machine serial AB comparison
only. Label standalone native MLX callable timing separately from HTTP server
request timing. No CUDA result, quantized model or different output budget is
an equivalent BF16 Metal baseline. A dependency/compatibility blocker is
reported, never hidden by substituting another model/backend. Source reuse
from SGLang-Omni does not itself establish a performance comparison.

## Optimization and runtime budget

Twelve hours wall time from formal campaign creation; preparation lane is
separate. Maximum32 tasks, one worker at a time, default worker timeout60min.
Stop new optimization dispatch at hour11; reserve final hour for exact-tip
qualification and evidence. Do not extend the deadline on resume. At expiry,
retain unresolved work as stopped_incomplete, never claim saturation.

Manager and every worker MUST use Codex gpt-6.1-sol xhigh, fast=0, observable
Goal state. Start via python -m enginetailor campaign start, maintaining loop,
manager and deterministic supervisor. Parent bootstrap ceases planning once
manager is live. Supervisor independently verifies and archives every outcome.
After three STOPs, manager evidence-replans autonomously while budget remains.

All Metal model work uses /Users/haiyan-infiniai/.cache/enginetailor/metal-measure.lock;
no nested lock, no parallel reference/candidate loads, no interference with
other jobs. CPU preparation happens outside the device lock. Downloads complete
before search. Model/server processes terminate at each bounded measurement.

Read stock phase profile and recipes before selecting one mechanism at a time.
Required common coverage: audio preprocessing, audio encoder attention/conv,
LM attention/GQA, projection/MLP, allocation/KV reuse, host sampling/synchronization,
and graph compilation. Assess local subgraph, decoder-block and full decode-step
compilation separately; absence of CUDA does not close graph work on Metal.
Do not preserve routine rejects as runtime variants. Every unenabled direction
needs measured disposition and a concrete reopen condition.

Final delivery requires exact-source independent numerical+semantic+timing
qualification. Use existing export/publish/qualify machinery only when the new
family's target contract is actually supported. Unsupported delivery remains
explicitly incomplete; no invented hardware-qualified receipt.
