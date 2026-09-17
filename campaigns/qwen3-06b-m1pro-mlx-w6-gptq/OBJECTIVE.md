# OBJECTIVE — Qwen3-0.6B / M1 Pro / GPTQ-corrected native W6

## Owner-authorized campaign cell

- **Cell:** `14`.
- **Status:** **OPEN** (owner continuation toward the M1 Pro hardware limit).
- **Backlog:** `M4W6Q`, **ELIGIBLE**.
- **Predecessor:** `qwen3-06b-m1pro-mlx-w6-product`, independently verified,
  archived, and closed with no default change.
- **Changed premise:** the fixed native affine-W6 product candidate established
  that public per-group min/max rounding is not accurate enough at the frozen
  seven-role scope: it scored 122/128 main and 62/64 B4. It did not test
  calibration-aware codes. MLX `quantized_matmul` consumes externally prepared
  packed codes/scales/biases and its public `mx.quantize(..., bits=6,
  group_size=64)` emits the native six-bit layout. The installed MLX-LM GPTQ
  implementation supplies Hessian/error-feedback machinery for Qwen linear
  layers. Exercise exactly one pre-registered GPTQ-corrected W6 artifact at the
  identical bits/group/role/M scope. No role/layer/group search or favorable
  retry is authorized.

## Fixed target

| Field | Value |
|---|---|
| Model | `Qwen/Qwen3-0.6B` at revision `c1899de289a04d12100db370d81485cdf75e47ca` |
| Hardware | one Apple M1 Pro, 14-core GPU (`applegpu_g13s`), 16 GiB unified memory, Metal 4 |
| Runtime | immutable SoundMind venv: Python 3.11.2, MLX 0.31.2, mlx-lm 0.31.3 |
| Engine | current native default `cached-norm-rope-gate-up-compiled-w8-scoped-lmhead` |
| Workload | B=1, prompt 512, output 128, max context 2048, greedy no-think |
| Locked best | gate 127/128, B4 64/64, split 2/2, Paris; 11.117 ms/token |
| Fresh predecessor baseline | 127/128, B4 64/64; 12.722396 ms/token on the noisy host |
| Rejected plain W6 | 122/128, B4 62/64; unpaired 12.430333 ms/token, not a speed claim |
| External reference | Ollama Q8_0: 14.030 ms/eval-token and 15.317 ms/wall-token |

Memory and one-time artifact preparation cost are disclosed but do not reject a
decode-latency win. Steady-state model-load, TTFT, and request-e2e regressions
remain protected and must be reported.

## Measured headroom and claim boundary

The candidate keeps the predecessor's exact native W6 Metal execution shape,
packed bytes, dispatch count, and seven-role scope:

- the real-weight roofline gives an **8.65% nominal all-projection ceiling**
  against the locked 11.117 ms/token anchor;
- archived raw W6 role medians sum to about **0.546 ms/token (4.8–4.9%)** but
  failed their stability bar and remain diagnostic only;
- the predecessor's unpaired full-gate timing moved by about **−2.30%**, also
  diagnostic only because quality failed and no balanced product A/B ran;
- changing codes/scales/biases cannot make the same W6 kernel faster. It can
  only make the existing physical speed opportunity admissible by recovering
  at least four main and one B4 agreement.

This is a deliberately final discriminator. Only the frozen same-process
product A/B can establish a >=5% win. If calibrated W6 passes quality but
misses the product bar, no alternate calibration values can create runtime
speed and the direction closes.

## Frozen calibration and implementation policy

1. Reuse the rejected implementation from commit `30f14d77` and the accepted
   W8 composition. Do not retype parity arithmetic or change the native
   execution path.
2. Use the MLX-LM calibration corpus at immutable URL
   `https://gist.githubusercontent.com/tristandruyen/9e207a95c7d75ddf37525d353e00659c/raw/571fda718462de863e5a0171078c175420c7649a/calibration_data_v5_rc.txt`;
   require SHA-256
   `2a0118c633250aad448cfc2d103e10a731af6974dab1738ca19261fce3587b80`.
   The Manager must freeze seed, segment length, calibration count, held-out
   count, damping, and the tied-table objective in TASK.md before dispatch.
   Gate prompts and gate token outcomes may never be calibration or tuning
   data.
3. Reuse MLX-LM GPTQ Hessian/error-feedback logic. Final packed arrays must be
   emitted by public MLX six-bit affine quantization or a byte-exact tested
   equivalent, and consumed by the unchanged public native
   `mx.quantized_matmul` / `QuantizedEmbedding`.
4. Treat the tied `embed_tokens`/`lm_head` table explicitly. The same frozen
   packed table serves both M=1 gather and `as_linear`; M>1 remains the
   accepted BF16 table. Pre-register one deterministic output-error objective
   before seeing the gate.
5. Artifact cache keys must cover model revision and manifest, algorithm
   version, corpus hash, tokenizer, all calibration parameters, bits/group/
   scope, and MLX version. Validate hashes on every load. A missing cache may
   deterministically rebuild; a stale/mismatched cache must never be consumed.
6. Do not mutate the shared venv or `site-packages`. Import installed routines
   or implement a surgical repo-local adaptation. Generated packed weights are
   evidence/cache artifacts, never committed to git.

## Mandatory decision sequence

1. Smoke and record one fresh unchanged-default gate.
2. Build exactly one default-OFF candidate. Before the model gate, prove:
   - W6 pack/dequant/QMM agreement on synthetic and real-shaped tensors;
   - fused gate/up orientation;
   - tied gather plus tied `as_linear`;
   - deterministic artifact/cache manifest;
   - M=1 uses calibrated W6 and every M>1 path remains accepted BF16.
3. Report a fixed held-out calibration-corpus quality comparison against BF16
   and plain affine W6. This is diagnostic and may reject catastrophic drift;
   it may not replace or relax the sacred gate.
4. Run one candidate gate and exact negative control. Minimum counts remain
   main >=126/128, B4 >=63/64, split 2/2, Paris, and control 0/128 plus 0/64.
   If quality fails, STOP before product timing.
5. Only after gate PASS, run exactly one balanced schema-v2 product A/B: two
   warmups per arm, six ABBA/BAAB blocks, B/A <=0.950, every block negative,
   population CV <=3%, TTFT/request-e2e regressions <=3%.
6. Only a complete product WIN may graduate the identical calibrated artifact
   policy to a native default with a kill switch, followed by independent
   supervisor guard, smoke, gate/control, and product re-measure. Increased
   memory is disclosure-only.

## Stop rules

- Exactly one calibration recipe and one candidate. No post-gate change of
  seed, corpus subset, damping, scales, clipping, tied-table objective, roles,
  layers, bits, group size, or M threshold.
- Any pack/oracle/cache failure, gate miss, negative-control miss, product
  B/A >0.950, non-negative block, CV >3%, or protected regression is STOP.
- Do not try W4, AWQ norm folding, mixed W4/W6, selective masks, a custom Metal
  kernel, host/device timer retries, or a MegaKernel consumer.
- A STOP closes Cell 14 at `CLOSED-SATURATION`. A WIN may reopen only a fresh,
  separately measured >=5% post-W6 residual; it does not automatically admit a
  MegaKernel.

## Scope, budget, and agents

- One task, one worker, <=12 wall-hours, one product draw, one STOP budget,
  auto-merge only for a supervisor-verified `WIN + default_on=true`.
- Every Metal/model command holds `/tmp/ane-m1pro-metal.lock`.
- Manager and worker: Codex `gpt-5.6-sol`, reasoning `xhigh`, standard service
  tier, Fast mode disabled.
- Preserve unrelated dirty paper, exporter, quantization-substrate, test, and
  run files in the main worktree.
