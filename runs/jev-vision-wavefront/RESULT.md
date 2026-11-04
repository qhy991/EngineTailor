# jev-vision-wavefront — QUEUE #3: per-block GPU(attn)/ANE(MLP) vision pipeline

Branch `task/jev-vision-wavefront` (from merged main c70e7a572). Falsifier and
pricing receipts live on `task/jev-host-chain` @ 68330ddb3
(`runs/jev-vision-wavefront/handoff_probe.py`, `handoff.json`):
**handoff 0.533 ms/block** (feed 0.039 + copy_down 0.003 + copy_up/join 0.491),
20x under the 10.8 ms/block kill budget → GO. Unit economics from
`runs/jev-m4-vision-ane-probe`: ANE MLP 13.77 ms vs GPU 24.53 ms at N=4820
(1.89x, rel-RMSE 3.3e-3); ANE attention 14x slower (dead); whole-tower offload
dead. Fused tower body on row 655: 1729 ms; eager block 77.48 ms.

## Step 2 — build (this branch)

`enginetailor/models/jev/vision_ane.py` (new): per-block pipeline replacing the
fused `mx.compile` tower body when `JEV_VISION_ANE=1` (default off; fp16 mode
only — bf16 falls back to the fused path). Per block: attention sublayer on the
GPU (per-block compiled; cu_seqlens a closure constant as in the fused body),
post-attention sublayer (norm2→fc1→gelu-tanh→fc2) as one Core ML program on the
ANE at shape (1, pad, 1024), pad = round16(N), content-addressed cache
`~/.cache/enginetailor-jev-vision-ane/`. Diagonal overlap: block i+1's
attention pre-built + `mx.async_eval` while the host blocks on block i's
predict (text-wavefront pattern). Merger stays on the GPU (eager).
Wire-in: `kernels.py` `CompiledVisionTower.install()` — same patch point,
env-gated; `JEV_VISION_ANE` unset/0 = bit-exact incumbent.

## Step 3 — free-running semantics + timing (probe `free_running_probe.py`)

Rows 655 (4820 patches) and 673, one process, arm OFF (fused) then arm ON
(pipeline), 3 timed repeats per arm after warmup. Both Metal locks.

(pending)
