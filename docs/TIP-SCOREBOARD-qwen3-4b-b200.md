# Tip scoreboard — Qwen3-4B / 1×B200

**As of 2026-07-23** · tip ≥ `e42c814` (B32s default-ON `ANE_B1_QK_FUSE` on
**bf16** board only; B28 `ANE_B1_FP8_DG_ROLES=down` under `ANE_PREFILL_GEMM=fp8`)
· SGLang 0.5.15 · torch 2.11.0+cu130.

**Environment manifest:** `b200-qwen3-4b-paper-numbers-torch211-partial-20260725`
([index](../paper/ENVIRONMENT-INDEX.md)). Contemporaneous boards used Torch
**2.11**; `environments/environment-b200.yml` / `environments/requirements-lock.txt` now document Torch
**2.13** install paths — freeze SHA+Torch **per cited row**, do not assume the
global lock.

This is the **live** B=1 PP/TG board. Older snapshots
(`runs/qwen3-4b-b200-post-win-scoreboard/`, `runs/qwen3-4b-pp-tg-4k8k/`,
`runs/qwen3-4b-b200-fp8-tip-scoreboard/`) remain historical; do not cite their
FP8 PP rows as current.

**Change↔delta ledger:** [`docs/OPTIMIZATION-LEDGER-qwen3-4b-b200.md`](OPTIMIZATION-LEDGER-qwen3-4b-b200.md) (merge ladder with before→after).

## Headline (B=1 graph)

| 指标 | Omoe | SGLang | 结论 |
|---|---:|---:|---|
| TG@4k，BF16 | **2.671** ms/token | 3.364 | Omoe 快 **20.6%** |
| TG@8k，BF16 | **2.805** | 3.800 | Omoe 快 **26.2%** |
| PP@4k，BF16 | **27.5** ms | 29.3 | **Omoe 快 ~6%**（B32s） |
| PP@8k，BF16 | **62.1** | 64.2 | **Omoe 快 ~3%**（B32s） |
| PP@4k，FP8 | **23.67** | 24.71 | **Omoe 快 4.2%**（过 SLA） |
| PP@8k，FP8 | **52.95** | 54.92 | **Omoe 快 3.6%**（过 SLA） |

### Sources

| row | provenance |
|---|---|
| TG@4k/8k BF16 | `runs/qwen3-4b-b200-post-win-scoreboard/RESULT.md` (2026-07-20 same-session). Decode path unchanged by B28/B32s. |
| PP BF16 | B32s WIN same-session A/B medians **27.5 / 62.1** ms (`runs/qwen3-4b-b200-b1-bf16-qk-fuse-salvage/`); fuse-OFF reference was 29.2/64.8. SGLang bf16 anchors still post-win 29.3/64.2. |
| PP FP8 omoe | B28 WIN + independent verify: median **23.672 / 52.953** ms (`runs/qwen3-4b-b200-b1-selective-deepgemm/`); verify **23.669 / 52.836**. Fuse hard-OFF under fp8. |
| PP FP8 SGLang | B28 SLA anchors **24.710 / 54.923** ms (`--quantization fp8`). |

### Defaults that produce the headline numbers

```bash
# BF16 PP (B32s default-ON QK fuse):
# unset ANE_PREFILL_GEMM  (or =bf16); kill: ANE_B1_QK_FUSE=0

# FP8 PP (B28 selective DeepGEMM down):
export ANE_PREFILL_GEMM=fp8   # implies ANE_B1_FP8_DG_ROLES=down; QK fuse hard-OFF
# kill switch: ANE_B1_FP8_DG_ROLES=0|off|rowwise
```

Gate: stage-1 **126/128 = 98.4%** PASS (all 8 stages) on both bf16-default and fp8 boards.

## Serve HTTP c16 (cell 9; VibeSys protocol)

| 配置 | median tok/s | median TTFT p50 | notes |
|---|---:|---:|---|
| omoe tip (post-B32s) | **1796** | **181 ms** | same-session 2026-07-23 retest; +11.6% vs VibeSys |
| VibeSys | **1609** | 192 ms | same protocol, sequential GPU0 |
| S1c KV scatter | STOP-parity (+0.5%) | — | not default-ON |

Source: `runs/qwen3-4b-b200-post-b32s-vs-vibesys-20260723/COMPARISON.md`
(supersedes frontier ~1723 vs ~1571).

## Batched prefill (primary campaign cell; not B=1)

| config | B16×512 | notes |
|---|---:|---|
| omoe bf16 tip | ~48.5–50.1 ms | SwiGLU + qknorm-fuse + gemm-tail |
| omoe fp8 DeepGEMM (default) | **~33.7 ms** | −13.5% vs prior rowwise; ahead of same-day SGL fp8 ~39.5 |
| SGLang fp8 | ~39.5–39.9 ms | batched one_batch |
| B35 quant-tail | STOP | no ≥5% recoverable class |

## What changed vs the 2026-07-22 B28 board

B32s flips **bf16** PP from ~parity-behind (~29.7/65.1) to **ahead** (~27.5/62.1)
via default-ON QK-norm+RoPE+KV-store fuse on the bf16 board only. FP8 PP / TG
unchanged. Cell 9 residual S1c/S1d and cell 1 B30 closed STOP.

## Reproduce

```bash
export ANE_MODEL_DIR=$DATA/models/Qwen3-4B
export CUDA_VISIBLE_DEVICES=<idle B200>
source ~/miniconda3/etc/profile.d/conda.sh && conda activate sglang
flock /tmp/ane-b200-gpu-$CUDA_VISIBLE_DEVICES.lock -c '
  ANE_PREFILL_GEMM=fp8 python -m omoe.models.qwen3.bench_pp_tg --arch qwen3 \
    --depths 4096,8192 --n-gen 128 --repeats 5 --warmup 2
'
```

## Follow-up

- **B29 STOP (2026-07-22):** `gate_up` second DeepGEMM role ≈0 ms @8k.
- **B34 (open):** fp8 bit-exact FI RMSNorm unlock of the same QK fuse.
- **B30/B35/S1c STOP (2026-07-23):** weight-only / quant-tail / serve scatter.