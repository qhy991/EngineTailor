#!/usr/bin/env bash
# How to use local comparison engines on this machine (RTX 5070 Laptop 8GB / WSL2).
#
#   bash scripts/use_anchors.sh
#   source scripts/use_anchors.sh   # also activates ane-anchors
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
QWEN35="${ANE_MODEL_DIR:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc}"
BF16="${ANE_QWEN3_DIR:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B/snapshots/1cfa9a7208912126459214e8b04321603b3df60c}"
AWQ="${ANE_AWQ_DIR:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3-4B-AWQ/snapshots/74d4bd2bd4bff9cafc9345221320bffb08b406a3}"

cat <<EOF
=== omoe local anchors (Qwen3.5-2B primary) ===

| engine | env / binary              | model on this 8GB laptop      | status |
|--------|---------------------------|-------------------------------|--------|
| omoe   | conda activate ane        | Qwen3.5-2B bf16               | ok     |
| vLLM   | conda activate ane-anchors| Qwen3.5-2B bf16 (offload+64)  | ok     |
| SGLang | conda activate ane-anchors| Qwen3.5-2B bf16               | ok     |
| Ollama | /snap/bin/ollama          | qwen3.5:2b-bf16 (F16)         | ok     |

Note: default ``qwen3.5:2b`` is **Q8_0**. Fair peer is ``qwen3.5:2b-bf16``.

Unified bench (same TTFT / decode_tok_s / wall_tok_s schema):
  conda activate ane && python scratch/bench_qwen35_unified.py omoe
  conda activate ane-anchors && export VLLM_WSL2_ENABLE_PIN_MEMORY=1
  python scratch/bench_qwen35_unified.py vllm
  python scratch/bench_qwen35_unified.py sglang
  PATH=/snap/bin:$PATH python scratch/bench_qwen35_unified.py ollama
  python scratch/bench_qwen35_unified.py summarize

Smoke:
  ollama run qwen3.5:2b-bf16
  conda activate ane && python -m omoe.models.qwen35.run "What is the capital of France?" 32
  conda activate ane-anchors && export VLLM_WSL2_ENABLE_PIN_MEMORY=1
  python scratch/smoke_anchors.py vllm --quantization none
  python scratch/smoke_anchors.py sglang --quantization none

Legacy Qwen3-4B (tight on 8GB; use AWQ):
  python scratch/smoke_anchors.py vllm --quantization awq
  python scratch/smoke_anchors.py sglang --quantization awq

Only one GPU engine at a time.

Paths:
  qwen3.5-2b: $QWEN35
  qwen3-4b:   $BF16
  awq:        $AWQ
EOF

if [[ "${BASH_SOURCE[0]}" != "$0" ]]; then
  # shellcheck disable=SC1091
  source "$HOME/miniconda3/etc/profile.d/conda.sh"
  conda activate ane-anchors
  export VLLM_WSL2_ENABLE_PIN_MEMORY=1
  export HF_HOME="${HF_HOME:-$HOME/.cache/huggingface}"
  export HF_HUB_DISABLE_XET=1
  export ANE_MODEL_DIR="$QWEN35"
  export ANE_QWEN3_DIR="$BF16"
  export ANE_AWQ_DIR="$AWQ"
  export PATH="/snap/bin:${PATH}"
  cd "$REPO"
  echo
  echo "Activated: ane-anchors (ANE_MODEL_DIR=Qwen3.5-2B)"
fi
