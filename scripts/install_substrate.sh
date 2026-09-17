#!/usr/bin/env bash
# Install the omoe *substrate* stack into conda env `ane`.
#
#   scripts/install_substrate.sh
#   scripts/install_substrate.sh --target b200
#   scripts/install_substrate.sh --target b300
#   scripts/install_substrate.sh --target b200-cu129   # legacy CUDA 12
#   scripts/install_substrate.sh --prefix /mnt/OS-oKqEXySb<home>
#
# Profiles: targets/<name>.env  (CUDA / torch / flashinfer indices)
# Keep this env SEPARATE from ane-anchors (see scripts/install_anchors.sh).
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ARG="auto"
ENV_NAME="${ANE_ENV:-ane}"
PREFIX=""
SKIP_TORCH=0
SKIP_SOTA=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET_ARG="${2:-}"; shift 2 ;;
    --env) ENV_NAME="${2:-}"; shift 2 ;;
    --prefix) PREFIX="${2:-}"; shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    --skip-sota) SKIP_SOTA=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help)
      sed -n '2,14p' "$0"
      exit 0
      ;;
    *)
      echo "unknown arg: $1" >&2
      exit 2
      ;;
  esac
done

detect_prefix() {
  if [[ -n "$PREFIX" ]]; then
    echo "$PREFIX"
    return
  fi
  if [[ -n "${ANE_PREFIX:-}" ]]; then
    echo "$ANE_PREFIX"
    return
  fi
  # Prefer large data mounts when present (this fleet's shared home).
  for cand in \
      "/mnt/OS-oKqEXySb/home/${USER:-anonymous}" \
      "/mnt/OS-oKqEXySb<home>" \
      "$HOME"; do
    if [[ -d "$cand" ]]; then
      echo "$cand"
      return
    fi
  done
  echo "$HOME"
}

detect_target() {
  if [[ -n "${ANE_TARGET:-}" && "$TARGET_ARG" == "auto" ]]; then
    echo "$ANE_TARGET"
    return
  fi
  if [[ "$TARGET_ARG" != "auto" ]]; then
    echo "$TARGET_ARG"
    return
  fi
  local name cap
  name="$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 | tr -d '\r' || true)"
  case "$name" in
    *B300*|*GB300*) echo b300; return ;;
    *B200*|*GB200*) echo b200; return ;;
  esac
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' \r' || true)"
  case "$cap" in
    10.3) echo b300; return ;;
    10.0|10.1) echo b200; return ;;
  esac
  echo "cannot auto-detect target (gpu='$name' cap='$cap'); pass --target b200|b300|b200-cu129" >&2
  exit 1
}

PREFIX="$(detect_prefix)"
TARGET="$(detect_target)"
PROFILE="$REPO/targets/${TARGET}.env"
COMMON="$REPO/targets/common.env"

[[ -f "$PROFILE" ]] || { echo "missing profile: $PROFILE" >&2; exit 1; }

# shellcheck disable=SC1090
set -a
[[ -f "$COMMON" ]] && source "$COMMON"
# shellcheck disable=SC1090
source "$PROFILE"
set +a

# Prefer $PREFIX/.tmp + .cache when writable; else $PREFIX/ane-data/...
# (shared mounts often leave .cache owned by a previous uid.)
if mkdir -p "$PREFIX/.tmp" "$PREFIX/.cache/pip" "$PREFIX/.cache/huggingface" 2>/dev/null; then
  export TMPDIR="${TMPDIR:-$PREFIX/.tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/.cache/pip}"
  export HF_HOME="${HF_HOME:-$PREFIX/.cache/huggingface}"
else
  mkdir -p "$PREFIX/ane-data/tmp" "$PREFIX/ane-data/cache/pip" "$PREFIX/ane-data/cache/huggingface"
  export TMPDIR="${TMPDIR:-$PREFIX/ane-data/tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/ane-data/cache/pip}"
  export HF_HOME="${HF_HOME:-$PREFIX/ane-data/cache/huggingface}"
fi
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR" "$HF_HOME"


SUB_TORCH="${ANE_SUBSTRATE_TORCH:-2.13.0}"
SUB_INDEX="${ANE_SUBSTRATE_TORCH_INDEX:-https://download.pytorch.org/whl/cu130}"
FI_CUBIN="${ANE_FLASHINFER_CUBIN_INDEX:-https://flashinfer.ai/whl}"
FI_JIT="${ANE_FLASHINFER_JIT_INDEX:-https://flashinfer.ai/whl/cu130}"

echo "=== install_substrate ==="
echo "target=$ANE_TARGET  sm=$ANE_SM  cuda_tag=$ANE_CUDA_TAG"
echo "env=$ENV_NAME  prefix=$PREFIX"
echo "torch=$SUB_TORCH ($SUB_INDEX)"
echo "TMPDIR=$TMPDIR"
echo "PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "HF_HOME=$HF_HOME"
echo

if [[ "$DRY" -eq 1 ]]; then
  echo "(dry-run) would: conda create -n $ENV_NAME; pip install torch==$SUB_TORCH; pip install -r requirements*.txt; flashinfer extras"
  exit 0
fi

# shellcheck disable=SC1091
source <home> 2>/dev/null \
  || source "$PREFIX/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || { echo "conda not found (looked under $PREFIX/miniconda3 and \$HOME)" >&2; exit 1; }

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "creating conda env $ENV_NAME (python ${ANE_PYTHON:-3.12})"
  conda create -y -n "$ENV_NAME" "python=${ANE_PYTHON:-3.12}" pip
fi

conda activate "$ENV_NAME"

python -m pip install -U pip setuptools wheel

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  echo "--- torch $SUB_TORCH ($ANE_CUDA_TAG) ---"
  python -m pip install "torch==${SUB_TORCH}" --index-url "$SUB_INDEX"
fi

echo "--- requirements.txt (excluding torch pin; already installed from CUDA index) ---"
REQ_FILTERED="$(mktemp)"
grep -v -E '^(torch==|#.*torch)' "$REPO/requirements.txt" > "$REQ_FILTERED" || true
# keep comments/other pins; drop only the torch== line
grep -v -E '^torch==' "$REPO/requirements.txt" > "$REQ_FILTERED"
python -m pip install -r "$REQ_FILTERED"
rm -f "$REQ_FILTERED"

if [[ "$SKIP_SOTA" -eq 0 ]]; then
  echo "--- requirements-sota.txt ---"
  python -m pip install -r "$REPO/requirements-sota.txt" || {
    echo "warning: requirements-sota.txt install hit an error; continuing with flashinfer extras" >&2
  }

  echo "--- flashinfer cubin / jit-cache ---"
  python -m pip install flashinfer-cubin --index-url "$FI_CUBIN" || true
  python -m pip install flashinfer-jit-cache --index-url "$FI_JIT" || true

  if [[ -n "${ANE_CUTLASS_EXTRA:-}" ]]; then
    python -m pip install "${ANE_CUTLASS_EXTRA}" || true
  fi
  if [[ -n "${ANE_TVM_FFI_EXTRA:-}" ]]; then
    python -m pip install "${ANE_TVM_FFI_EXTRA}" || true
  fi
fi

echo "--- verify ---"
python - <<'PY'
import sys
import torch
print("python", sys.version.split()[0])
print("torch", torch.__version__)
print("cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("cc", ".".join(map(str, torch.cuda.get_device_capability(0))))
try:
    import flashinfer
    print("flashinfer", getattr(flashinfer, "__version__", "?"))
except Exception as e:
    print("flashinfer", e)
try:
    import triton
    print("triton", triton.__version__)
except Exception as e:
    print("triton", e)
PY

echo
echo "install_substrate: DONE (target=$ANE_TARGET env=$ENV_NAME prefix=$PREFIX)"
echo "next: conda activate $ENV_NAME && python -m omoe.smoke"
echo "      hf download Qwen/Qwen3-4B   # if weights not cached under HF_HOME"
echo "      python -m omoe.gate 128"
