#!/usr/bin/env bash
# Install SGLang (and matching torch) into conda env ane-anchors.
#
#   scripts/install_anchors.sh                 # auto-detect GPU → b200|b300
#   scripts/install_anchors.sh --target b300
#   scripts/install_anchors.sh --target b200
#   scripts/install_anchors.sh --target b200-cu129   # legacy CUDA 12
#   ANE_TARGET=b300 scripts/install_anchors.sh
#
# Profiles: targets/<name>.env  (CUDA index / torch pin — not hardcoded in this script)
# Package pin: requirements-anchors.txt  (sglang==0.5.15)
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
TARGET_ARG="auto"
ENV_NAME="${ANE_ANCHORS_ENV:-ane-anchors}"
PREFIX=""
SKIP_TORCH=0
DRY=0

while [[ $# -gt 0 ]]; do
  case "$1" in
    --target) TARGET_ARG="${2:-}"; shift 2 ;;
    --env) ENV_NAME="${2:-}"; shift 2 ;;
    --prefix) PREFIX="${2:-}"; shift 2 ;;
    --skip-torch) SKIP_TORCH=1; shift ;;
    --dry-run) DRY=1; shift ;;
    -h|--help)
      sed -n '2,16p' "$0"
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

PREFIX="$(detect_prefix)"
# Prefer $PREFIX/.tmp + .cache when writable; else $PREFIX/ane-data/...
if mkdir -p "$PREFIX/.tmp" "$PREFIX/.cache/pip" 2>/dev/null; then
  export TMPDIR="${TMPDIR:-$PREFIX/.tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/.cache/pip}"
else
  mkdir -p "$PREFIX/ane-data/tmp" "$PREFIX/ane-data/cache/pip"
  export TMPDIR="${TMPDIR:-$PREFIX/ane-data/tmp}"
  export PIP_CACHE_DIR="${PIP_CACHE_DIR:-$PREFIX/ane-data/cache/pip}"
fi
mkdir -p "$TMPDIR" "$PIP_CACHE_DIR"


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
  # Fallback: compute capability via python (if any torch is importable) or nvidia-smi.
  cap="$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -1 | tr -d ' \r' || true)"
  case "$cap" in
    10.3) echo b300; return ;;   # sm_103
    10.0|10.1) echo b200; return ;;
  esac
  echo "cannot auto-detect target (gpu='$name' cap='$cap'); pass --target b200|b300" >&2
  exit 1
}

TARGET="$(detect_target)"
PROFILE="$REPO/targets/${TARGET}.env"
COMMON="$REPO/targets/common.env"
REQ="$REPO/requirements-anchors.txt"

[[ -f "$PROFILE" ]] || { echo "missing profile: $PROFILE" >&2; exit 1; }
[[ -f "$REQ" ]] || { echo "missing $REQ" >&2; exit 1; }

# shellcheck disable=SC1090
set -a
[[ -f "$COMMON" ]] && source "$COMMON"
# shellcheck disable=SC1090
source "$PROFILE"
set +a

ENV_NAME="${ANE_ANCHORS_ENV:-$ENV_NAME}"

echo "=== install_anchors ==="
echo "target=$ANE_TARGET  sm=$ANE_SM  cuda_tag=$ANE_CUDA_TAG"
echo "env=$ENV_NAME  prefix=$PREFIX"
echo "torch=$ANE_TORCH_VERSION ($ANE_TORCH_INDEX)"
echo "TMPDIR=$TMPDIR  PIP_CACHE_DIR=$PIP_CACHE_DIR"
echo "sglang pin: $(grep -E '^sglang==' "$REQ" || echo from $REQ)"
echo

if [[ "$DRY" -eq 1 ]]; then
  echo "(dry-run) would: conda activate $ENV_NAME; pip install torch==$ANE_TORCH_VERSION --index-url $ANE_TORCH_INDEX; pip install -r $REQ"
  exit 0
fi

# shellcheck disable=SC1091
source <home> 2>/dev/null \
  || source "$PREFIX/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/miniconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || source "$HOME/anaconda3/etc/profile.d/conda.sh" 2>/dev/null \
  || { echo "conda not found" >&2; exit 1; }

if ! conda env list | awk '{print $1}' | grep -qx "$ENV_NAME"; then
  echo "creating conda env $ENV_NAME (python ${ANE_PYTHON:-3.12})"
  conda create -y -n "$ENV_NAME" "python=${ANE_PYTHON:-3.12}" pip
  if [[ -n "${ANE_CONDA_EXTRAS:-}" ]]; then
    # shellcheck disable=SC2086
    conda install -y -n "$ENV_NAME" -c conda-forge $ANE_CONDA_EXTRAS || true
  fi
fi

conda activate "$ENV_NAME"

python -m pip install -U pip setuptools wheel

if [[ "$SKIP_TORCH" -eq 0 ]]; then
  echo "--- torch $ANE_TORCH_VERSION ($ANE_CUDA_TAG) ---"
  python -m pip install \
    "torch==${ANE_TORCH_VERSION}" torchvision torchaudio \
    --index-url "$ANE_TORCH_INDEX"
fi

echo "--- sglang from $REQ ---"
# shellcheck disable=SC2086
python -m pip install -r "$REQ" ${ANE_SGLANG_EXTRA:-}

if [[ -n "${ANE_SGL_KERNEL_INDEX:-}" ]]; then
  echo "--- force sglang-kernel / sgl-deep-gemm from $ANE_SGL_KERNEL_INDEX (CUDA 12 path) ---"
  python -m pip install --force-reinstall sglang-kernel \
    --index-url "$ANE_SGL_KERNEL_INDEX" || \
  python -m pip install --force-reinstall sgl-kernel \
    --index-url "$ANE_SGL_KERNEL_INDEX" || true
  python -m pip install --force-reinstall sgl-deep-gemm \
    --index-url "$ANE_SGL_KERNEL_INDEX" --no-deps || true
fi

echo "--- verify ---"
python - <<'PY'
import sglang, torch
print("sglang", getattr(sglang, "__version__", "?"))
print("torch", torch.__version__)
print("cuda", torch.version.cuda, "available", torch.cuda.is_available())
if torch.cuda.is_available():
    print("gpu", torch.cuda.get_device_name(0))
    print("cc", ".".join(map(str, torch.cuda.get_device_capability(0))))
PY

echo
echo "install_anchors: DONE (target=$ANE_TARGET env=$ENV_NAME)"
echo "next: scripts/bench_progress.sh --anchors-only"
