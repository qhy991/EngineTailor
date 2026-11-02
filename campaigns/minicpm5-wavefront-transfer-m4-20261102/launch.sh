#!/bin/zsh -l
set -euo pipefail

STUDY_ROOT=/Users/haiyan-mini/Agent4Kernel
STUDY_REPO=$STUDY_ROOT/et-wavefront-transfer-20261102/EngineTailor
STUDY_NAME=minicpm5-wavefront-transfer-m4-20261102
STUDY_ENV=$STUDY_ROOT/clef-m4-ane-env
STUDY_PY=$STUDY_ENV/bin/python
cd "$STUDY_REPO"

export PATH="$STUDY_ENV/bin:/opt/homebrew/bin:$PATH"
export PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export ENGINETAILOR_AGENT_PROFILE=$HOME/.config/enginetailor/agent-profile-glm-ds.json
export ENGINETAILOR_MANAGER=claude ENGINETAILOR_CAMPAIGN_WORKER=claude
export ENGINETAILOR_MANAGER_MODEL=glm-5.3 ENGINETAILOR_MANAGER_EFFORT=high
export ENGINETAILOR_CAMPAIGN_WORKER_MODEL=glm-5.3 ENGINETAILOR_CAMPAIGN_WORKER_EFFORT=high
export ENGINETAILOR_PYTHON=$STUDY_PY ENGINETAILOR_VENV=$STUDY_ENV
export ENGINETAILOR_CAMPAIGN_SUPERVISOR_PYTHON=$STUDY_PY
export ENGINETAILOR_SHELL_SETUP="export PATH=$STUDY_ENV/bin:/opt/homebrew/bin:\$PATH"
export ENGINETAILOR_MODEL_DIR=$STUDY_ROOT/models/MiniCPM5-2B/snapshots/f97400052a43d642bbc6e9975e2397e3ae6a6b52
export ENGINETAILOR_CAMPAIGN_GPUS=0
export ENGINETAILOR_ACCELERATOR_LOCK=$HOME/.cache/enginetailor/metal-measure.lock
export ENGINETAILOR_CLAUDE_WORKER_PERMISSION=bypass
export ENGINETAILOR_REQUIRE_VENDOR_CLOSURE=0 ENGINETAILOR_CODEX_FAST=0

# Tasks also acquire /tmp/enginetailor-metal.lock, in that order then this
# user lock. The CPU-only manager must not hold either lock across the campaign.
export ENGINETAILOR_SEMANTIC_REVIEW_REQUIRED=1
export ENGINETAILOR_SEMANTIC_RUNTIME=minicpm-mlx
export ENGINETAILOR_SEMANTIC_SUITE=$STUDY_REPO/targets/minicpm5-2b-m4-bf16-agent-v1/agent-suite.json
STUDY_BASELINE=$("$STUDY_PY" -c 'import json,re,sys; s=json.load(open(sys.argv[1])); c=s.get("substrate_commit", ""); assert s.get("substrate_kind")=="existing_target" and re.fullmatch(r"[0-9a-f]{40}",c), "canonical existing-target source binding missing"; print(c)' "campaigns/$STUDY_NAME/campaign_state.json")
export ENGINETAILOR_SEMANTIC_BASELINE=$STUDY_BASELINE
export ENGINETAILOR_SEMANTIC_BASELINE_VARIANT=candidate
export ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT=candidate
export ENGINETAILOR_SEMANTIC_REFERENCE=$STUDY_REPO/campaigns/$STUDY_NAME/baseline/semantic
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer
export SDKROOT=$DEVELOPER_DIR/Platforms/MacOSX.platform/Developer/SDKs/MacOSX27.0.sdk
export CC=$DEVELOPER_DIR/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang
export CXX=$DEVELOPER_DIR/Toolchains/XcodeDefault.xctoolchain/usr/bin/clang++

[[ -x "$STUDY_PY" && -f "$ENGINETAILOR_AGENT_PROFILE" ]] || {
  echo "prepared interpreter or agent profile missing" >&2
  exit 1
}
case "${1:-}" in
  "") exec "$STUDY_PY" -m enginetailor campaign start "$STUDY_NAME" ;;
  --replace-manager)
    # This affects this lane's manager only and requires the root's invocation.
    exec bash orchestrate/campaign/manager_start.sh "$STUDY_NAME" --replace
    ;;
  *) echo "usage: launch.sh [--replace-manager]" >&2; exit 2 ;;
esac
