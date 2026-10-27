#!/usr/bin/env bash
# End-to-end trial of the final Predictor MLP frontier 944fd18d: one smoke call, then
# palindromic A/T/B timing blocks (12 valid, at most 16). Both Metal locks are held per stage.
set -euo pipefail

trial_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
trial_dir="$trial_root/experiments/qwen3_tts_m4_e2e"
model_python="/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/venv/bin/python"
source_root="/Users/haiyan-mini/.codex/worktrees/qwen-tts-metal-transfer/EngineTailor"
source_commit="282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee"
asset_root="/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013"
originals="/Users/haiyan-mini/Agent4Kernel/qwen-tts-e2e-m4-evidence-20261014"
run_root="${1:?usage: bench_final.sh EVIDENCE_DIR}"

mkdir "$run_root"
cp "$originals/provenance.json" "$originals/originals.json" "$run_root/"
cp -R "$originals/originals" "$run_root/"
"$model_python" "$trial_root/.agents/skills/enginetailor-measurement-design/scripts/host_check.py" \
    --python "$model_python" --output "$run_root/host.json"

for stage in smoke timing; do
    case $stage in smoke) limit=900s;; timing) limit=6600s;; esac
    cd "$trial_root"
    PYTHONPATH="$trial_root/.agents/skills/enginetailor-measurement-design/scripts" \
    /opt/homebrew/bin/timeout --signal=TERM --kill-after=30s "$limit" \
        "$model_python" -m orchestrate.lock_run \
        --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock \
        --lock /tmp/enginetailor-metal.lock -- \
        "$model_python" "$trial_dir/final_trial.py" \
        --source-root "$source_root" --source-commit "$source_commit" \
        --assets "$asset_root" --output "$run_root" --stage "$stage" > "$run_root/$stage.log" 2>&1
    tail -1 "$run_root/$stage.log"
done
