#!/usr/bin/env bash
set -euo pipefail

trial_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)"
trial_dir="$trial_root/experiments/qwen3_tts_m4_e2e"
model_python="/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013/venv/bin/python"
source_root="/Users/haiyan-mini/.codex/worktrees/qwen-tts-metal-transfer/EngineTailor"
source_commit="282adc1dc5af4c48ffd17ea2f41e75cc5a24b7ee"
asset_root="/Users/haiyan-mini/Agent4Kernel/qwen-tts-m4-transfer-20261013"
evidence_parent="/Users/haiyan-mini/Agent4Kernel/qwen-tts-e2e-m4-evidence-20261014"

for required in "$model_python" "$source_root/enginetailor/models/qwen3_tts/mlx/generate.py" \
                "$asset_root/snapshot/model.safetensors" "$evidence_parent/originals.json" \
                "$evidence_parent/provenance.json"; do
    if [[ ! -e "$required" ]]; then
        printf 'Missing input: %s\n' "$required" >&2
        exit 2
    fi
done

run_root="$(mktemp -d "$evidence_parent/reboot-XXXXXXXX")"
printf 'Evidence directory: %s\n' "$run_root"
"$model_python" "$trial_root/.agents/skills/enginetailor-measurement-design/scripts/host_check.py" \
    --python "$model_python" --output "$run_root/host.json"

prepare() {
    local destination="$1"
    mkdir "$destination"
    cp "$evidence_parent/provenance.json" "$evidence_parent/originals.json" "$destination/"
    cp -R "$evidence_parent/originals" "$destination/"
}

measure() {
    local stage="$1" destination="$2"
    printf 'Running %s in %s\n' "$stage" "$destination"
    cd "$trial_root"
    /opt/homebrew/bin/timeout --signal=TERM --kill-after=30s 2400s \
        "$model_python" -m orchestrate.lock_run \
        --lock /Users/haiyan-mini/.cache/enginetailor/metal-measure.lock \
        --lock /tmp/enginetailor-metal.lock -- \
        "$model_python" "$trial_dir/runner.py" \
        --source-root "$source_root" --source-commit "$source_commit" \
        --assets "$asset_root" --output "$destination" \
        --stage "$stage" --blocks 5 > "$destination/$stage.log" 2>&1
}

prepare "$run_root/aa"
measure aa "$run_root/aa"
if ! "$model_python" "$trial_dir/summarize.py" --aa "$run_root/aa/aa.json" \
    --output "$run_root/aa-summary.json"; then
    printf 'A/A was not usable; A/B was not run. Inspect %s\n' "$run_root/aa-summary.json" >&2
    exit 2
fi
"$model_python" "$trial_root/.agents/skills/enginetailor-measurement-design/scripts/admission_power.py" \
    "$run_root/aa/aa.json" --blocks 5 > "$run_root/admission-power.json"

prepare "$run_root/ab1"
measure ab "$run_root/ab1"
"$model_python" "$trial_dir/summarize.py" --aa "$run_root/aa/aa.json" \
    --ab "$run_root/ab1/ab.json" --power "$run_root/admission-power.json" \
    --output "$run_root/ab1-summary.json"

if "$model_python" -c 'import json,sys; sys.exit(json.load(open(sys.argv[1]))["status"] != "first paired gain")' \
    "$run_root/ab1-summary.json"; then
    prepare "$run_root/ab2"
    measure ab "$run_root/ab2"
    "$model_python" "$trial_dir/summarize.py" --aa "$run_root/aa/aa.json" \
        --ab "$run_root/ab1/ab.json" --confirm "$run_root/ab2/ab.json" \
        --power "$run_root/admission-power.json" --output "$run_root/final-summary.json"
else
    cp "$run_root/ab1-summary.json" "$run_root/final-summary.json"
fi
printf 'Final report: %s\n' "$run_root/final-summary.json"
