#!/usr/bin/env bash
# Llama-3.1-8B tip requalification — B=1 gate + exact c16 authority board.
# Intended host: exclusive B200 with:
#   ANE_MODEL_DIR=/data/models/Llama-3.1-8B-Instruct
#   conda env with omoe + SGLang 0.5.15
#   VibeSys c16 client (see runs/llama31-b200-serve-postattn-scoreboard/TASK.md)
#
# Closes paper/LLAMA31-8B-B200-SYSTEMATIC-RESULTS.md §8 items:
#   - Re-qualify B=1 TG guardrail / gate_llama on current tip
#   - Fresh exact c16 omoe vs SGLang (warmup + 5 retained runs)
#
# Usage:
#   export CUDA_VISIBLE_DEVICES=<idle B200>
#   flock /tmp/ane-b200-gpu-$CUDA_VISIBLE_DEVICES.lock \
#     bash scripts/llama31_b200_tip_requal.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

: "${ANE_MODEL_DIR:?set ANE_MODEL_DIR to Llama-3.1-8B-Instruct shard}"
: "${CUDA_VISIBLE_DEVICES:?set CUDA_VISIBLE_DEVICES to exclusive B200 index}"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
# Historical B200 lane used `sglang` env; fall back to ane.
if conda env list | awk '{print $1}' | grep -qx sglang; then
  conda activate sglang
else
  conda activate ane
fi

export TMPDIR="${ANE_TMPDIR:-${TMPDIR:-/tmp}}"
export ANE_MODEL_REPO="${ANE_MODEL_REPO:-meta-llama/Llama-3.1-8B-Instruct}"
mkdir -p "$TMPDIR"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
DAY="$(date +%Y-%m-%d)"
GIT_SHA="$(git rev-parse HEAD)"
GIT_SHORT="$(git rev-parse --short HEAD)"
GPU_ID="${CUDA_VISIBLE_DEVICES}"
LOCK="/tmp/ane-b200-gpu-${GPU_ID}.lock"
OUTDIR="$REPO/runs/llama31-b200-tip-requal-${TS}"
EVID="$OUTDIR/evidence"
mkdir -p "$EVID/omoe" "$EVID/sglang" "$EVID/gate"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUTDIR/raw.log"; }

{
  echo "date_local=$DAY"
  echo "date_utc=$TS"
  echo "tip_sha=$GIT_SHA"
  echo "tip_short=$GIT_SHORT"
  echo "model_dir=$ANE_MODEL_DIR"
  echo "gpu_id=$GPU_ID"
  echo "gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -1)"
  echo "lock=$LOCK"
} | tee "$OUTDIR/META.txt"

: > "$OUTDIR/raw.log"
log "llama31 tip requal start tip=$GIT_SHORT"

# ---------- B=1 gate + TG guardrail ----------
log "gate_llama 128"
flock "$LOCK" -c "python -m omoe.models.llama.gate 128" 2>&1 | tee "$EVID/gate/gate_llama_128.log"
log "gate_llama negative control"
flock "$LOCK" -c "python -m omoe.models.llama.gate 128 --negative-control" 2>&1 | tee "$EVID/gate/gate_llama_neg.log"

log "B=1 PP/TG board with --require-noise"
flock "$LOCK" -c "
  python -m omoe.models.llama.bench --pp 4096,8192 --tg 4096,8192 --decode 64 --path fast \
    --require-noise --json-out '$EVID/gate/bench_llama_b1.json'
" 2>&1 | tee "$EVID/gate/bench_llama_b1.log"

# ---------- exact c16 authority (omoe then SGLang) ----------
# Prefer the same VibeSys client used by LS9 when present.
VIBESYS_PY="${VIBESYS_BENCH_PY:-}"
if [[ -z "$VIBESYS_PY" ]]; then
  CAND=(
    "$HOME"/vibesys/exp_env/*/workspace/.venv/bin/python
  )
  for p in "${CAND[@]}"; do
    if [[ -x "$p" ]]; then VIBESYS_PY="$p"; break; fi
  done
fi
VIBESYS_BENCH="${VIBESYS_BENCH:-}"
if [[ -z "$VIBESYS_BENCH" && -n "$VIBESYS_PY" ]]; then
  root="$(dirname "$(dirname "$(dirname "$VIBESYS_PY")")")"
  if [[ -f "$root/benchmark/benchmark.py" ]]; then
    VIBESYS_BENCH="$root/benchmark/benchmark.py"
  fi
fi

run_c16_client() {
  local url="$1" out_json="$2"
  if [[ -n "$VIBESYS_PY" && -n "$VIBESYS_BENCH" ]]; then
    "$VIBESYS_PY" "$VIBESYS_BENCH" \
      --url "$url" --concurrency 16 --duration 20 --max-tokens 128 \
      --temperature 0 --output-json "$out_json"
  else
    log "ERROR: VibeSys c16 client not found; set VIBESYS_BENCH_PY and VIBESYS_BENCH"
    return 2
  fi
}

OMOE_PORT=18133
SGL_PORT=18134

log "boot omoe serve_openai c16 on :$OMOE_PORT"
flock "$LOCK" -c "
  python -m omoe.serve_openai --arch llama --host 127.0.0.1 --port $OMOE_PORT \
    --capacity 16 --max-len 2048
" >"$EVID/omoe/server.log" 2>&1 &
OMOE_PID=$!
cleanup() {
  kill "$OMOE_PID" 2>/dev/null || true
  kill "$SGL_PID" 2>/dev/null || true
}
trap cleanup EXIT

# wait health
for i in $(seq 1 60); do
  if curl -sf "http://127.0.0.1:$OMOE_PORT/health" >/dev/null; then break; fi
  sleep 2
done

log "omoe c16 warmup + 5 retained"
run_c16_client "http://127.0.0.1:$OMOE_PORT" "$EVID/omoe/c16_warmup.json" || true
for r in 0 1 2 3 4; do
  run_c16_client "http://127.0.0.1:$OMOE_PORT" "$EVID/omoe/c16_r${r}.json"
done
kill "$OMOE_PID" 2>/dev/null || true
wait "$OMOE_PID" 2>/dev/null || true
OMOE_PID=""
sleep 5

log "boot SGLang bf16 c16 on :$SGL_PORT (edit launch to match LS9 RESULT)"
# Placeholder: operators should paste the exact LS9 SGLang launch from
# runs/llama31-b200-serve-postattn-scoreboard/RESULT.md §2.
if [[ -n "${SGLANG_C16_LAUNCH:-}" ]]; then
  flock "$LOCK" -c "bash -lc '$SGLANG_C16_LAUNCH'" >"$EVID/sglang/server.log" 2>&1 &
  SGL_PID=$!
  for i in $(seq 1 90); do
    if curl -sf "http://127.0.0.1:$SGL_PORT/health" >/dev/null 2>&1 \
       || curl -sf "http://127.0.0.1:$SGL_PORT/v1/models" >/dev/null 2>&1; then
      break
    fi
    sleep 2
  done
  run_c16_client "http://127.0.0.1:$SGL_PORT" "$EVID/sglang/c16_warmup.json" || true
  for r in 0 1 2 3 4; do
    run_c16_client "http://127.0.0.1:$SGL_PORT" "$EVID/sglang/c16_r${r}.json"
  done
  kill "$SGL_PID" 2>/dev/null || true
  wait "$SGL_PID" 2>/dev/null || true
  SGL_PID=""
else
  log "SKIP SGLang c16: set SGLANG_C16_LAUNCH to the LS9-equivalent server command"
fi

python - "$OUTDIR" "$GIT_SHA" "$GIT_SHORT" "$DAY" <<'PY'
import json, pathlib, sys, statistics, re
out = pathlib.Path(sys.argv[1])
sha, short, day = sys.argv[2:5]
rows = []
for arm in ("omoe", "sglang"):
    vals = []
    for p in sorted((out / "evidence" / arm).glob("c16_r*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        # tolerate a few known key names
        for k in ("aggregate_output_tokens_per_second", "output_throughput", "tok_s", "throughput"):
            if k in d and isinstance(d[k], (int, float)):
                vals.append(float(d[k])); break
        else:
            # nested
            for v in d.values() if isinstance(d, dict) else []:
                if isinstance(v, dict):
                    for k in ("aggregate_output_tokens_per_second", "output_throughput"):
                        if k in v and isinstance(v[k], (int, float)):
                            vals.append(float(v[k])); break
    rows.append((arm, vals, statistics.median(vals) if vals else None))
sb = {
    "date": day,
    "tip_sha": sha,
    "tip_short": short,
    "c16": {arm: {"tries": vals, "median": med} for arm, vals, med in rows},
}
(out / "SCOREBOARD.json").write_text(json.dumps(sb, indent=2) + "\n")
md = [f"# Llama tip requal {short}", "", f"Date {day}", f"Tip `{short}`", ""]
for arm, vals, med in rows:
    md.append(f"- {arm} c16 median={med} tries={vals}")
(out / "SCOREBOARD.md").write_text("\n".join(md) + "\n")
print("wrote", out / "SCOREBOARD.json")
PY

log "DONE llama tip requal -> $OUTDIR"
log "Next: paste medians into docs/TIP-SCOREBOARD-llama31-8b-b200.md + paper checklist"
