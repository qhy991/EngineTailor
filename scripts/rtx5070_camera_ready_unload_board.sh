#!/usr/bin/env bash
# Camera-ready same-calendar-day unload/reload board for Qwen3.5-2B / RTX 5070.
# Closes paper/QWEN35-2B-RTX5070-SYSTEMATIC-RESULTS.md §5 checklist items:
#   tip gen + PP vs SGLang fp8/bf16, tip SHA + SGLang ver + mem-fraction, gate counts.
#
# Usage (from repo root, exclusive GPU):
#   flock /tmp/ane-rtx5070-gpu.lock flock /tmp/ane-b200-gpu-0.lock \
#     bash scripts/rtx5070_camera_ready_unload_board.sh
set -euo pipefail

REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO"

source "$HOME/miniconda3/etc/profile.d/conda.sh"
conda activate ane

export ANE_MODEL_DIR="${ANE_MODEL_DIR:-$HOME/.cache/huggingface/hub/models--Qwen--Qwen3.5-2B/snapshots/15852e8c16360a2fea060d615a32b45270f8a8fc}"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export TMPDIR="${ANE_TMPDIR:-$HOME/ane-data/tmp}"
export ANE_TMPDIR="$TMPDIR"
mkdir -p "$TMPDIR"

TS="$(date -u +%Y%m%dT%H%M%SZ)"
DAY="$(date +%Y-%m-%d)"
GIT_SHA="$(git rev-parse HEAD)"
GIT_SHORT="$(git rev-parse --short HEAD)"
OUTDIR="$REPO/runs/qwen35-2b-rtx5070-camera-ready-unload-board"
EVID="$OUTDIR/evidence"
mkdir -p "$EVID"

MEASURE_SGL="${MEASURE_SGLANG:-$REPO/scripts/measure_sglang.py}"
LOCK_RTX="/tmp/ane-rtx5070-gpu.lock"
SGL_FP8_MEM="${SGL_FP8_MEM:-0.5}"
SGL_BF16_MEM="${SGL_BF16_MEM:-0.85}"

log() { printf '[%s] %s\n' "$(date -u +%H:%M:%SZ)" "$*" | tee -a "$OUTDIR/raw.log"; }

unload_stacks() {
  # Drop Ollama residents; clear CUDA caches between arms.
  ollama stop qwen3.5:2b-bf16 >/dev/null 2>&1 || true
  ollama stop qwen3.5:2b >/dev/null 2>&1 || true
  pkill -f 'sglang.benchmark.one_batch|sglang.bench_one_batch|measure_sglang' >/dev/null 2>&1 || true
  sleep 2
  python - <<'PY' || true
import gc
try:
    import torch
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.synchronize()
except Exception:
    pass
gc.collect()
PY
}

parse_omoe_log() {
  # Extract median prompt_tps / gen_tps from bench_ollama_std table line.
  local logf="$1"
  python - "$logf" <<'PY'
import re, sys, json
text = open(sys.argv[1]).read()
tries_pp, tries_gen = [], []
for m in re.finditer(r"try\d+:.*pp=.*? \(([0-9.]+) t/s\).*gen=.*? \(([0-9.]+) t/s\)", text):
    tries_pp.append(float(m.group(1))); tries_gen.append(float(m.group(2)))
row = None
for line in text.splitlines():
    if line.strip().startswith("omoe-graph"):
        parts = line.split()
        # stack dtype depth prompt_t/s gen_t/s ms/tok
        if len(parts) >= 5:
            row = {"prompt_tps": float(parts[3]), "gen_tps": float(parts[4])}
if row is None and tries_gen:
    import statistics as st
    row = {"prompt_tps": st.median(tries_pp), "gen_tps": st.median(tries_gen)}
row = row or {}
row["tries_pp"] = tries_pp
row["tries_gen"] = tries_gen
print(json.dumps(row))
PY
}

parse_sgl_log() {
  local logf="$1"
  python - "$logf" <<'PY'
import re, sys, json
text = open(sys.argv[1]).read()
# Prefer the Benchmark-pass Prefill/Decode medians (second occurrence).
prefs = re.findall(r"Prefill\. latency:.*?throughput:\s*([0-9.]+)\s*token/s", text)
decs = re.findall(r"Decode\.\s+median latency:.*?throughput:\s*([0-9.]+)\s*token/s", text)
ver = None
m = re.search(r"sglang=([0-9.]+)", text)
if m: ver = m.group(1)
# If warmup+bench both present, take last (benchmark).
pp = float(prefs[-1]) if prefs else None
gen = float(decs[-1]) if decs else None
print(json.dumps({"pp": pp, "gen": gen, "sglang_version": ver, "n_prefill": len(prefs), "n_decode": len(decs)}))
PY
}

median3() {
  python -c 'import statistics,sys; xs=[float(x) for x in sys.argv[1:] if x not in ("","None")]; print(statistics.median(xs) if xs else "null")' "$@"
}

: > "$OUTDIR/raw.log"
log "camera-ready unload board start tip=$GIT_SHORT out=$OUTDIR"

# META
{
  echo "date_local=$DAY"
  echo "date_utc=$TS"
  echo "tip_sha=$GIT_SHA"
  echo "tip_short=$GIT_SHORT"
  echo "model_dir=$ANE_MODEL_DIR"
  echo "gpu=$(nvidia-smi --query-gpu=name,uuid --format=csv,noheader | head -1)"
  echo "lock=$LOCK_RTX"
  echo "sgl_fp8_mem=$SGL_FP8_MEM"
  echo "sgl_bf16_mem=$SGL_BF16_MEM"
} | tee "$OUTDIR/META.txt"

# ---------- omoe tip ----------
unload_stacks
log "omoe tip (lm_head fp8 default)"
unset ANE_QWEN35_DECODE_LM_HEAD || true
flock "$LOCK_RTX" -c "
  python -m omoe.models.llama.bench_ostd --engine omoe --omoe-engine graph \
    --depths 4096 --n-gen 128 --repeats 3 --warmup 1
" 2>&1 | tee "$EVID/omoe_tip_${TS}.log"
OMOE_TIP_JSON="$(parse_omoe_log "$EVID/omoe_tip_${TS}.log")"
log "omoe tip parsed: $OMOE_TIP_JSON"

# ---------- omoe bf16 lm_head ----------
unload_stacks
log "omoe bf16 lm_head"
flock "$LOCK_RTX" -c "
  ANE_QWEN35_DECODE_LM_HEAD=bf16 python -m omoe.models.llama.bench_ostd --engine omoe --omoe-engine graph \
    --depths 4096 --n-gen 128 --repeats 3 --warmup 1
" 2>&1 | tee "$EVID/omoe_bf16_${TS}.log"
OMOE_BF16_JSON="$(parse_omoe_log "$EVID/omoe_bf16_${TS}.log")"
log "omoe bf16 parsed: $OMOE_BF16_JSON"

# ---------- SGLang fp8 (3 process medians) ----------
unload_stacks
conda activate ane-anchors
SGL_VER="$(python -c 'import sglang; print(getattr(sglang, "__version__", "?"))')"
log "SGLang version=$SGL_VER fp8 mem=$SGL_FP8_MEM"
FP8_PP=() FP8_GEN=()
for i in 1 2 3; do
  unload_stacks
  L="$EVID/sglang_fp8_try${i}_${TS}.log"
  log "SGL fp8 try $i"
  flock "$LOCK_RTX" -c \
    "python '$MEASURE_SGL' --model '$ANE_MODEL_DIR' --batch 1 --input-len 4096 --output-len 128 \
      --dtype bfloat16 --quantization fp8 --mem-fraction-static $SGL_FP8_MEM" \
    2>&1 | tee "$L"
  PJ="$(parse_sgl_log "$L")"
  FP8_PP+=("$(python -c 'import json,sys; print(json.loads(sys.argv[1]).get("pp"))' "$PJ")")
  FP8_GEN+=("$(python -c 'import json,sys; print(json.loads(sys.argv[1]).get("gen"))' "$PJ")")
  log "SGL fp8 try $i parsed: $PJ"
done
FP8_PP_MED="$(median3 "${FP8_PP[@]}")"
FP8_GEN_MED="$(median3 "${FP8_GEN[@]}")"

# ---------- SGLang bf16 ----------
unload_stacks
log "SGLang bf16 mem=$SGL_BF16_MEM"
BF16_PP=() BF16_GEN=()
for i in 1 2 3; do
  unload_stacks
  L="$EVID/sglang_bf16_try${i}_${TS}.log"
  log "SGL bf16 try $i"
  set +e
  flock "$LOCK_RTX" -c \
    "python '$MEASURE_SGL' --model '$ANE_MODEL_DIR' --batch 1 --input-len 4096 --output-len 128 \
      --dtype bfloat16 --mem-fraction-static $SGL_BF16_MEM" \
    2>&1 | tee "$L"
  rc=$?
  set -e
  PJ="$(parse_sgl_log "$L")"
  gen="$(python -c 'import json,sys; print(json.loads(sys.argv[1]).get("gen"))' "$PJ")"
  pp="$(python -c 'import json,sys; print(json.loads(sys.argv[1]).get("pp"))' "$PJ")"
  # Discard thrash: gen < 50
  ok="$(python -c 'import sys; g=sys.argv[1]; print(1 if g not in ("None","null","") and float(g)>=50 else 0)' "$gen")"
  if [[ "$ok" == "1" ]]; then
    BF16_PP+=("$pp"); BF16_GEN+=("$gen")
  else
    log "SGL bf16 try $i DISCARDED thrash/OOM gen=$gen rc=$rc"
  fi
  log "SGL bf16 try $i parsed: $PJ ok=$ok"
done
BF16_PP_MED="$(median3 ${BF16_PP[@]+"${BF16_PP[@]}"})"
BF16_GEN_MED="$(median3 ${BF16_GEN[@]+"${BF16_GEN[@]}"})"

# ---------- gate ----------
conda activate ane
unload_stacks
log "gate_qwen35 128"
GATE_LOG="$EVID/gate_qwen35_128_${TS}.log"
set +e
flock "$LOCK_RTX" -c "python -m omoe.models.qwen35.gate 128" 2>&1 | tee "$GATE_LOG"
GATE_RC=${PIPESTATUS[0]}
set -e
GATE_LINE="$(rg -n 'GATE|top-1|PASS|FAIL|[0-9]+/128' "$GATE_LOG" | tail -20 || true)"

unload_stacks
log "gate negative control"
NEG_LOG="$EVID/gate_qwen35_neg_${TS}.log"
set +e
flock "$LOCK_RTX" -c "python -m omoe.models.qwen35.gate 128 --negative-control" 2>&1 | tee "$NEG_LOG"
NEG_RC=${PIPESTATUS[0]}
set -e

# ---------- fold SCOREBOARD ----------
python - "$OUTDIR" "$GIT_SHA" "$GIT_SHORT" "$DAY" "$TS" "$SGL_VER" "$SGL_FP8_MEM" "$SGL_BF16_MEM" \
  "$OMOE_TIP_JSON" "$OMOE_BF16_JSON" "$FP8_PP_MED" "$FP8_GEN_MED" "$BF16_PP_MED" "$BF16_GEN_MED" \
  "${FP8_PP[*]}" "${FP8_GEN[*]}" "${BF16_PP[*]:-}" "${BF16_GEN[*]:-}" "$GATE_RC" "$NEG_RC" <<'PY'
import json, sys, pathlib
out = pathlib.Path(sys.argv[1])
tip_sha, tip_short, day, ts, sgl_ver = sys.argv[2:7]
sgl_fp8_mem, sgl_bf16_mem = sys.argv[7:9]
omoe_tip = json.loads(sys.argv[9]); omoe_bf16 = json.loads(sys.argv[10])
fp8_pp_med, fp8_gen_med = sys.argv[11], sys.argv[12]
bf16_pp_med, bf16_gen_med = sys.argv[13], sys.argv[14]
fp8_pp_tries = [float(x) for x in sys.argv[15].split() if x not in ("", "None")]
fp8_gen_tries = [float(x) for x in sys.argv[16].split() if x not in ("", "None")]
bf16_pp_tries = [float(x) for x in sys.argv[17].split() if x not in ("", "None")]
bf16_gen_tries = [float(x) for x in sys.argv[18].split() if x not in ("", "None")]
gate_rc, neg_rc = int(sys.argv[19]), int(sys.argv[20])

def f(x):
    try: return float(x)
    except Exception: return None

sb = {
  "date": day,
  "utc_ts": ts,
  "tip_sha": tip_sha,
  "tip_short": tip_short,
  "sglang_version": sgl_ver,
  "sgl_fp8_mem_fraction_static": float(sgl_fp8_mem),
  "sgl_bf16_mem_fraction_static": float(sgl_bf16_mem),
  "omoe_tip_default": {
    "pp": omoe_tip.get("prompt_tps"),
    "gen": omoe_tip.get("gen_tps"),
    "tries_pp": omoe_tip.get("tries_pp"),
    "tries_gen": omoe_tip.get("tries_gen"),
    "note": "lm_head fp8+top4+dot; body bf16; prefill bf16",
  },
  "omoe_bf16": {
    "pp": omoe_bf16.get("prompt_tps"),
    "gen": omoe_bf16.get("gen_tps"),
    "tries_pp": omoe_bf16.get("tries_pp"),
    "tries_gen": omoe_bf16.get("tries_gen"),
    "note": "ANE_QWEN35_DECODE_LM_HEAD=bf16",
  },
  "sglang_fp8": {
    "pp_med": f(fp8_pp_med),
    "gen_med": f(fp8_gen_med),
    "pp_tries": fp8_pp_tries,
    "gen_tries": fp8_gen_tries,
    "mem_fraction_static": float(sgl_fp8_mem),
  },
  "sglang_bf16": {
    "pp_med": f(bf16_pp_med),
    "gen_med": f(bf16_gen_med),
    "pp_tries": bf16_pp_tries,
    "gen_tries": bf16_gen_tries,
    "mem_fraction_static": float(sgl_bf16_mem),
    "note": "discard gen<50 thrash",
  },
  "gate_qwen35_128_rc": gate_rc,
  "gate_negative_control_rc": neg_rc,
}
(out / "SCOREBOARD.json").write_text(json.dumps(sb, indent=2) + "\n")

def ratio(a, b):
    if a is None or b in (None, 0): return None
    return a / b

ot, ob = sb["omoe_tip_default"], sb["omoe_bf16"]
sf, sb16 = sb["sglang_fp8"], sb["sglang_bf16"]
lines = [
  f"# Camera-ready unload board — Qwen3.5-2B / RTX 5070",
  "",
  f"**Date:** {day} (utc `{ts}`)  ",
  f"**Tip SHA:** `{tip_short}` (`{tip_sha}`)  ",
  f"**SGLang:** {sgl_ver} · fp8 `mem-fraction-static={sgl_fp8_mem}` · bf16 `mem-fraction-static={sgl_bf16_mem}`  ",
  f"**Protocol:** unload between arms; `flock /tmp/ane-rtx5070-gpu.lock`; depth 4096, n_gen=128, omoe median-of-3, SGL process median-of-3.",
  "",
  "## Decode gen_tps @4k",
  "",
  "| stack | gen t/s | notes |",
  "|---|---:|---|",
  f"| **omoe tip** (lm_head fp8) | **{ot.get('gen')}** | tries {ot.get('tries_gen')} |",
  f"| **SGLang fp8** | **{sf.get('gen_med')}** | tries {sf.get('gen_tries')}; mem={sgl_fp8_mem} |",
  f"| omoe bf16 lm_head | {ob.get('gen')} | `ANE_QWEN35_DECODE_LM_HEAD=bf16` |",
  f"| SGLang bf16 | {sb16.get('gen_med')} | tries {sb16.get('gen_tries')}; mem={sgl_bf16_mem}; thrash discarded |",
  "",
  f"- tip / SGL-fp8 = **{(ratio(ot.get('gen'), sf.get('gen_med')) or float('nan')):.3f}×**",
  "",
  "## Prefill prompt_tps @4k",
  "",
  "| stack | PP t/s |",
  "|---|---:|",
  f"| omoe tip | {ot.get('pp')} |",
  f"| omoe bf16 | {ob.get('pp')} |",
  f"| SGLang fp8 | {sf.get('pp_med')} |",
  f"| SGLang bf16 | {sb16.get('pp_med')} |",
  "",
  "## Gate",
  "",
  f"- `omoe.models.qwen35.gate 128` exit={gate_rc}",
  f"- `--negative-control` exit={neg_rc}",
  "",
  "## Kill-switches (declared surfaces)",
  "",
  "- `ANE_QWEN35_PREFILL_GEMM`",
  "- `ANE_QWEN35_PREFILL_FP8_MLP_GATE_UP_LAYERS` / `ANE_QWEN35_PREFILL_FP8_ROLES`",
  "- `ANE_FP8_ACT_QUANT`",
  "- `ANE_FP8_DG_MIN_FREE_GB`",
  "- `ANE_QWEN35_DECODE_LM_HEAD`",
  "",
  f"Artifacts under `{out}/evidence/`.",
  "",
]
(out / "SCOREBOARD.md").write_text("\n".join(lines))
(out / "RESULT.md").write_text("\n".join([
  "---",
  "slug: qwen35-2b-rtx5070-camera-ready-unload-board",
  "verdict: MEASUREMENT",
  "gate: " + ("PASS" if gate_rc == 0 else "FAIL"),
  f"metric_name: gen_tps_4k",
  f"metric_after: {ot.get('gen')}",
  f"summary: same-day unload tip gen {ot.get('gen')} vs SGL fp8 {sf.get('gen_med')} ({(ratio(ot.get('gen'), sf.get('gen_med')) or float('nan')):.3f}x); PP tip {ot.get('pp')} vs SGL fp8 {sf.get('pp_med')}.",
  "---",
  "",
]) + "\n".join(lines[2:]))
print("wrote", out / "SCOREBOARD.json")
PY

log "DONE camera-ready board -> $OUTDIR"
ls -la "$OUTDIR" | tee -a "$OUTDIR/raw.log"
