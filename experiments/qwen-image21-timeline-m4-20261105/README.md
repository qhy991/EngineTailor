# Qwen-Image 2.1 M4 — dual-axis timeline analysis apparatus

Measurement instrument and analysis pipeline for the ticket
`timeline-profile-analysis-9d80632e5b42` (Issue #172): fine-grained
(os_signpost operator) software-axis + `xctrace` Metal System Trace
hardware-axis analysis of `qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`
512×512 / 40 steps / guidance 1 / low-ram on a Mac mini M4.

The durable conclusion is `runs/qwen-image21-timeline-m4-512-20261105/RESULT.md`
in the repository; this directory holds the **reproducible apparatus**.

## What is tracked vs local

| | Location | Git |
| --- | --- | --- |
| Conclusion (numbers, ranked optimization table) | `runs/qwen-image21-timeline-m4-512-20261105/RESULT.md` | tracked |
| Measurement + analysis scripts | this directory | tracked |
| Chrome trace, receipts, JSON/XML exports, PNG, logs, `.trace`/`.ktrace` | this directory's `runs/<case>/` | **local only** (`.gitignore`) |

Raw objects are cited from RESULT §16 by local path + SHA-256
(`docs/ARCHIVE.md` conclusion-cites-evidence rule).

## Layout

- `signpost_shim.c` — C shim: one begin/end pair per signpost kind
  (`request`, `imports`, `model_load`, `prompt_encode`, `projection_pack`,
  `text_cache`, `text_block`, `text_attn`, `denoise_step`, `block`,
  `attention`, `mlp`, `mx_eval`, `final_norm`, `proj_head`, `vae_decode`,
  `to_image`, `anchor`). Compiled once to `libqwenimg_signpost.dylib`
  (gitignored). Subsystem `com.enginetailor.qwen-image21.timeline`,
  category `OS_LOG_CATEGORY_POINTS_OF_INTEREST`.
- `timeline_signpost.py` — ctypes bridge; degrades to no-ops if the shim is
  missing (`signposts.missing` in the receipt).
- `measure.py` — the workload harness (Chrome `Recorder` lanes + os_signposts):
  imports → model_load → `generate_image` patching (prompt encoder, LatentCreator,
  `_build_text_cache`, transformer `__call__`, per-block attention/MLP/norm,
  VAE decode, `to_image`) → sampler → receipt (incl. `rusage_self_delta`,
  RSS series, MLX peak, swap/vm_stat). Args: `--snapshot --output --trace
  --attach-wait --hold-seconds --sample-ms`.
- `run_hardware.sh` — lock-held capture: `measure.py` + `xctrace record
  --template "Metal System Trace" --instrument "Points of Interest" --attach`.
  Optional 5th arg `[candidate]` (`none`|`compile-whole`) and env `TIME_LIMIT`
  (default `240s`; shorten only when the comparison is scoped to a phase that
  lies entirely inside the window, and say so in the RESULT).
- `candidate_text_cache.py` — #178 candidate (`--candidate compile-whole`):
  monkey-patches `Qwen21Transformer._build_text_cache` to `mx.compile` the whole
  32-block text forward and hoist `mx.eval` into the wrapper (`mx.compile`
  forbids `mx.eval` inside the body). Durable `_HISTORY`/`_TEXT_CACHE_CALLS`
  accounting survives `inference_projections` clear; `stats()` is what the
  receipt's `candidate_stats` prints.
- `probe_faults.py` — seconds-long, lock-held fault-source probe
  (model_construct → single weight eval → single block → full 32-block text
  graph). Diagnostics only; never a perf number.
- `contention_snapshot.sh` — standalone twin/contention/memory-snapshot JSON
  taken **between** runs (`PYTHON=<py> bash contention_snapshot.sh <out.json>`).
- `scripts/export_trace_xml.sh` — TOC + table export of the `os-signpost`
  **event** table for `PointsOfInterest` on the attached pid (the
  Begin/End rows `parse_signposts.py` pairs; the `OSSignpostIntervals`
  interval-form table is only a warned fallback) and of `metal-gpu-intervals`.
  Table indices are per-trace, so every table is resolved from its TOC
  attributes — never hard-code an index. Needs the Metal locks: a Metal
  System Trace export can launch a GPU replayer.
- `run_shader.sh` — same, but with a **task-local shader-enabled template**
  (`skills/metal-profile-report/scripts/bind_shader_timeline_template.py`,
  `shaderprofiler=true`; the installed template ships it off and is never
  modified) so `metal-shader-profiler-intervals` has real kernel rows.
- `validate_trace.py` — §5 lane coverage / request window checks on the
  Chrome trace.
- `analyze_sw.py` — Chrome trace + receipt → lanes, phases, eval/step series,
  memory, headline.
- `parse_signposts.py` — os-signpost XML → intervals (tag-based, so it is
  column-count-agnostic; recursively registers interned `id` cells because
  `<process>` defs can be nested inside `<thread>` cells).
- `export_gpu.py` — `metal-gpu-intervals` XML (18 positional columns) → rows +
  **depth-0 merged envelope** + per-process stats (same recursive id
  registration; process defs can nest inside `<formatted-label>` cells).
- `analyze_shader.py` — shader XML → family/base-name/type shares
  (`affine_qmm`, `steel_attention`, `layer_norm`, fused qk-norm+rope,
  elementwise, copy, other) and sample window.
- `crosscheck.py` — joins software + signpost + GPU + receipt (+ optional
  shaders/breakdown/run-log): integrity gate, request & generate-window GPU
  occupancy, target-vs-other composition, 10 ms bucket census
  (`both/gpu-only/engine-only/none`, true bubble), per-phase occupancy,
  per-step wall windows + uniformity, attention/MLP/other split, command-buffer
  tails/latency, memory & coupling.
- `render_timeline.py` — PNG (host operator sub-lanes, denoise steps, layers,
  eval drains; ANE lane; GPU CB-start histogram + system/target/other depth-0
  occupancy strips; 10% grid + shared-clock axis).
- `scripts/analyze_all.sh` — the 7-step pipeline
  (validate → analyze_sw → parse_signposts → export_gpu → [analyze_shader]
  → crosscheck → render). Needs a Python with **Pillow** (`PYTHON=...`).

## Reproduce

```bash
W=/path/to/timeline-profile-analysis-9d80632e5b42
D=$W/experiments/qwen-image21-timeline-m4-20261105
PY=/tmp/qwenane313/bin/python   # Py3.13 + mflux 0.22.0 + MLX 0.32.3 + Pillow
SNAP=$HOME/Agent4Kernel/EngineTailor/model-cache/hub/models--JoyFusionAI--Qwen-Image-2.1-MLX-4bit/snapshots/c78c0880dfa969d42a406e6abfadc2375bfa118d

# one Metal lock, one measurement, foreground
(cd $W && $PY -m orchestrate.lock_run --lock /tmp/enginetailor-metal.lock \
  --lock ~/.cache/enginetailor/metal-measure.lock -- \
  bash $D/run_hardware.sh $PY $D $SNAP $D/runs/structure-512-trace)

PYTHON=$PY bash $D/scripts/analyze_all.sh $D/runs/structure-512-trace \
  /path/to/qwen-image21-q4-ane-m4-flame-20261017/reference/breakdown.json
```

## Pitfalls this apparatus encodes

- `--instrument "Points of Interest"` is required for custom os_signposts;
  Metal System Trace alone does not capture them.
- `DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer` when
  `xcode-select -p` points at CommandLineTools.
- xctrace XML interns `id`/`ref` cells **per export file** and can nest
  definitions inside other cells → recursive post-order registration.
- `metal-gpu-intervals` has 18 positional columns; primary occupancy is the
  **depth-0 merged union** (never add depth-1 children).
- Trace-ON runs are analysis-only; perf numbers come from trace-OFF.
- Orphan `instruments*.ktrace` and `xrgpu_aps_*` staging files leak in the
  per-user temp dir: delete **after** `xctrace` exits (it reads the ktrace while
  saving; the `xrgpu_aps_*` files are removed by xctrace, the ktrace is not).
  Size varies widely with system GPU load: **12.6 GB ktrace + 10 × 1.7 GB
  `xrgpu_aps_*`** in the #178 run vs ~2.8 GB / ~2 GB each in the #175 run —
  budget from a fresh `du`, not from a remembered number.
- `xctrace export --toc` (and table exports) materialize a query store under
  `…/C/com.apple.dt.InstrumentsCLI/path_manager/xrtmp__<pid>.*` — **≈48 GB** for
  a full 240 s Metal System Trace in the #178 run, growing while the export
  runs. On a 16 GB box whose volume has ~80 GB free this is the binding cost:
  a full before/after pair plus two exports will not fit. Mitigations used by
  #178: reuse a baseline's already-exported XML/crosscheck/PNG as the before,
  and/or shorten the candidate capture to the phase window (`TIME_LIMIT`).
  If you do run an export, check free space while it runs and `rm -rf` the
  `xrtmp__<pid>.*` dirs once the process exits (killed exports leave them).
- Shader profiling: "template Enabled" with an empty table is not evidence
  (`metal-profiler-enablement-needs-recorded-device-evidence`); require named
  kernel rows.
- Partial captures (`TIME_LIMIT` < request length): `analyze_all.sh` steps 6–7
  assume a **complete request** and fail at `request signpost missing`. For a
  recording whose window ends before the request End signpost, run the last two
  steps with the opt-in overrides — `crosscheck.py --window-trace-ns START END`
  (also clips the Chrome generate window) and `render_timeline.py
  --capture-secs N` (axis = anchor + N s, request signpost optional) — on
  **both** arms so the before/after pair shares one time scale. The artifacts
  then record `window_source=override`, `partial_window=true`, and
  `integrity.coverage_note`; `integrity.verdict` stays FAIL because the gate is
  correctly reporting that this is not a complete-request trace. #178 used a
  58 s window (after's depth-0 GPU rows end at anchor+58.47 s).
