# Round 16 (#214): qmm BM64 ragged-M — experiment harness

Pre-registered design (selection / mechanism / falsifiers):
[DESIGN.md](DESIGN.md).  Conclusion: repo-root
`runs/qwen-image21-round16-qmm-ragged-<date>/RESULT.md`.

* `probe_ragged.py` — op-level A/A (bit-exact vs stock `mx.quantized_matmul`,
  2-D and `(1, M, K)` batched) + ragged-off fallback arm + bracketed timing,
  driving the same `enginetailor.backends.mlx_affine_qmm` dispatch as e2e.
* `run_round16.sh` — 3-tier A/A pairs (step-cache off; candidate = ragged
  default-on, reference = `QWENIMG_QMM_BM64=0`) + 1328² paired AB/BA
  (step-cache 0.25 both arms; A = ragged on, B = `QWENIMG_QMM_BM64_RAGGED=0`).
  Fresh process per arm, dual Metal locks, trace-OFF, vm_stat swap around
  every arm; resumable via receipt status.
* `analyze_round16.py` — receipts -> A/A table, AB/BA pairing, F1/F2/F3
  falsifier verdicts, `analysis_round16.json`.

Run from the repo root, e.g.::

    /tmp/qwenane313/bin/python -m orchestrate.lock_run \
      --lock /tmp/enginetailor-metal.lock \
      --lock ~/.cache/enginetailor/metal-measure.lock \
      --acquire-order argument --acquire-timeout 21600 -- \
      /tmp/qwenane313/bin/python \
      experiments/qwen-image21-qmm-ragged-20261107/probe_ragged.py
    bash experiments/qwen-image21-qmm-ragged-20261107/run_round16.sh
    python3 experiments/qwen-image21-qmm-ragged-20261107/analyze_round16.py

Local measurement output (`runs/`, logs, probe dumps) stays in the local run
archive per .gitignore; only authored code is committed.
