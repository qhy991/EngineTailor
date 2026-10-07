# Qwen3-0.6B M4 realqa baseline refresh — 2026-10-07

Fresh EngineTailor-only five-round descriptive refresh at immutable source `df22b0b8cf10bd820643a0b5325a33b53b99b32b`. No candidate source or competitive superiority claim.

| Measurement | Equal-category geometric mean of per-case five-round medians |
|---|---:|
| Complete-answer client E2E | 240.155448526 ms |
| Client first visible token | 53.457009992 ms |
| Client visible-token TPOT | 17.473246611 ms/token |

All 160 complete raw warmup/measured outputs match this experiment's frozen originals exactly, including EOS, native tokens and inherited factual errors. 80 measured requests, 80 whole-suite warmups; no excluded draws. Largest case completion max/min is 1.305570212. Raw samples and their hashes are in [summary.json](summary.json); source/model/environment/commands and timing scope are in [plan.json](plan.json).

Recompute and validate the retained report without loading a model: `python reports/qwen3-m4-realqa-baseline-20261007/audit.py`. The audit checks all160 occurrences, frozen-original/raw hashes, prompt and SSE token inventories, cold KV, arrival/terminal timing and the category aggregation. It reports PASS for the committed dataset; meaning review remains the manager's recorded judgment.

The bridge/client helpers are unchanged from the earlier comparison; only source commit, experiment-original reference and EngineTailor-only backend selection differ. Batch/concurrency1, BF16, greedy/nonthinking, context2048/output160, natural EOS and fresh KV remain fixed. Terminal EOS execution and notification are included in completion; EOS is excluded from visible-token TTFT/TPOT. Model loading, warmup, prompt/JSON preparation and common-lock wait are excluded.

This refresh supplies an absolute baseline, not the registered 40-arm source-gain protocol. Current native/HTTP attribution, physical GPU exposure and A/A calibration remain pending. Historical peer numbers have version/precision/meaning limits and are not fresh controlled anchors.
