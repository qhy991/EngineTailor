---
slug: m1pro-hostsync-cleanup
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: "TTFT +10.9 %/+13.1 %/+9.7 % at 1K/4K/16K (paired medians) from the mandatory 512-token token-equality prefill; suite TPOT within noise (+0.003 ms workload gain, p_faster 0.080, not admitted). No gate, control, semantic, memory or token regression."
metric_name: suite_tpot_ms
metric_before: 52.667
metric_after: 52.7247
metric_direction: lower
sla_target:
metric_level: L2
cell: qwen3-06b-m1pro-bf16-ctx
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: prestage-across-the-guard-drain=DID_NOT_HOLD
direction_id: m1pro-hostsync-cleanup
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: "On the measured M1 Pro tip the host-prologue hoist is real but immaterial (paired suite TPOT 52.829 -> 52.725 ms medians, +0.0028 relative workload gain, p_faster 0.080, not admitted), while the task's mandatory token-equality preflight (512-token cache-only prefill chunks) costs 10.9/13.1/9.7 % TTFT at 1K/4K/16K — far outside the 1 % TTFT guard — so the composed candidate cannot be admitted; the candidate arm's tokens are exactly equal to the trusted session loop at all three tiers, and the bench's global tokens_ok=false comes solely from the immutable baseline tip, whose known divergence TASK 1e pre-authorized as STOP-with-evidence."
direction_evidence: RESULT.md,runs/m1pro-hostsync-cleanup/bench-context/bench-context.json,runs/m1pro-hostsync-cleanup/gate/gate.log,runs/m1pro-hostsync-cleanup/gate/control.log,runs/m1pro-hostsync-cleanup/semantic/review.json,runs/m1pro-hostsync-cleanup/probes/token_equality.json,runs/m1pro-hostsync-cleanup/probes/seam_identity.json,runs/m1pro-hostsync-cleanup/probes/prebench_ab.json,runs/m1pro-hostsync-cleanup/probes/prefill_schedule.json
direction_reopen_trigger: "A token-equality-preserving prefill schedule that keeps TTFT within the A/A band vs the anchor. This task shows the 512-token GEMM/attention boundary itself (not the eval/clear policy: eval-only and fully lazy schedules measured 20077/20257 ms at 16K vs 20316 for the production eval+clear) costs the 10-11 % TTFT, so the lever is a prefill path whose arithmetic order equals runtime.MlxSession.append_logits without re-dispatching per 512 tokens — or a manager decision to accept a slower token-equal anchor (which would reset every later anchor). The decode-side hoist can be re-measured alone on a tip whose baseline arm is token-equal."
summary: "Preflight restored exact token equality (128/128 at 1K/4K/16K, deterministic) and the ported window-2 seam hoist is bit-identical (452 norm + 112 RoPE tensor pairs), gate 216/218 PASS, control PASS, semantic 16/16 identical — but the required 512-token prefill costs 10.9-13.1 % TTFT, outside the 1 % guard, and the TPOT gain is within noise (p_faster 0.080), so the composed candidate is STOP-with-evidence."
---

# RESULT — m1pro-hostsync-cleanup (window-2 host-sync cleanup re-qualified on the M1 Pro tip)

## 0. Contract compliance and the one legacy ambiguity

- Source changed: **only** `enginetailor/models/mlx/candidate_fusion.py`
  (`source_change_paths`), committed on this task branch as `c5c4f244`
  ("mlx/fusion: restore trusted-loop token equality and hoist the seam host
  prologues"), diff vs `.task-base` `2ea2907b`: **146 insertions / 14
  deletions**, source sha256
  `64a9cd40d3e58da003bb8595b32770631e137c2ad64d37769528e3f666eb2c99`, tree
  clean (`git status --porcelain --untracked-files=no` empty).
- Oracle, bench, gate, runner, runtime, variants, testdata, rank_stats and all
  orchestration files untouched. `python -m enginetailor.smoke` → **SMOKE PASS**
  after the final commit.
- Environment honored as the source of truth: pinned snapshot
  `c1899de2…`, mlx 0.31.2 / mlx-lm 0.31.3, BF16 weights and BF16 KV, venv
  consumed unchanged (no install/uninstall/upgrade), no CUDA probe, both Metal
  locks held by every model process, no credential or env-file contents read
  or printed. Contract argv used verbatim; the registered gate module is
  `gate_questions` (contract), and the contract's `recipe_ids` value
  `prestage-across-the-guard-drain` is classified exactly once below.
- RESULT.md and `runs/**` are untracked orchestrator-owned artifacts; they were
  never staged, moved or deleted.
- **Legacy ambiguity resolved from TASK §1e.** The compiled contract requires
  `tokens_ok` for the win bar, and the immutable baseline arm is the unchanged
  tip that task 1 proved token-unequal (first divergence 16/59/5). TASK §1e
  says the decisive evidence is then the candidate arm's own token equality
  plus the paired timing cells and the verdict is STOP-with-evidence for a
  manager re-spec, without weakening the check. Both are reported here: the
  bench's `tokens_ok=false` is reproduced exactly and attributed, the check is
  unchanged, and no result in this file depends on reinterpreting it.

### 0b. Host accommodation used (unchanged judge)

This host EPERM-blocks `/bin/ps`, so the registered bench and gate parents ran
with task 1's `libproc` `sitecustomize.py` shim copied verbatim to
`runs/m1pro-hostsync-cleanup/evidence/env-ps-shim/sitecustomize.py` (answers
only `/bin/ps -o ppid= -p <pid>`; see its `BLOCK.md`). Bench arms are launched
with `-P` and `PYTHONPATH` stripped, so no measured process imported it; the
Metal locks remain real `flock(2)` locks, and no timing, token, gate or
semantic path is touched.

## 1. Change 0 (preflight): token equality restored

`_prefill_logits` now walks the prompt in cache-only chunks of **at most 512**
tokens, per chunk `session._call(...)` → `mx.eval(session._cache_state())` →
`mx.clear_cache()`, and keeps the trusted loop's final `len(ids) - pos > 1`
split; only the last chunk's logits are returned. KV pre-sizing and the direct
`runner.model(token.reshape(1,1), cache=...)` decode call are unchanged (both
measured token-neutral in task 1's ablation). `runtime.py` was not touched.
The reason is recorded in the function's VERDICT docstring: 4096-token Metal
attention tilings move logits by ULPs and flip near-tie argmax.

Probe `runs/m1pro-hostsync-cleanup/probes/token_equality.py` (both locks held,
candidate sha256 above, 128 greedy tokens, two generator runs):

| tier | equal to trusted loop | first difference | deterministic | sha256 (candidate = trusted) |
|---:|---|---|---|---|
| 1024 | true | none | true | `efcb4ad3…d41b10` |
| 4096 | true | none | true | `34c2f797…ebc78` |
| 16384 | true | none | true | `4fac6eab…1ddd9f` |

`all_equal=true`, `deterministic=true`
(`probes/token_equality.json`). The registered bench independently reproduces
these shas as the candidate arm's warmup tokens (`bench-context.json` →
`warmup_tokens.candidate/*`), i.e. the **candidate passes the token clause**.

**Timing guard on Change 0 — this is the task's decisive finding.** The
512-token schedule is not TTFT-neutral. A/B probe (`probes/prebench_ab.py`,
3 alternating reps, same process/model) and the registered bench agree:
TTFT rises ~11-13 % at 1K/4K and ~10 % at 16K. A follow-up schedule probe
(`probes/prefill_schedule.py`) holds the 512-token boundary and varies only
host materialisation: 16K TTFT eval+clear 20316 ms, eval-only 20077 ms, fully
lazy 20257 ms (peak 5.59 GB) versus the anchor's 4096 schedule at 18213 ms;
1K lazy 431 ms versus anchor 404.5 ms. **The 512-token boundary, not the
eval/clear policy, is the cost**, so no host-schedule trick recovers it and
TASK §1c's "if a real regression, STOP and report" applies.

## 2. Change 1: the owner-named cleanup, ported and bit-checked

1. **Decode cache-state eval** — already absent on the tip. `generate_tokens`
   submits only `following` via `mx.async_eval` and never evaluates
   `session.state()`/KV views (code citation in the module and generator
   docstrings). This half of the archived window-2 cleanup is a **measured
   no-op here**, as TASK §1d.1 allowed.
2. **Seam host-prologue hoist** — ported `d96079d8`'s `_norm_call`/`_rope_call`
   builders onto the current bit-exact single-pass Metal seams. Per install,
   each of the 113 norm and 28 RoPE instances captures its kernel handle
   (`_norm_kernel(width, threads, float(eps))`, `_rope_kernel()`), weight array,
   eps, dims/head width and module imports once; grids, inputs, templates,
   table checks and arithmetic are byte-for-byte the per-call path's.
   `_attention_dispatch` now resolves its three module imports once at build
   time; its signature is unchanged so the direct-call tests still hold. Every
   VERDICT docstring is preserved and the lane note is added to the module
   docstring, mirroring `d96079d8`. Non-BF16 or unknown geometry falls back to
   `parity_rmsnorm`/`parity_rope`; `ENGINETAILOR_FUSION_PARITY_KERNELS=0` and
   `ENGINETAILOR_FUSION_QK=0` paths are unchanged.

Bit-parity receipt (`probes/seam_identity_check.py`, real Qwen3 activations,
Q/K dispatch rolled back so the q/k norm and RoPE seams run): **113/113 norms
and 28/28 ropes hoisted, 452 norm tensor pairs + 112 RoPE tensor pairs
compared through a uint16 view, zero mismatches, identical=true**
(`probes/seam_identity.json`). The 63 fusion unit tests pass unedited.

Measured effect of the hoist alone, before the registered bench
(`probes/prebench_ab.json`, 3 alternating reps, token-identical arms):
TPOT 1K 11.2586 ms hoisted vs 11.161 ms raw; 16K 27.371 vs 27.150 — i.e.
**no gain outside the same-process noise on this host**, unlike the +56 µs/token
claimed on the M4 archive. That forecast was already shaky under contention;
the registered paired bench resolves it below.

## 3. Registered bench — 10 valid blocks (contended)

Exact contract argv (unchanged), 58 m 57 s elapsed:

`python -m enginetailor.models.mlx.bench_context run --out runs/m1pro-hostsync-cleanup/bench-context --twin --blocks 10 --max-blocks 14 --baseline-variant fusion --candidate-variant fusion`

14 blocks ran, 4 void (swap/thermal/load), **10 valid**, `contended: true`
(host load 4.97-5.67), swap +218 MB, peak RSS 1.79 GB per arm — memory limit
never approached. Arms: baseline `git archive` of `.task-base` `2ea2907b`
(variant fusion, sha256 `453c596c…`), candidate `c5c4f244` (sha256
`64a9cd40…`, dirty=false), stock `mlx_lm` generate_step, twin = second A/A
visit of the baseline process. **Both twins usable**
(`tpot_twin.usable=true`, `ttft_twin.usable=true`; A/A workload gain
+0.00006 ms, p_faster 0.5 / TTFT +0.0002 relative, p 0.42 — the archived
window-2 "twin false alarm" signature does **not** reproduce, so no STOP is
owed on the twin rule).

Paired per-tier cells (`verdict`, 10 blocks):

| tier | TPOT baseline → candidate (ms) | Δ | TTFT baseline → candidate (ms) | Δ rel |
|---:|---|---:|---|---:|
| 1024 | 11.1246 → 11.0984 | +0.0030 ms (0.027 %) | 400.46 → 449.91 | **−10.94 %** |
| 4096 | 14.4300 → 14.3649 | +0.0056 ms (0.039 %) | 2081.86 → 2394.02 | **−13.05 %** |
| 16384 | 27.3027 → 27.2941 | −0.0005 ms (−0.002 %) | 18181.76 → 20142.23 | **−9.71 %** |
| suite (sum) | 52.8573 → 52.7574 | +0.003 | — | — |

Per-call medians over the valid blocks (`medians`): baseline
11.1210/14.4163/27.2918 ms TPOT and 400.84/2080.08/18177.43 ms TTFT;
candidate 11.0966/14.4097/27.2183 ms TPOT and 450.14/2393.88/20138.39 ms
TTFT; mlx 11.2867/14.6074/27.6411 ms TPOT and 405.80/2147.43/18884.16 ms
TTFT; twin 11.1172/14.4295/27.2957 ms TPOT and 400.81/2080.63/18175.53 ms
TTFT. Suite TPOT (equal-weight sum of tiers) **52.7247 ms vs the anchor
52.667 ms (+0.11 %, +0.058 ms) and vs the same-run baseline 52.8291 ms
(−0.20 %, −0.104 ms)**.

Twin and MLX ratios:

| ratio | 1K | 4K | 16K |
|---|---:|---:|---:|
| tpot_mlx_ratio baseline | 0.9917 | 0.9889 | 0.9859 |
| tpot_mlx_ratio candidate | 0.9852 | 0.9833 | 0.9858 |
| ttft_mlx_ratio baseline | 0.9880 | 0.9689 | 0.9551 |
| ttft_mlx_ratio candidate | 1.1100 | 1.1132 | 1.0582 |

**Verdict: `BENCH REJECT` — reasons `TPOT verdict not admitted`, `TTFT tier
regression`, `engine tokens unstable or differ from the trusted session
loop`.** `tpot.admitted=false` (workload_gain +0.0028 relative = **+0.003 ms**,
p_faster 0.0801, p_slower 0.9346, per-tier p_faster 0.188/0.080/0.385);
`tpot.no_cell_regression=true`; `ttft.no_cell_regression=false` with p_slower
0.00098 at every tier.

Token clause, attributed exactly as TASK §1e requires:
`warmup_tokens.candidate/*` = `efcb4ad3…`/`34c2f797…`/`4fac6eab…` = the
trusted-loop shas (candidate **passes**); `warmup_tokens.baseline/*` =
`dbaf05ae…`/`67677666…`/`7ba81030…`, the known token-unequal unchanged tip.
`tokens_agree_baseline_mlx=false` and the global `tokens_ok=false` therefore
come **only** from the immutable baseline arm; the check was not weakened.

## 4. Gate, control, semantic review

- `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`
  → **GATE PASS** top1=216/218 (99.083 %, threshold 98; zh 103/105 = 98.095 %,
  en 113/113 = 100 %), 16 independent requests, suite sha256 `502afb11…`,
  median 12.9006 ms/token, 77.5 tok/s, peak 1.94 GB, 45 s
  (`gate/gate.log`).
- `--negative-control` → every corrupted prediction mismatch (zh 0/105,
  en 0/113, agree 0/218) → **CONTROL PASS** (`gate/control.log`).
- Trusted semantic comparison (baseline `2ea2907b` / variant `public`,
  candidate `c5c4f244` / variant `fusion`, runtime `mlx-m1pro`, suite
  `targets/qwen3-06b-m4-bf16/optimization-qa.json`, frozen reference
  `campaigns/qwen3-m1pro-ctx-20261026-r3/original-output`, never regenerated)
  → **16/16 pairs `identical`** (complete token/text/stop equality on both
  Chinese and English questions), reviewer `claude-code worker
  (m1pro-hostsync-cleanup)`, `SEMANTIC REVIEW ACCEPTED`
  (`semantic/review.json`, `semantic/receipt.json`). No difference to quote:
  the original's answers, including any original factual errors, are
  reproduced verbatim, so no semantic change was introduced.

## 5. Judgment

- The **preflight succeeded on its own terms**: the candidate is exactly
  token-equal to the trusted session loop at every tier and deterministic, with
  the gate, control and a 16/16-identical semantic review green.
- The **hoist is real but immaterial on this host**: bit-identical output and a
  paired suite TPOT change of +0.003 ms (p_faster 0.080) — a DID_NOT_HOLD, not
  a demonstrated gain, and not separable from the A/A twin's own spread
  (+0.00006 ms workload gain, p 0.5) with the required statistical confidence.
- The **composed candidate fails the dispatch's own TTFT guard by an order of
  magnitude** (10.9/13.1/9.7 % vs the 1 % per-tier rule, p_slower 0.00098),
  and the schedule probe shows the 512-token arithmetic boundary itself is the
  cost, so the token-equality preflight and flat TTFT are mutually exclusive
  under this generator design. No host-scheduling variant recovers it.
- Therefore `win_bar_met=false`: `tpot.admitted` is not met, `ttft` has a real
  tier regression, and the bench's global token clause is false because of the
  immutable baseline arm (TASK §1e's pre-authorized STOP-with-evidence).
  Nothing here is a correctness, gate or axis-semantics failure; it is a
  measured cost/mechanism conflict for the manager to re-spec.
- Recipe outcome: `prestage-across-the-guard-drain=DID_NOT_HOLD` — the
  "prestage host-side work across the guard/drain boundary" mechanism, ported
  onto the current seams, measured no paired TPOT gain here.

## 6. Evidence index

- `runs/m1pro-hostsync-cleanup/bench-context/bench-context.json` (+
  `evidence/bench-tty.log`) — registered 10-valid-block ABBA/BAAB verdict.
- `runs/m1pro-hostsync-cleanup/gate/{gate.log,control.log}` — GATE/CONTROL.
- `runs/m1pro-hostsync-cleanup/semantic/` — receipt, pairs, review (16/16
  identical).
- `runs/m1pro-hostsync-cleanup/probes/token_equality.json` — preflight proof.
- `runs/m1pro-hostsync-cleanup/probes/seam_identity.json` — bit parity.
- `runs/m1pro-hostsync-cleanup/probes/prebench_ab.json` — chunk and seam A/B.
- `runs/m1pro-hostsync-cleanup/probes/prefill_schedule.json` — why the 512
  boundary, not the eval policy, costs the TTFT.
- `runs/m1pro-hostsync-cleanup/evidence/env-ps-shim/` — host `/bin/ps` shim
  and `BLOCK.md`.

TASK-DONE m1pro-hostsync-cleanup
