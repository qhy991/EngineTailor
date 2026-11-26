
# TASK native-s4-attainable-roofline-a: Stage 4 — measure the attainable roofline and the tip's distance to it (read-only)

**Read-only calibration** (`change_class: measurement`, `integration_policy: archive_only`). You change no kernel, write no
tracked source and make no commit (the handoff checks that the tree equals the dispatch base). Scripts and outputs live
untracked under `runs/native-s4-attainable-roofline-a/`. Flow: `ralph_loop`. Section 6 is your mandatory self-check.

**This task is done only when all four hold:**
1. the full judge trial of the base (R0) has returned, and the e1k capture (R1) has returned a receipt;
2. `RESULT.md` exists with valid front matter;
3. `RESULT.md` ends with the line TASK-DONE native-s4-attainable-roofline-a;
4. the worker handoff command (section 5) prints HANDOFF READY.

**Hard time box:** 150 min wall. Write RESULT by dispatch + 140 min with whatever has been measured. Priority if time runs
short: R0 receipt → anchor suite (R2) → e1k class table with attainable (R4) → per-cycle and suite numbers (R5) → e100k → the rest.

## 0. Why, base, what decides

- **Owner direction** (verbatim in `campaigns/inkling2-native-m5ultra/OWNER-NOTE-20261126T1350-attainable-roofline.md`):
  replace the byte roofline with the **attainable** roofline. Three points:
  1. **Anchor undecided.** The floor is priced at the read-only rate (≈ 1094 GB/s) while the same capture's read+write copy
     primitive read 937 GB/s, so efficiency is quoted as a 55–65% range. Measure both primitives **in the same capture /
     same process** and give the floor as a function of the anchor.
  2. **Attainable per class, not the byte ceiling.** The expert path is parallelism-limited, not bandwidth-limited
     (w13 ≈ 26.1 µs + 1.87 µs per distinct expert, w2 ≈ 31.5 µs + 0.67 µs per visit; 1.02 ms of gap at attainable, 0 at
     60% of bandwidth), and experts are 41.5% of the byte floor, which they cannot reach by construction. Use the
     dispatch-aware model t0 + S / BW_eff (Stage-4 T1: t0 = 3.71 µs, BW_eff = 1097 GB/s) as the attainable value and give
     an attainable bound **per class**.
  3. **Deliverable:** the attainable-roofline value **per e1k verify cycle and per suite**, and how far the current tip is
     from it — as a ratio (measured / attainable) and a share (attainable / measured).
- **Base:** **`<BASE>`** (the Stage-4 lane tip at dispatch). MTP on, DSpark depth 2, exact verify. Merge nothing.
  <BASE_NOTE>
- **Prior evidence you start from (read first):**
  - `runs/native-s4-floor-reanchor-a/RESULT.md` (Stage-4 T1, the format this task follows): corrected work model
    (`evidence/r2/rules-corrected.json`, `scripts/build_rules.py`), anchor suite (`evidence/scripts/r3_anchor_suite.py`:
    sum / copy / rowsum, the dependent size ladder that gave t0 = 3.71 µs + S/1097 GB/s, the gathered expert read), the
    class table and the reconcile method.
  - `runs/native-verify-inproj-stall-a/RESULT.md`: the shader table under-records some dispatches (loop-mix, attention
    norms); **reconcile every family's recorded rows against the code's dispatch count** before calling time idle.
  - `runs/native-mtp-depth-resweep-a/RESULT.md`: the marginal verify row costs +1.9..+2.6 ms per cycle, mostly host-visible
    build+encode — the cycle is not GPU-only.
  - Manager capture of `dd4cfdf3`: `/tmp/enginetailor-metal-capture-501/results/manager-s4-tip-dd4cfdf3-e1k-2/`
    (204,487 named rows; family table `campaigns/inkling2-native-m5ultra/planning-drafts/tip5-dd4cfdf3-e1k-family-compare.txt`).
  - Integrations since T1's work model that change bytes or dispatch counts: certified q8 lm_head screen
    (`RUNTIME_V_HEAD_SCREEN`), BF16-transport router (`RUNTIME_V_ROUTER_W16`), permuted loop-mix lanes, attn_res register
    variant, verify attention TK = 8 (`RUNTIME_V_XATTN_STAGE`), prefill glue rungs (`RUNTIME_P_*`). Audit each in code.

## 1. Tools

Use the tool section of `campaigns/inkling2-native-m5ultra/tasks/native-s4-floor-reanchor-a.md` (section 1) exactly:
judge service, capture service, the native headroom tool, your own Metal micro-benchmarks with the engine interpreter
under the accelerator lock. Commands (the ids are this task's):

```bash
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/inkling2_judge_service.py --engine native request --id native-s4-attainable-roofline-a-full-1 --candidate <BASE_FULL> --tier full --wait
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request --id native-s4-attainable-roofline-a-e1k-1 --candidate <BASE_FULL> --cells e1k --tokens 256 --time-limit 240 --wait --timeout 1500
python3 /Users/infini-studio/Research/EngineTailor-internal/orchestrate/metal_capture_service.py request --id native-s4-attainable-roofline-a-e100k-1 --candidate <BASE_FULL> --cells e100k --tokens 128 --time-limit 420 --wait --timeout 2100
```

- A tool-call limit may kill a waiting client while the request stays queued: poll the receipt under
  `/tmp/enginetailor-inkling2-native-judge-501/receipts/` or `/tmp/enginetailor-metal-capture-501/receipts/`.
- If a capture's `metal-shader-profiler-intervals` table has 0 rows, re-request once (`-2`).
- Precheck before every judge or capture request: Pages free ≥ 40 GB and no model process alive. Never wrap a judge or
  capture request in the lock; every micro-benchmark of your own holds it.

## 2. Protocol

**R0 — reference (submit first; the GPU is idle at dispatch).** One full judge trial of the exact base. Record the six
cells. It gives this task its gate and the measured suite for the distance in R5.

**R1 — captures of the base (after R0's receipt, ≥ 3 min gap):** e1k (256 tokens) and e100k (128 tokens); e10k
(`--cells e10k --tokens 192 --time-limit 300 --timeout 1800`) if ≥ 40 min remain after R4 is drafted. Each capture's
`driver.json` carries **read-only `sum` and read+write `copy_neg` measured in the same process as that capture** — these are
the owner's "same capture" anchors; tabulate them for every capture.

**R2 — anchor suite (one process under the lock, ≤ 15 min of GPU).**
1. Interleave ≥ 8 repeats of: `sum` 4 GiB (read-only), `copy_neg` 4 GiB (read+write, bytes counted twice), `rowsum` 4 GiB, and
   the production BF16 `kernels.multirow_gemv` at R = 3 streaming distinct weights of 25 MB and 926 MB (the best
   production read rate). Report min / median / max of each.
2. Re-measure the dependent-dispatch size ladder (T1 R3.2 method, same S points) and refit t0 and BW_eff (all S, and
   S ≤ 25 MB). Report your fit next to T1's (3.71 µs + S/1097 GB/s; 6.31 µs + S/1146 GB/s).
3. Re-measure the gathered expert read (T1 R3.3: w13 and w2 at d = 8 / 17 / 24 distinct experts) on the base kernels.
4. Minimum dependent dispatch cost (T1 R3.4).
5. **Floor as a function of the anchor:** for the base's corrected bytes per cycle, floor(anchor) = bytes / anchor for
   anchor ∈ {copy min, copy median, sum median, best production gemv}. One table, one row per anchor.

**R3 — corrected work model at the base.** Start from T1's `rules-corrected.json`; update every rule the integrations
above changed (each change: old bytes → new bytes and the code line). Build work models for e1k, and for e10k / e100k
with their mid-request KV bytes (state the context assumed).

**R4 — attainable per class (main deliverable), per e1k cycle (and e100k).** For each class (experts w13 / w2 / MXFP8,
dense multirow families, wide in_proj, lm_head screen + recheck, draft (layers / head / fold / attention), verify
attention, glue, attn_res, loop-mix, argmax / route_topk, in-buffer non-kernel, idle):
- measured ms per cycle (named, reconciled per family against the code's dispatch count — state recorded vs code counts);
- dispatches per cycle and unique bytes per dispatch;
- **byte floor** at each R2 anchor;
- **attainable** = Σ over the class's dispatches of (t0 + S_d / BW_eff), with your R2 fit (report T1's fit too). For
  activation-only classes use dispatches × the minimum dependent dispatch cost. For the **experts** give both (a) the
  formula on each visit's distinct-expert bytes and (b) the measured parallelism-limited model (R2.3); state which one is
  the attainable bound and why (owner: experts are parallelism-limited by construction);
- measured − attainable, measured / attainable.
Then the cycle waterfall: attainable / GPU above attainable / idle / host-visible (use `cycle_log` build / encode / wait).

**R5 — the numbers the owner asked for.**
- **Attainable per e1k verify cycle** (ms), and per e10k / e100k cycle.
- **Attainable suite** (s): decode = Σ over the six cells of (cycles × attainable cycle at that context), cycles from R0
  (completion tokens − 1) ÷ tokens per cycle; plus prefill. Give the suite twice: (i) prefill at its measured R0 TTFT
  (decode-only attainable), (ii) prefill at an attainable prefill from a FLOP + byte model at the measured matmul and
  attention rates (state it as coarser).
- **Distance of the tip:** measured / attainable (×) and attainable / measured (%), per e1k cycle and per suite (both
  suite variants), for the base and — if the base is not `dd4cfdf3` — for `dd4cfdf3` (manager capture above, judge
  trial 69: e1k cycle 15.78 ms untraced, 1.832 tokens per cycle, suite 304.46 s).
- Put them in `runs/native-s4-attainable-roofline-a/attainable.json` with keys `anchors`, `floor_by_anchor`, `fit`,
  `classes`, `cycle`, `suite`, `distance`, each value with its source.

**R6 — report.** Run the headroom report (zh) for each capture with your corrected work model and save the HTML next to
the JSON; write a one-page zh summary `runs/native-s4-attainable-roofline-a/attainable.html` or `.md` with the conclusions
first (the three owner points, then the tables). The manager commits it to the campaign's evidence directory.

## 3. Boundaries

- Read-only: no kernel change, no tracked-file edits, no commits, no installs, no sudo, no pushes. Never print credentials.
- No full-model process of your own outside the lock; every capture through the service; never run xctrace yourself.
- Evidence under `runs/native-s4-attainable-roofline-a/` (≤ 50 MiB per file; never copy a .trace).

## 4. Skills

Read before R2: `skills/enginetailor-measurement-design/SKILL.md` (+ `references/metal.md`), `skills/metal-profile-report/SKILL.md`
and its `references/headroom-report.md`, `skills/enginetailor-profiling/SKILL.md`. Query the Metal KernelWiki
(`/Users/infini-studio/src/metal-kernelwiki/mwiki`) for gather / gemv bandwidth and dispatch cost; cite page ids.

## 5. RESULT.md

Front matter: slug native-s4-attainable-roofline-a; verdict STOP (read-only calibration); gate: run the control-checkout
gate below and write PASS if it prints GATE PASS, otherwise FAIL; default_on false; win_bar_met false; strategic_merge
false; regressions none; metric_name suite_request_latency_s; metric_direction lower; metric_level L2; metric_before
703.78; metric_after: R0's suite seconds; recipe_outcomes none; direction_id native-s4-attainable-roofline;
direction_outcome TESTED_STOP; direction_reason_code MEASURED_STOP; direction_reason: one sentence with the attainable e1k
cycle, the attainable suite and the tip's distance; direction_evidence RESULT.md,runs/native-s4-attainable-roofline-a/attainable.json;
summary: one line.

```bash
PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .
```

Front-matter check, then the final line, then the handoff:

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
python -m orchestrate.campaign.worker_handoff --slug native-s4-attainable-roofline-a
```

**Body:** R0 cells; the anchor tables (per capture and R2 suite); floor-by-anchor; the R3 rule diff; the R4 class table;
the R5 numbers; coverage and reconcile; paths and sha256 of every service result used; measured facts vs inference vs
unknowns.

## 6. Self-check before TASK-DONE

- [ ] R0 receipt read; trial number, verdict, six cells in RESULT.
- [ ] Every anchor value names its process and capture; the floor-by-anchor table is present.
- [ ] Every class's attainable states its formula, its S and dispatch count, and its fit; experts give (a) and (b).
- [ ] Recorded vs code dispatch counts reconciled per family; nothing extrapolated silently.
- [ ] attainable.json has every key of R5; the distance is given per e1k cycle and per suite (both variants).
- [ ] `git status --porcelain --untracked-files=no` is empty and HEAD == the dispatch base. No .trace, no file > 50 MiB.
