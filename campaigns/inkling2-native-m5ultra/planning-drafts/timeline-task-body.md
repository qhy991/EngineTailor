
# TASK native-stage2-timeline-a: read-only Metal timeline of the Stage-2 tip (owner request)

**Read-only measurement** (`change_class: measurement`, `integration_policy: archive_only`).
- You write no source and make no commit.
- You do not submit a judge request: the tip's admission is already recorded in the judge ledger for this exact commit.
- Flow: `ralph_loop`.

**This task is done only when all three hold:**
1. `RESULT.md` exists with valid front matter;
2. `RESULT.md` ends with `TASK-DONE native-stage2-timeline-a`;
3. `python -m orchestrate.campaign.worker_handoff --slug native-stage2-timeline-a` prints `HANDOFF READY`.

**Hard time box:** 90 min wall. Write RESULT by dispatch + 80 min at the latest, with whatever has been measured. If time runs short, the roofline table and the owner answer come before the confirm/correct table.

## 0. What to measure, and why

**This is a decision deliverable.** The owner asked for it directly, to see **the gap to roofline** per phase and decide
**whether to keep optimizing** this lane. The RESULT must answer that question with numbers and stated uncertainty.

Every Stage-2 attribution so far is in-process: forced-eval
walls, replays, and one-command-buffer encode-vs-wait timing. None has a Metal timeline check. Confirm or correct these
numbers:

| claim | source | value |
|---|---|---|
| The MTP verify cycle is GPU-paced | `campaigns/inkling2-native-m5ultra/evidence/s2u6-salvage/price-tail.json` | e1k: host encode ≈ 9 ms vs GPU ≈ 20 ms per verify |
| Unattributed in-chain time inside the e100k verify | `campaigns/inkling2-native-m5ultra/evidence/s2u4-salvage/r0/price-verify.json` | ≈ 12.8 ms of ≈ 32.8 ms (before units 6-8) |
| GPU cost per removed glue launch | `s2u6-salvage/worker-RESULT.md` | ≈ 1.2 µs |
| e100k prefill chunk (S ≈ 98k) | `campaigns/inkling2-native-m5ultra/evidence/s2u7b-salvage/worker-RESULT.md` | GPU-paced, ≈ 590 ms of GPU per chunk after the glue kernels |

## 1. Tooling (verified on this host; `campaigns/inkling2-native-m5ultra/evidence/XRTRACE-VERIFICATION-manager-20261125.md`)

```bash
export DEVELOPER_DIR=/Applications/Xcode.app/Contents/Developer   # required: system xcode-select is CommandLineTools
T="/Applications/Xcode.app/Contents/Applications/Instruments.app/Contents/Packages/GPU.instrdst/Contents/Templates/Metal System Trace.tracetemplate"
xctrace record --template "$T" --time-limit <N>s --output <path>.trace --attach <pid>
xctrace export --input <path>.trace --toc
xctrace export --input <path>.trace --xpath '/trace-toc/run/data/table[@schema="<schema>"]'
```

Load `skills/metal-profile-report/SKILL.md` (bounded CLI collection, explicit-schema export, M5 notes) and
`skills/enginetailor-profiling/SKILL.md`, and follow them.

## 2. Protocol

1. **One model process, under the accelerator lock.** Use `python -m orchestrate.lock_run --lock "$ENGINETAILOR_ACCELERATOR_LOCK" -- <script>`
   with the engine interpreter: oMLX app CPython 3.11 + MLX 0.32.4 via `PYTHONHOME` / `PYTHONPATH`, as in previous tasks. It
   runs the tip's default path with **MTP on**.
   - The script loads the model and does an untimed warm-up.
   - It then prints its pid and waits for a trigger file before each measured phase:
     - (a) e1k request: decode ≈ 256 tokens;
     - (b) e100k request: prefill (not traced), then decode ≈ 128 tokens traced;
     - (c) one e100k prefill chunk at S ≈ 98k (traced).
   - Prompts come from `enginetailor/models/inkling2/testdata/inkling2-e2e-prompts.json`.
   - You attach `xctrace record --attach <pid>` (with `DEVELOPER_DIR` set) just before touching each trigger, with a time
     limit covering the phase.
   - Also run each phase once untraced, in the same process, to measure **trace overhead** (wall with vs without capture).
2. **Export and analyze.** Write explicit-schema exports and a summary JSON. Per phase:
   - GPU busy fraction of wall;
   - command buffers and encoders per verify cycle or decode step;
   - GPU time by kernel name, grouped into experts (`gather_qmm` / qmv / dedup kernel), dense gemv copies, attention (2-pass
     SDPA copy / NAX prefill kernel), fused glue custom kernels, remaining MLX elementwise/reduction kernels, draft, lm_head;
   - host gaps between command buffers.
3. **Compare** with the table in section 0: confirmed / corrected / not measurable, with the numbers. **Highest-value missing
   number:** the unattributed ≈ 12.8 ms of the ≈ 32.8 ms e100k verify (`s2u4-salvage/r0/price-verify.json`, before units
   6-8). Re-measure the e100k verify on this tip and attribute that residue by kernel or by host gap.
4. **Roofline.** In the same process, untraced, before the phases:
   - Measure **achievable memory bandwidth**: a large MLX bf16 copy and a sum reduction, ≥ 4 GB each, best of 5. Also
     measure **achievable matmul throughput** for one prefill-shaped `gather_qmm` / q4 matmul and one bf16 matmul.
   - Compute the **bytes a decode step and a verify cycle must move**: active expert weights + dense weights + lm_head + the
     KV / conv state read at e1k and e100k, from the loaded model's shapes and dtypes. Also compute the **FLOPs of one e100k
     prefill chunk**.
   - Floors:
     - decode step and verify cycle: floor = bytes / achievable bandwidth;
     - prefill chunk: floor = max(FLOPs / achievable matmul throughput, bytes / bandwidth).
   - Report the **gap = measured GPU time / floor**, and wall / floor, per phase. State the uncertainty, e.g. which bytes are
     assumed resident or reused.
5. **Evidence.** Traces are large (≈ 150 MB):
   - keep them **outside the worktree**, at `/Users/infini-studio/Research/inkling2-native-external-evidence/native-stage2-timeline-a/`;
   - put a sha256 + byte-size manifest under `runs/native-stage2-timeline-a/`;
   - keep every file under `runs/**` ≤ 50 MiB;
   - export summaries as JSON / CSV.

## 3. Boundaries

- Read-only:
  - no tracked-file edits and no commits (the handoff checks that the source tree equals the dispatch base);
  - no judge requests;
  - no installs, no sudo (do **not** run `xcode-select -s`; use `DEVELOPER_DIR`), no pushes. Never print credentials.
- One model process at a time, under the lock. Footprint ≤ 84 GB, swap growth ≤ 2 GB. Release the lock before writing RESULT.

## 4. RESULT.md

```bash
python3 -c "import sys; sys.path.insert(0,'.'); from orchestrate.campaign.collect import parse_front_matter as p; d=p(open('RESULT.md').read()); [print(k, '=', d.get(k)) for k in ('slug','verdict','gate','recipe_outcomes','direction_id','direction_outcome','direction_reason_code')]; assert all(d.get(k) for k in ('slug','verdict','direction_outcome')), 'FRONT MATTER BROKEN'"
```

**Front matter:**
- `slug: native-stage2-timeline-a`
- `verdict: STOP` (read-only diagnostic)
- `gate:`
  - Run `PYTHONSAFEPATH=1 /Users/infini-studio/Research/EngineTailor-internal/.venv/bin/python /Users/infini-studio/Research/EngineTailor-internal/enginetailor/models/inkling2/gate_native_judge.py --runtime-worktree .`.
  - Write `PASS` if it prints GATE PASS: the qualification trial covers this exact commit. Otherwise `FAIL`.
- `default_on: false`, `win_bar_met: false`, `strategic_merge: false`, `regressions: none`
- `metric_name: suite_request_latency_s`, `metric_direction: lower`, `metric_level: L2`
- `recipe_outcomes: none`
- `direction_id: native-stage2-timeline`, `direction_outcome: TESTED_STOP`, `direction_reason_code: MEASURED_STOP`
- `direction_reason:` one sentence with the main finding
- `direction_evidence: RESULT.md,runs/native-stage2-timeline-a/timeline-summary.json`
- `summary:` one line

**Body:**
- the per-phase timeline table;
- the confirm / correct table vs section 0;
- trace overhead;
- **the roofline table:** phase | measured wall | measured GPU | floor | GPU/floor | wall/floor | assumptions;
- **the three largest GPU-time classes still open**, with ms per cycle or chunk. This is the input to the successor plan.
- **a one-paragraph answer to the owner's question:** where the remaining gap to roofline is (host, GPU kernel efficiency,
  or bytes), and whether further optimization of this lane is likely worth it, with a priced upper bound on the remaining
  suite gain.

**Then:** append `TASK-DONE native-stage2-timeline-a` as the last line and run
`python -m orchestrate.campaign.worker_handoff --slug native-stage2-timeline-a`.
