# OBJECTIVE — Wall-OSS-0.5 / NVIDIA Thor (SM110) FP8 optimization (omoe)

Owner-authorized 2026-07-29. **Engine = omoe only.**  
mizar-robo / FlashRT / PRD numbers are **external metric anchors only** —
**do not copy, import, or reimplement mizar-robo code paths.**

---

## Fixed target

| Field | Value |
|---|---|
| Model | `x-square-robot/wall-oss-0.5` |
| Weights (host) | `/home/wwxq/Projects/models/wall-oss-0.5` |
| Weights (docker `/mnt`) | `/mnt/models/wall-oss-0.5` |
| `ANE_MODEL_DIR` | `/home/wwxq/Projects/models/wall-oss-0.5` |
| Hardware | 1× NVIDIA Jetson AGX **Thor**, **SM110** (cc 11.0), single iGPU |
| Engine | **omoe** (`python -m omoe.*`) — not mizar-robo |
| Wall-X oracle checkout (host) | `/home/wwxq/Projects/users/caozhisen/wall-x` |
| Runtime env (host) | `ANE_VENV=/home/wwxq/Projects/users/caozhisen/wall-x/.venv` + `PYTHONPATH=<wall-x>` |
| Optional GPU container | docker `wall-oss-0.5` (`/model`←ckpt, `/workspace`←wall-x); prefer host venv unless Phase 0 proves otherwise |
| Precision goal | **FP8** dynamic per-token on V/L/A GEMM; **attention stays BF16/FP16** |
| Workload (omoe frozen board — correctness authority) | B=1, cams `face_view`+`right_wrist_view`, **448×448**, **H=32**, D=26, **10 flow steps**, TF32 off |
| Primary metric | synchronized `e2e_action_chunk_ms` via `python -m omoe.bench_walloss` (lower better) |
| Correctness | `python -m omoe.gate_walloss` + `--negative-control` |

Shared Thor hygiene: every GPU bench / nsys / nvcc holds  
`flock /mnt/users/wangxiaojian/shared/thor-gpu.lock` **in addition to** the
campaign GPU lease (`ANE_CAMPAIGN_GPUS=0`).

---

## Goal (one sentence)

Bring omoe Wall-OSS-0.5 **FP8** B=1 action-chunk latency on this Thor into the
**~70 ms** class (FlashRT / mizar Thor FP8 external tip ≈ **70–72 ms**), without
weakening the omoe continuous-action gate — then keep iterating while WIN bar
and budget allow.

---

## External anchors (metrics only — from mizar-robo PRDs / FlashRT tip)

These numbers calibrate ambition. They are **not** a license to port mizar code.
When harness or workload differs, **re-measure on this box** before claiming parity.

| Anchor | Approx value | Notes |
|---|---|---|
| FlashRT / FP8 production tip (user + PRD) | **~70–72 ms** | Target band for optimized FP8 path |
| mizar Phase 14 CUTLASS FP8 | ~86 ms | Earlier production anchor |
| mizar BF16 compile (Phase 4) | ~176 ms wall mean | BF16 reference class |
| mizar BF16 eager | ~354 ms / ~116 ms (board-dependent) | Do not mix boards |
| Operator-layer ceiling | ~67–73 ms | Stretch &lt;50 ms needs flow_steps 10→5 — **out of scope** unless owner reopens |
| FP8 vs BF16 go/no-go (PRD Phase 1) | **cos_sim &gt; 0.999** | Prefer this before claiming shippable FP8 |
| FP8 perf-phase regression floor (PRD) | **cos_sim ≥ 0.99** | Rollback if breached |
| Precision PRD aspirational | cos(FP8,BF16) ≥ 0.999; 3× var &lt; 0.0005 | Diagnose if stuck ~0.998 |
| wall-x e2e (omoe / B200 history) | cos ≥ 0.999, rel-L2 ≤ 8e-3 | Same bars as `gate_walloss` |

**Workload caveat:** mizar Libero boards often use **256×256 / H=10**; omoe gate is
**448×448 / H=32**. Latency anchors are directional until Phase 0 publishes a
same-session Thor omoe BF16 + FP8 baseline under the **frozen omoe board**.

---

## Success metrics (must be measurable)

1. **Primary:** `e2e_action_chunk_ms` median (omoe bench contract: warmups +
   median-of-5 or documented upgrade to 5 warm / 30 iters) under FP8 tip path.
2. **Win bar (per accepted default-path WIN):** ≥ **5%** e2e vs same-session tip
   **or** ≥ **1 ms** absolute, with gate green.
3. **Correctness (immutable judges):**
   - `python -m omoe.gate_walloss` → GATE PASS  
     (`rel_l2 ≤ 8e-3`, `cosine ≥ 0.999`, shape `(1, 32, 26)`)
   - `python -m omoe.gate_walloss --negative-control` convicts the broken path
4. **FP8 quality (campaign extra, not a gate rewrite):** report
   `cos(FP8, BF16)` on the frozen observation; treat **&gt; 0.999** as go/no-go for
   shipping FP8 default; **≥ 0.99** as hard rollback floor during perf phases.
5. **Anchor progress:** after Phase 0, track tip vs **~70 ms** external class and
   vs this-box BF16 omoe baseline (efficiency %).

---

## Budget

| Knob | Value |
|---|---|
| max_parallel_workers | **1** (single Thor iGPU) |
| `ANE_CAMPAIGN_GPUS` | `0` |
| max_tasks | 35 |
| max_wall_hours | 48 |
| Manager / worker | Codex `gpt-5.6-sol`, effort **`max`** |
| `ANE_CODEX_FAST` | `0` |
| ENABLE merges | gate-safe scaffolding OK with kill-switch + named consumer |
| max_consecutive STOP | 3 → propose saturation |

**Owner continuation — 2026-07-30 (BF16 pin).** The original 16-task budget was
extended by one archive-only task to requalify the owner-landed `c354103` Thor
loader/source pin. That qualification is complete.

**Owner continuation — 2026-07-30 (fusion / B200 transfer).** Budget is further
extended **17 → 25** to reopen `thor-profiled-kernel-fusion` and continue
bounded Thor remesurement of still-open B200 wall-oss transfer recipes.
Evidence: `manager-evidence/owner-fusion-continuation-reopen.md`. Do not treat
B200 absolute latencies as Thor wins; do not replay exhausted FP8 routes
without a new Thor-local consumer.

---

## Floor starting phase

**Phase 0 — Thor bring-up (mandatory first):**

1. Pin env: venv + `ANE_MODEL_DIR` + Wall-X root; run
   `python scripts/probe_vendor_env.py --require` (or record measured SKIP).
2. Reconcile loader pins: B200 defaults in `loader_walloss.py` /
   `gate_walloss.py` (paths, `CHECKPOINT_REVISION`, `WALLX_COMMIT`) may not
   match this Thor tree — **establish a Thor-local verified pin**, document in
   `runs/walloss05-thor-fp8-bringup/`, do **not** silently weaken gate bars.
3. BF16 oracle: gate PASS + negative control PASS.
4. Timed BF16 baseline + first FP8 candidate path (omoe-native / wall-x hooks
   only — **no mizar-robo imports**).
5. Record `e2e_action_chunk_ms` BF16 vs FP8 and `cos(FP8,BF16)`.

Then Phase 1+: profile → FP8 GEMM / graph / fusion levers on omoe + legal
vendor deepen, always citing headroom.

---

## Explicit out of scope

- **Copying or depending on mizar-robo** sources, wrappers, or `mizar_kernel` as
  the optimization substrate (reading PRD Markdown for numbers is OK).
- Training / changing flow-matching math / denoise 10→5 (unless owner reopens).
- Claiming mizar Libero **70 ms** as this campaign’s measured tip without a
  same-harness number.
- Editing oracle / gate semantics to chase latency (OPTIMIZATION-FLOOR G1).
- Multi-GPU or B200-only megakernel replay without Thor re-qualification.

---

## Human escalate when

- Checkpoint / Wall-X commit cannot be verified on this box
- FP8 tooling missing on SM110 and cannot be vendored legally inside omoe
- Shared GPU lock / iGPU contention blocks clean A/B
- Gate cannot load under local pins without owner pin change

---

## Attachments

- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`
- Metric contract: `docs/METRIC-CONTRACT.md`
- External metric refs (read-only):  
  `Projects/users/wangxiaojian/13_OpenMizar/mizar-robo/prds/wall_oss_05_*.md`
- Prior omoe Wall-OSS (B200) experience: `EXPERIENCE.md`, `runs/walloss05-b200-*`
  (transfer ideas only; re-measure on Thor)
