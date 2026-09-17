# Optimization ledger — Qwen3-4B / 1×B200

**Purpose:** one place that pairs **code merges** with **measured before→after** numbers.
Do not cite stale absolute boards without checking the tip column.

Live tip board: [`TIP-SCOREBOARD-qwen3-4b-b200.md`](TIP-SCOREBOARD-qwen3-4b-b200.md)  
Per-task detail: `EXPERIENCE.md` + `runs/<slug>/RESULT.md`  
Cell status: `CAMPAIGNS.md` · eligibility: `BACKLOG.md`

---

## 1. Current tip headline (cite this)

| metric | Omoe tip | SGLang | Δ |
|---|---:|---:|---|
| PP@4k FP8 | **23.67 ms** | 24.71 | **−4.2%** (ahead; B28) |
| PP@8k FP8 | **52.95** | 54.92 | **−3.6%** (ahead; B28) |
| TG@4k BF16 | **2.671** | 3.364 | **−20.6%** |
| TG@8k BF16 | **2.805** | 3.800 | **−26.2%** |
| PP@4k/8k BF16 | 29.7 / 65.1 | 29.3 / 64.2 | ~+1.4% behind |
| B16×512 FP8 | **~33.7 ms** | ~39.5–39.9 | **~−15%** ahead (DeepGEMM batched) |
| B16×512 BF16 | ~48.5–50.1 | ~49 | near parity |

Defaults for FP8 tip: `ANE_PREFILL_GEMM=fp8` ⇒ `ANE_B1_FP8_DG_ROLES=down`.

---

## 2. Recent merge ladder (2026-07-20 → 07-22)

Only **merged** items that moved wall numbers (or closed a door with a measured STOP).

| date | slug / commit | what changed | measured gain (same-session unless noted) | record |
|---|---|---|---|---|
| 07-20 | DeepGEMM SwiGLU default-on | bf16 batched SwiGLU in GEMM epilogue | B16×512 ~54→**~50.3** ms (−7% vs off) | EXPERIENCE `deepgemm-body-default-on` |
| 07-20 | bf16-gemm-tail | SGL add_norm + merged QKV | B16×512 50.83→**50.12** (−1.4%; bar 49.5 missed) | `runs/…/bf16-gemm-tail/` |
| 07-20 | B=1 DeepGEMM SwiGLU port | bf16 B=1 PP SwiGLU fuse | PP@8k 68.2→**65.3** | EXPERIENCE + archive |
| 07-21 | FA4 attn default | source-visible SDPA | e2e ~−0.33 ms (miss ≥0.8); default ON | `fa4-sdpa-bakeoff` |
| 07-21 | DeepGEMM FP8 batched | block-scale fp8 GEMMs B≥16 | B16×512 **38.94→33.68** (−13.5%); ~15% ahead SGL fp8 | `deepgemm-fp8-prefill` |
| 07-21 | B27 fp8 quant-fuse | fold act-quant into fused_add_rmsnorm | B16×512 **−0.68 ms** (~2%); gate stage-4 +1 | `fp8-quant-fuse` |
| 07-21 | **B28** selective B=1 DG `down` | B=1 FP8 `down` DeepGEMM | vs rowwise **26.19→23.67 / 58.08→52.95** (−2.5/−5.1 ms); clears SGL 24.71/54.92 | `b1-selective-deepgemm` + `d3f80af` default-on |
| 07-22 | tip-scoreboard-refresh | docs only | publishes live board; cell 2 → CLOSED-PARITY | `docs/TIP-SCOREBOARD-…` |
| 07-22 | **B29** gate_up 2nd role | `role@lo:hi` env (default inert) | **STOP**: accuracy OK, PP@8k paired gain ≈**0 ms** | `b1-gate-up-dg-accuracy-unlock` |

### B28 in one line (the FP8 PP flip)

| | PP@4k | PP@8k |
|---|---:|---:|
| Pre-B28 tip (rowwise B=1, post-win board) | 25.4 | 55.8 |
| vs SGL fp8 then | 24.4 (−4.1% behind) | 55.1 (−1.3% behind) |
| **Post-B28 tip (down DG)** | **23.67** | **52.95** |
| vs SGL fp8 SLA | 24.71 (**ahead**) | 54.92 (**ahead**) |

TG unchanged by B28 (decode still bf16 graph).

---

## 3. Closed / no win (still recorded)

| date | slug | verdict | why it matters |
|---|---|---|---|
| 07-21 | B26 fp8 rowwise rootfix | STOP | UE8M0 not the bug; block granularity is |
| 07-21 | PDL / add-norm deepen | STOP / PARK | PDL ≪1% e2e; can regress |
| 07-21 | CuteDSL TGV / QKV cluster pin / … | STOP | see BACKLOG B13–B22 |
| 07-22 | B29 gate_up DG | STOP | need fused gate_up quant to reopen |
| 07-22 | explore-8 nsys reports | MEASUREMENT | prefill busy≥99%; decode = weight GEMM |

---

## 4. Where each kind of record lives

| question | look here |
|---|---|
| What is the **current** PP/TG vs SGLang? | `docs/TIP-SCOREBOARD-qwen3-4b-b200.md` |
| What did **this merge** change and why? | `EXPERIENCE.md` one-liner + `runs/<slug>/RESULT.md` |
| Is the cell still open? | `CAMPAIGNS.md` |
| Can we retry a STOP? | `BACKLOG.md` reopen trigger |
| Kernel-level attribution | `runs/explore-8/*/REPORT.md`, tip profiles under `runs/profile/` |

**Rule:** every latency claim that lands on `main` must leave (1) an EXPERIENCE line with before→after, (2) a `runs/<slug>/` archive, and (3) an update to this ledger §2 **or** the tip scoreboard if absolutes moved.

---

## 5. Gaps / honesty notes

- Absolute PP/TG numbers across **different days** can drift ±0.5–1 ms; judge merges on **same-session A/B**.
- Batched (~33.7) and B=1 (~23.7/53) are **different code paths** — do not mix into one “fp8 win” sentence without saying which.
- explore-8 dirs 4/5/6/8 were empty and are being re-filled (2026-07-22); nsys 1–2 REPORT.md already on main (`f50dd10`).

## 6. explore-8 complete (2026-07-22)

All 8 REPORT.md landed. Scheduling levers PARKED. Next ≥1 ms candidates (need cell-2 reopen): B=1 qknorm⊕RoPE⊕KV-store fuse; B=1 norm→group-quant fold for B29 reopen. See `runs/explore-8/SYNTHESIS.md`.
