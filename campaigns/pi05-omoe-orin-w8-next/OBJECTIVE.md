# OBJECTIVE — π₀.₅ Orin W8 next (orthogonal to exhausted L SmoothQuant)

## Target

| Field | Value |
|---|---|
| Model | π₀.₅ / Pi05 (`pi05_libero_base`) |
| Hardware | 1× Jetson AGX Orin (sm_87; INT8 TC yes, **NO FP8 TC**) |
| Engine | **omoe** (not FlashRT / mizar tip) |
| Weights | `/home/wwxq/Projects/models/pi05_libero_base` |
| Cell | 13 |
| Direction | `w8-orthogonal-200` — remaining legal W8 toward ~200 ms cold tip |

## Goal (one sentence)

Find the next **gate-safe W8** lever that moves the default tip (≥5% / ≥20 ms vs
~304 ms under stock **8e-3**), without re-running the exhausted L-stage SmoothQuant
ladder (rungs A–E = TESTED_STOP for robust default-ON).

## Inherited scoreboard (do not re-prove)

| item | status |
|---|---|
| Default tip (A-quant ON, L OFF) | ~303–305 ms; tip relerr already **7.812e-3** |
| #7 A W8A16 (`gate/up/q`) | MERGED **default-ON** (−11.4 ms, zero added error at merge tip) |
| L W8A8 SmoothQuant ladder A–E | **EXHAUSTED** for robust 8e-3 default-ON; best ENABLE = **nq14** default-OFF (~275 ms opt-in) |
| Evidence | `campaigns/pi05-omoe-orin-int8/FRONTIER.md`, `runs/pi05-omoe-orin-l-w8a8-greedy/RESULT.md` |

## Preferred order (manager may reorder with fresh profile evidence)

1. **V / SigLIP (vision) weight-only W8A16** — same HBM-reload mechanism as A-quant;
   vision GEMMs are once-per-action but large; untested W8 surface on this tip.
2. **A-stage role widen** (remeasure `down`/`o`/`k`/`v` compositions on the *current*
   tip) — prior exclusions in `pi05_quant_a.py` are authoritative unless a new
   composed config clears 8e-3 with ≥20 ms.
3. **Opt-in L nq14 packaging / seed-robustness** only as ENABLE hygiene — **not** a
   default-ON flip unless owner relaxes gate to 2e-2 or tip becomes seed-robust.

## Success metrics

1. **WIN:** stock gate ≤8e-3 AND ≥5%/≥20 ms → flip the new W8 path **default-ON**.
2. **ENABLE:** ≤2e-2 + net-positive env-gated default-OFF substrate.
3. **STOP / close:** mechanistically exhaust the preferred order; propose next
   non-W8 lever (steps/KV) — do not invent more L SmoothQuant variants.

## Hard rules

- Stock `AGREE_RELERR_BAR=8e-3` **un-loosened** unless owner documents otherwise.
- **Forbidden:** re-dispatch L SmoothQuant rungs A–E; L weight-only W8A16; FP8 on
  sm_87; oracle/gate/harness edits; optimizing FlashRT/mizar as the tip.
- act-quant on any W8A8 path stays **FUSED** (no multi-kernel act-quant).
- Clean-room omoe implementation; FlashRT/mizar = reference only.
