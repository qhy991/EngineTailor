# run: clef-m4a012-closeout-20261112

- branch:      agent/clef-w1-extend-bf858e3dc6c7
- base:        cbc03f15 (origin/main, 2026-11-12), merged into this branch at 0e0e12ee
- started:     2026-11-12T (round 48)
- worktree:    /Users/haiyan-mini/src/EngineTailor/clef-w1-extend-bf858e3dc6c7
- host:        Apple M4 (10 cores), 16 GiB unified memory
- issue:       qhy991/EngineTailor#301 / #300 (closeout), consolidating #309 / #316 / #318 / #322
- device:      **no.** `device_runs: 0`. This round runs nothing and changes no source,
               no suite, no judge, no oracle and no criterion. Every number is quoted
               from an already-archived run and carries its source inline.

## What this round is

An evidence consolidation for PR #301. The Clef m4a012 evidence is spread over six run
directories written by two lanes across four rounds; this collects it into one record,
states the remaining ceiling as an explicit upper bound, and pins down the single hard
blocker by direct verification rather than by recollection.

## Sources, each quoted number traceable

| section | source run | what is taken |
|---|---|---|
| §1 three-stratum ABBA | `runs/clef-length-domain-abba-20261112/` | gains, A/A floors, block counts, guardrails |
| §2 five-point curve | `runs/clef-tile-probe-20261112/` + above | tiles 4/7/8/11/15, the step refutation |
| §3 2048–4096 limit | `runs/clef-length-domain-abba-20261112/` §5 | two VOID attempts, the #305 T=3514 narrowing |
| §4 decomposition | `runs/clef-decompose-20261112/` (this lane) and `runs/clef-short-context-breakdown-20261112/` (sibling lane) | both lanes' shares, the `P = S − overlap` identity, ANE per-call |
| §5 GDN | `runs/clef-gdn-inspection-20261112/` | group shares, the three pre-registered criteria, 90.8% of GEMM peak |
| §6 ceiling | `runs/clef-gdn-inspection-20261112/` §6.1 + `runs/clef-attention-direction-20261112/` | the four GDN legs (9.2%), attention ideal ceilings |
| §7 methodology | `recipes/measure-component-ceiling-before-optimizing.md` | the R6 downgrade and its cause |
| §8 blocker | verified live this round (see below) | |

## §8 was verified, not recalled

Three checks run in this worktree on 2026-11-12, because an earlier statement by this
lane about the second blocker turned out to be wrong and should not be repeated:

1. `ls /Users/haiyan-mini/Agent4Kernel/clef-m4-phase0-20261017/` → **No such file or directory**.
2. m4 `BINDINGS` parsed from `protocol_contract.py`: **27 entries, 16 under `targets/`,
   11 under `campaigns/`**. Each `targets/` entry hashed against its in-repo blob:
   **16 match, 0 differ, 0 missing**.
3. `protocol_contract.data_path()` resolves **every** binding under `DATA_ROOT`, so the
   11 `campaigns/` entries — including `original/outputs.jsonl`, the frozen stock baseline
   the semantic review pairs against — are unreachable.

**Correction recorded in §8**: this lane previously said twice that the semantic review
was *not* blocked by the data root. The corpus being in-repo is correct; the pairing
baseline being in-repo is not. The registered review is blocked too.

## Not claimed

- No acceptance. The registered m4 gate is NOT RUN and cannot be run here.
- No cell closure. `clef-flash9b-4bit-m4-text-b1-4k` stays **OPEN**; whether the line
  closes is the owner's scheduling call, not this round's finding.
- The 9.2% figure is an upper bound with every leg idealized, not an attainable gain.
