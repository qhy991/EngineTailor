# Campaign PLAN — inkling2-native-m5ultra

- Objective: `OBJECTIVE.md`.
- Floor: `docs/OPTIMIZATION-FLOOR-checklist.md`.
- Window: 2026-11-23T10:31:29Z → 2026-11-24T10:31:29Z (24 h). Budget: 40 tasks, 1 worker.

_Manager: this file is yours. The owner handoff below lists measured facts and open questions only.
It does not choose directions. Replace it with your plan, register directions, and keep it current._

## Handoff from the owner session (2026-11-23)

**Engine.** `enginetailor/models/inkling2/native.py` plus `vendor/` (oMLX 0.8.2 text engine,
Apache-2.0). It is in-tree on main `e9f833ec`. No oMLX at run time.

**Phase 0 closed** (`runs/inkling2-native-m5ultra/validation/VALIDATION.md`):
- SEMANTIC PASS 7/7, both controls convicted, 0 garbled.
- Teacher-forced 98.438%: 6 rank-1 near-ties in p4096. **Recorded only.**
- Negative control 46.354%.

**Stage-1 baseline.** oMLX MTP-off, clean single server, full × 3:
- suite **703.78 s**;
- quick tier 117.76 s.

It is 2.1% faster than oMLX with MTP on (718.53 s): on this machine MTP costs about as much as it saves.

**Starting point.** Native judge ledger trial 1, fast tier, unmodified tip: quick suite 130.12 s,
**+10.5% behind**.

| cell | native TTFT | oMLX MTP-off TTFT | native TPOT | oMLX MTP-off TPOT |
|---|---|---|---|---|
| e1k/o1024 | 0.29–0.31 s | ~0.38 s | 20.6 ms | ~19.6 ms |
| e10k/o1024 | 2.85 s | ~3.14 s | 21.2 ms | ~20.1 ms |
| e100k/o1024 | **56.9–57.2 s** | ~47.7 s | 26.5 ms | ~25.4 ms |

- Native prefill is faster up to 10k.
- At **100k prefill it is about 17% slower**. That is the largest single latency term.
- Decode is about 5% slower in every cell.
- Peak footprint was 74.8 GB at e100k, against a judge ceiling of 84 GB.

**Same model code, different speed: the first thing to explain.**
- The vendored text engine is byte-identical to oMLX's (`vendor/VENDOR.md`).
- Whatever makes oMLX faster at 100k prefill and in decode therefore lives *around* the model, in
  oMLX's runtime. Candidates:
  - prefill chunking / `prefill_step` (oMLX scheduler vs native's fixed 2048);
  - the MoE expert path (oMLX's compiled `quant_matmul` extension vs the vendored Python NAX probe:
    `vendor/kernels.py:332`, `vendor/nax.py` and the `is_nax_available` truth table);
  - attention kernels oMLX ships prebuilt (`custom_kernels/attention`, `sparse_index`);
  - per-step sync and readback, e.g. `native.generate` calling `.item()` every token;
  - cache allocation.
- Attribute first, then port or beat what oMLX does.

**Instruments and rules:** see the OBJECTIVE and `tasks/TEMPLATE-native.md`.

**Judge.**
- `orchestrate/inkling2_judge_service.py --engine native request ... --wait`. The service runs until
  the deadline.
- Ledger: `~/Research/inkling2-native-judge-evidence/ledger/`.

**Known, unfixed (evaluator, deliberately left):** semantic answers end with a literal
`<|end_message|>`. The verdict is unaffected.

## Directions

_None registered yet._
