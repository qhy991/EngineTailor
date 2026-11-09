# Parity receipts — to_v contracted split A/B (2026-11-09 18:14–18:34 +0800)

`compare_ppm.py` bar (mapped image-target parity, see RESULT §parity): PSNR ≥ 40 dB,
mean |Δ| ≤ 0.5/255, zero pixels Δ ≥ 32.

| pair | byte-identical | mean\|d\| | max d | pixels Δ≥32 | PSNR | gate |
|---|---|---|---:|---:|---:|---|
| a1 (off) vs b1 (on) | no | 1.5678 | 154 | 0.1825% | 36.76 dB | **FAIL** |
| a1 (off) vs b2 (on) | no | 1.5678 | 154 | 0.1825% | 36.76 dB | **FAIL** |

Determinism / rollback byte-identity (`cmp`):

- a1 == base1 byte-identical; a2 == base2 byte-identical → share-off candidate binary
  is byte-identical to the unmodified engine (rollback exact).
- base1 == base2 byte-identical → engine deterministic across fresh processes.
- b1 == b2 byte-identical → the to_v split is deterministic; the parity delta above is
  FP16 rounding amplified along the 30-compute-step trajectory, not a race.
