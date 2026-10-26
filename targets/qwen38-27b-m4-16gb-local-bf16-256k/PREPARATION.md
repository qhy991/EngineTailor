# Local-storage preparation

Issue: https://github.com/qhy991/EngineTailor/issues/114

## Scope and evidence

This separate target implements the active owner Goal allowing local storage.
The earlier T7 target remains an unlaunched preparation record. On 2026-10-26,
`diskutil list external physical` remains empty and USB enumeration shows no T7.
The internal APFS data volume reports 99541832 KiB available, about 94.93GiB.
These observations establish storage identity and a conditional fit, not I/O
performance or model support.

The [earlier preparation](../qwen38-27b-m4-16gb-t7-bf16-256k/PREPARATION.md)
records official model metadata and capacity arithmetic. The revision remains
`1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`. Its 18 declared safetensors shards total
55563006776 bytes. Downloaded hashes and local BF16 headers are not yet verified.
Full BF16 attention KV at 262144 positions requires 16GiB. The prospective budget
is one 51.75GiB checkpoint, 16GiB KV, at most 6GiB extra disk workspace and a
20GiB free-space floor. Shared filesystem activity can invalidate that fit.

## Startup prerequisites

The owner approved the three shared recipe inventory additions. PR #115 merged
and normal base generation passed using process-local MacOSX26.5 SDKROOT.
GitHub Actions jobs did not start because of its budget limit. Local checks do
not constitute remote CI success or model qualification.

The new objective preserves BF16 weights, BF16 KV, FP32 recurrent state, exact
full-history semantics and the 262144-token endpoint. No original-output corpus,
reviewed model gate, canonical intake or measured long-context run exists yet.
The persistent manager prepares those before any source optimization dispatch.
A running manager is control-plane liveness, not successful 256K inference.

## Owner decisions 2026-10-26 (escalation of `qwen38-m4-local-bf16-256k-s01`)

The owner addressed the escalation in `OWNER-ESCALATION.md` as follows.

- **Weights from ModelScope, same bytes.** The owner approved ModelScope
  (`Qwen/Qwen3.8-27B`, `master`) as the transfer source. The pinned identity is
  unchanged: revision `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0` and the HF
  manifest `b9e6e39c332690b08d07988616520cd5aec3686fe68290869ce6ba86802c5dbd`.
  ModelScope lists all 32 assets. Its SHA-256 and size match the HF LFS identity
  for all 18 safetensors shards. Every fetched asset is accepted only if it
  matches the HF identity: LFS sha256 and size for shards, HF git blob sha1 for
  the other files. A mismatch stops the transfer. Measured throughput is about
  8-9 MB/s, so the full snapshot takes about 2 h instead of 63-94 h. The receipt
  is `.download-state/receipt-modelscope-01.json` in the snapshot directory. This
  keeps one BF16 representation; nothing is converted or re-quantized.
- **Lock order.** Fixed in shared infrastructure by an opt-in ordered
  all-or-release mode of `orchestrate/lock_run.py` (see `START.md`). The default
  sorted mode is unchanged.
- **Workload coverage.** Fixed by an opt-in `aggregation: per_case_only` form of
  policy 1 (`docs/WORKLOAD-COVERAGE.md`): every declared case is a zero-weight
  guard, reported on its own, with no weighted aggregate.
- **Still open, by owner choice.** The Qwen3.8 reference, gate, corrupt-output
  control, semantic adapter and corpus serialization protocol are acceptance
  authorities. The owner asked for a feasibility measurement first (does a short
  context run on the 16 GB M4, seconds per token, whether SSD read bandwidth
  bounds it) and a draft proposal for these authorities to review, not a direct
  registration. No optimization campaign starts until they are reviewed.
