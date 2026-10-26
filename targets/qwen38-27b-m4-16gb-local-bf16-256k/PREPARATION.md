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
