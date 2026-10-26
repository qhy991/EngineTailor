# Owner escalation for Qwen3.8-27B M4 BF16 256K

Recorded UTC: 2026-10-26T02:15:08Z  
Campaign: `qwen38-m4-local-bf16-256k-s01`  
Issue: https://github.com/qhy991/EngineTailor/issues/114  
Integration base: `7aee0452f088ac333176c5e857661f6152e88e51`

## Decision

Campaign policy does not allow Phase 0 dispatch from the current substrate. The remaining
dependencies require owner-reviewed changes to shared policy, shared resource
coordination, protected target-gate infrastructure, and model-input access.

## Completed bounded preparation

- The registered optimization intake has SHA-256
  `793d2f3659b27e12ea20109d48a2273be18cf4d1d0c88aa769acc36db51fc51c`.
  Its five admitted candidates are MLX, MLX-LM, PyTorch MPS, safetensors, and
  Transformers Qwen3.5 semantic reuse.
- All 114 recipe-memory entries are classified. Fourteen relevant entries are
  linked to the five unresolved campaign directions.
- The snapshot manifest has SHA-256
  `b9e6e39c332690b08d07988616520cd5aec3686fe68290869ce6ba86802c5dbd`
  and binds 32 assets, 18 shards, and 55,586,114,863 total bytes to upstream
  commit `1d4bf0f2ff6012fd82039f2fa52739d0dd7c60c0`.
- Preparation job `snapshot-synthetic-01` passed 26 transport, capacity,
  filesystem-race, signal, and cache-isolation controls. Its result-bound review
  is `campaigns/qwen38-m4-local-bf16-256k-s01/.audit/preparation-reviews/snapshot-synthetic-01.md`.
- Preparation job `snapshot-download-01` verified nine assets totaling
  3,970,175,641 bytes. The first 3,966,730,552-byte weight shard matches official
  SHA-256 `ba0ce20aae489ad196733da5064bcdf159a1fe84f53336648196e1ebb7751b1c`
  and contains only BF16 tensors. Shard 2 retains a 73,420,316-byte resumable
  partial. The incomplete receipt SHA-256 is
  `5b712571730b33bc9adf2c3b45de70b6db379875bc84d3bb382427fdca687109`.
  Its result-bound review is
  `campaigns/qwen38-m4-local-bf16-256k-s01/.audit/preparation-reviews/snapshot-download-01.md`.
- The real-question draft proposes an MIT-licensed 221-file source pool and nine
  meaningful questions. Its SHA-256 is
  `aa794b33b4d43e55c42aa92523871bca022571fa782c1742291f4a3a07b9bef9`.
  Independent selector review, tokenizer-bound materialization, and original
  answers remain unpublished.
- GitHub authentication failed, so the manager made no remote issue, Project,
  or pull-request update.

## Unresolved owner dependencies

1. **Workload coverage.** The objective reports every case independently and
   forbids fabricated production weights. Policy 1 currently requires positive
   primary weights that sum to one. No task declaration can express all
   required cases with no production distribution and no aggregate.
2. **Metal lock ownership.** The target requires
   `/tmp/enginetailor-metal.lock` before
   `~/.cache/enginetailor/metal-measure.lock`. The shared runner sorts lock paths
   lexically and can wait for the next lock while already holding an earlier
   lock. A campaign-local nested wrapper can deadlock with a cache-first owner.
   The nested-lock proposal in `gate-corpus-design.md` is rejected and
   superseded by `campaigns/qwen38-m4-local-bf16-256k-s01/.audit/infra-blocker-options.md`,
   SHA-256 `ffaa4fe6c041ce4ba762ce30c14a48ad679554cbe5896536a17b1768eb8db7c6`.
3. **Trusted Qwen3.8 judge.** No reviewed reference, frozen originals,
   corrupt-output control, evaluator, registered gate, semantic adapter, or
   protected-path registration exists. Workers cannot author or modify these
   acceptance authorities.
4. **Exact snapshot access.** The host has no Hugging Face token. After the
   first shard, the guarded transfer averaged about 0.23 MB/s. An independent
   official 1 MiB range probe measured 0.15 MB/s. The corresponding completion
   estimates were about 63 and 94 hours, beyond the preparation cutoff and
   campaign window. Enabling adaptive concurrent Xet transfer would change the
   reviewed serial-writer and cache contract.
5. **Corpus protocol.** The draft does not yet fix the exact preamble, segment
   marker encoding, message serialization, complete template arguments,
   generation and stopping settings, conflicting-license rule, or answer-budget
   audit. The pinned tokenizer is also absent. An owner must review these choices
   before materialization.

## Why campaign-local workarounds are invalid

Invented workload weights would contradict the objective. Reusing another Qwen gate
would bind the wrong model or workload. Passing both locks to the current runner
reverses the required order; nested blocking locks are unsafe during mixed
rollout. An unreviewed corpus serialization would not freeze the experiment's
real inputs. A mirror, quantized checkpoint, concurrent Xet fetch, or second
weight representation would change the pinned input or resource contract. Only
an owner-reviewed substrate change can update these policies.

## Required owner correction

- Add a policy-1 `per_case_only` aggregation form with fail-closed validation.
- Add opt-in ordered, bounded, all-or-release lock acquisition.
- Add the protected Qwen3.8 resource owner, reference, evaluator, gate,
  semantic adapter, corrupt control, compiler pins, and tests.
- Amend the gate design and target `START.md` to remove the superseded nested
  lock proposal and bind the reviewed lock owner.
- Review and pin the complete corpus serialization and generation protocol.
- Provide authenticated official-Hub access or another reviewed exact-byte
  source, while retaining a single durable BF16 representation.
- Restore GitHub authentication and reconcile Issue #114 and Project 1.
- Start a new campaign from the corrected, reviewed substrate. Preserve this
  campaign and its partial snapshot as audit evidence.

## Disposition and non-claims

No worker task was dispatched and no candidate source was evaluated. All five
directions and fourteen linked relevant recipes remain unresolved. Snapshot and
corpus preparation do not prove model execution, 256K feasibility, numerical
correctness, semantic parity, performance, source acceptance, or target
qualification.
