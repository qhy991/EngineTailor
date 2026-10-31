---
id: minicpm-packed-residual-ownership
op: rmsnorm
technique: layout-change
bottleneck: capture-incompatibility
hardware: applegpu_g16g (Apple M4), MLX 0.31.2
regime: compiled decode, BF16 batch=1, width2048, native KV capacities256..2304
verdict: CONDITIONAL
effect: Complete worker40 request1593.658161->1581.002281ms (0.794140%); independent manager40 request1591.930388->1572.864728ms (1.197644%); both fixed stability/case rules PASS, admitted ENABLE. Ordinary A/B/B release8active/0cached; no physical-cause or cumulative gain claim.
evidence: runs/minicpm-packed-residual-ownership; campaigns/minicpm5-m4-agent-18h/measurement-review/PACKED-ADMISSION-REVIEW.md, PACKED-WORKER-AUDIT.json and PACKED-MANAGER-AUDIT.json; gate430/433 EN262/ZH168/control rejected/all16 complete meanings PASS; exact-df final qualification and public1dc682fc qualified.
source: runs/minicpm-packed-residual-ownership
date: 2026-10-05
preconditions: two required same-dtype outputs can occupy one fixed contiguous allocation, both slice consumers remain live, engine-owned compiler and kernel closures release normally
model-scope: dense-transformer, pre-norm, BF16 cast-before-weight norm
failure-modes: alias-sensitive consumers, unequal dtypes, unsupported geometry, changing either BF16 rounding boundary, treating logical nodes as physical launches, treating successful release as proof of an old retention cause
transfer: MiniCPM5-2B official BF16 DSpark / Apple M4 (2026-10-06) HELD for retained cast/geometry and live-consumer correctness: qualified OFF packed mechanism preserved; rowwise packed residual consumers and actual target/draft/tap prefix rollback pass all22 real edges plus430/433 and full semantics at95f6019. No new A/B/B destructor/release attribution or standalone layout gain claimed. Evidence runs/minicpm-dspark-block-parity and independent event122.
code: enginetailor/models/minicpm/candidate.py:_make_packed_residual_norm,LocalSeams.step_call
---

Two simultaneous outputs can retain their values and logical byte count while
using one native output allocation. For MiniCPM, pack the rounded residual and
normalized value into BF16 (2,1,2048), then feed (1,1,2048) slices to the skip and
projection consumers. The single-output CustomKernel representation avoids the
native multi-output sibling representation; this is a structural fact, not an
identified cause of the earlier two-output retention failure.

Keep the two rounding boundaries: round the residual addition to BF16 before
FP32 variance accumulation; round normalized values to BF16 before multiplying
the BF16 weight. The fixed TG256 kernel assigns eight values to each lane and
changes only the two output-store targets of the prior rounded mechanism.
The initial embedding norm has no preceding residual and stays unchanged.

Before selecting this layout, run sequential independently owned engines using
the real workload. Drop every session/view, restore private instance classes,
clear owned compiler/kernel fields through ordinary close, drop owners, and
perform supported GC/synchronization/allocator clear. Record supported weakrefs
and declare unsupported ones. The A/B/B test here returned8 active bytes and
zero allocator-cache bytes for every cycle, with no supported owned roots or
class mutation left alive. This tests public release, not OS residency or the
native callable's destructor, whose Python weakref support is absent.

Full consumer arithmetic and resource checks precede timing nomination.
The fixed filter kept all84 KV roots and both residual consumers, postponed
diagnostics until both timed cases ended, and retained all160 timing samples
and1344 raw arrays externally. Despite168 elementwise-identical standalone
seams and21 identical predictions per case, the complete compiled candidate
changed some live KV values. Therefore the unchanged teacher-forced quality
gate, full frozen-answer review and complete paired E2E stability protocol
remain necessary; release success and local equivalence do not admit source.

ROOT curated the independently admitted result on2026-10-06 after source
promotion and base recovery. Both complete40-arm sets passed ratio<1,
one-sided95% upper bound<1 and every-case median ratio<=1.03. The engineering
gain has no imposed minimum effect-size floor. Live KV drift remains recorded;
registered teacher-forced overall/per-language quality and all16 full original
answer reviews passed. The final exact source and public target also passed.
This measured source result does not identify why the earlier dual-output owner
retained roots or prove physical launch/traffic savings. The conditional verdict
preserves geometry, rounding, ownership and consumer preconditions for transfer.
