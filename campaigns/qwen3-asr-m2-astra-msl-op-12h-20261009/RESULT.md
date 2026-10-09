**No optimization gain is admitted. Stock source `5be0df6839ed6bceebcf290a5d40d73a1602598c` remains selected and is independently quality-qualified.**

This report reflects canonical state at **2026-10-09T12:59:39.424064+00:00**. Campaign status is
**running**. All14 dispatched tasks are archived and safely cleaned through
the canonical lifecycle:12 STOP and2 historical FAIL. The manager Goal remains
incomplete until the remaining lifecycle actions are observed and audited. The
absolute deadline remains **2026-10-09 15:17:03 UTC / 23:17:03 Shanghai**.

The fixed target is original BF16 Qwen3-ASR-1.7B revision
`d69410f1c275f2b0fa60cbb9960edfcdb0ae0aec`, Apple M2/16GiB/macOS15.7.3, MLX0.31.2,
six real zh3/en3 clips, batch1, supplied language, empty context, greedy/max256,
checkpoint EOS151643/151645 and fresh request KV. Source, model and input semantics
remain fixed. No package/system change or remote push was made by this manager.

The [exact-stock qualification](../../runs/asr-m2-op-final-qualification/RESULT.md)
passed independent verification at11:56:03Z and archived at11:56:05Z. The manager
[audit](manager-evidence/final-qualification-terminal-review.json) checks17source/
contract objects,13original/audio files, all30measured rows and each repeat's score,
six complete identical semantic pairs, and actual handoff/completion receipts.
Numerical agreement is134/135,99.259259percent; Chinese27/27 and English107/108.
The corrupt-output control passes, with0/135 predictions matching. The selected
public/candidate builders both load the original native MLX model. No campaign-authored
MSL prototype is selected in the accepted source.

The original five-repeat official fixed-trajectory request benchmark reports **1182.610708748ms** equal-language
geomean, with Chinese627.692624329ms and English2228.109801260ms. Measured request
durations sum to43.565334415seconds. Six warmups are enforced by the unchanged
benchmark, which does not emit their timing rows. This is unpaired current context.
It supplies no before/after speedup, whole-request noise qualification or cross-engine
ranking. Peak MLX allocation4307249672bytes is not total process RSS.

| Archived task | Verdict / independent quality | Evidence and decision |
|---|---|---|
| [asr-m2-op-mlp-gemv](../../runs/asr-m2-op-mlp-gemv/RESULT.md) | STOP / PASS | Dual gate/up and activation MSL; exact full MLP outputs; AA/AB fail. |
| [asr-m2-op-head-consumer](../../runs/asr-m2-op-head-consumer/RESULT.md) | STOP / PASS | Native full-head control; complete outputs; AA fails seven state bands. |
| [asr-m2-op-head-tm8](../../runs/asr-m2-op-head-tm8/RESULT.md) | STOP / PASS | TM8 head MSL; exact full outputs; AA and one AB state guard fail. |
| [asr-m2-op-gqa-pair](../../runs/asr-m2-op-gqa-pair/RESULT.md) | FAIL / FAIL | Paired-query TG1024 pipeline limit896 prevents every candidate output. |
| [asr-m2-op-gqa-layout](../../runs/asr-m2-op-gqa-layout/RESULT.md) | STOP / PASS | Address-specialized paired-query TG1024 executes; exact outputs; AA/AB fail. |
| [asr-m2-op-encoder-qkv](../../runs/asr-m2-op-encoder-qkv/RESULT.md) | STOP / PASS | Native packed encoder QKV; fixed numerical tolerance and full quality pass; AA fails. |
| [asr-m2-op-decoder-qkv](../../runs/asr-m2-op-decoder-qkv/RESULT.md) | STOP / PASS | Segmented decoder QKV MSL; exact outputs/cache; AA/AB fail. |
| [asr-m2-op-encoder-quartet](../../runs/asr-m2-op-encoder-quartet/RESULT.md) | STOP / PASS | Exact encoder source replay with quartet-end checks; AA/AB fail. |
| [asr-m2-op-head-packed](../../runs/asr-m2-op-head-packed/RESULT.md) | FAIL / FAIL | Packed BF16 head loads; exact outputs; timing fails and canonical semantic receipt fails. |
| [asr-m2-op-head-receipt](../../runs/asr-m2-op-head-receipt/RESULT.md) | STOP / PASS | Exact head source quality and canonical semantic recovery pass; worker handoff remains blocked. |
| [asr-m2-op-mlp-down-packed](../../runs/asr-m2-op-mlp-down-packed/RESULT.md) | STOP / PASS | Packed down GEMV; exact outputs; AA/AB fail. |
| [asr-m2-op-mlp-residual](../../runs/asr-m2-op-mlp-residual/RESULT.md) | STOP / PASS | Scalar down/residual MSL; exact outputs; AA passes, AB ratio1.008241627490 gives no gain. |
| [asr-m2-op-final-qualification](../../runs/asr-m2-op-final-qualification/RESULT.md) | STOP / PASS | Unchanged stock quality qualified; original five-repeat benchmark retained as unpaired context. |
| [asr-m2-op-mlp-bm8](../../runs/asr-m2-op-mlp-bm8/RESULT.md) | STOP / PASS | Scalar BM8/TG256 down; exact outputs; AA passes, AB ratio1.014393709192 and one state guard fail. |

The two latest norm+MLP+residual A/A collections qualify only that local boundary
in their respective fixed windows. Their candidates show local increases, not gains.
Earlier failed controls and incomplete comparisons remain unchanged. Operator timing
is not added across stages or transferred into a request-level performance claim.
No physical instruction, bandwidth, occupancy, thermal or scheduling cause is asserted.

The [cutoff review](FRONTIER-AT-SOURCE-CUTOFF.md) records an unimplemented down-TM8
hypothesis, now parked with a future-budget reopen condition. Its effect is unknown.
Common whole-step graph/request calibration, safe removable host work and broader
backend coverage remain incomplete. [OPTIMIZATION-COVERAGE.md](OPTIMIZATION-COVERAGE.md)
retains the evidence and scope of each disposition. Finite rejected trials do not
prove saturation or an optimum. The source-dispatch cutoff passed at12:32:03Z.

The [prospective reallocation](POST-QUALIFICATION-REALLOCATION.md) reused the completed
exact-stock qualification after it finished far inside its90minute cap. It authorized
one additional archive-only BM8 task while retaining the last60minutes for audit
and closure. The accepted tip did not change, and no unchanged stock benchmark was
redrawn. The final audit reserve begins14:17:03Z. The12hour deadline and every gate
remain unchanged.

Delivery evidence is not uniformly complete. The first MLP task has an actual
manager-generated canonical READY receipt and final audit, with the original
pre-recovery audit preserved. GQA-pair retains READY but lacks its claimed completion
audit. Head-packed has actual failure custody and READY, while its failed canonical
semantic receipt remains failed. Head-receipt independently passes source quality
and canonical semantic review but retains an actual BLOCKED handoff and false audit.
The older vec4 task's missing handoff/audit also remains explicit. No historical
receipt was invented or replaced. [MANAGER-AUDIT.json](MANAGER-AUDIT.json) separates
these delivery records from numerical/source verification and archive custody.

The [delivery boundary](manager-evidence/final-delivery-boundary.json) records a
source-inspected promotion conflict: the accepted seed contains the protected
`campaigns/qwen3-asr-m2-12h-20261007/reference/oracle.json`, while promotion rejects
campaigns/ paths in its source delta. A canonical promotion preview must wait for
a legitimate terminal state. The public delivery contract also needs a reviewed
audio interface/adapter. Source qualification therefore does not establish source
promotion, a qualified target release or public-entry hardware qualification.

The existing [research restoration instructions](publication/README.md) and portable
stock bundle remain available. `git bundle verify` passed for the exact stock bundle.
Those reproduction artifacts are separate from formal target delivery. No new remote
publication is authorized.

Remaining manager work is to observe the canonical terminal transition, audit that
state, and inspect the terminal promotion preview without changing the judge or
source. The deterministic supervisor owns resource stopping. The manager must not
shorten the deadline, certify this open frontier, or mark its Goal complete from
this pre-terminal report.
