# EngineTailor campaigns

No previous campaign is resumed by the namespace migration. Register a fixed
target and an evidence-backed OPEN cell before dispatching. Previous campaign
state is preserved under the [archive policy](docs/ARCHIVE.md).

| Cell | Model | Hardware | Workload | Status | Evidence |
|---|---|---|---|---|---|
| qwen3-06b-m4-bf16-realqa-v1 | Qwen3-0.6B c1899de | Apple M4 /16GiB | realqa-v1-b1-ctx2048-o160 BF16 | OPEN | Calibration d8d67051 and available-peer0296869e independently PASS on unchanged df22; zero-draw cd9a3271 resource failure preserved. Same-day peer anchor recorded with two uncertain SG answers and unavailable allocator peaks. Phase1 host diagnostic independently PASS/archive dcff03de, nomination inconclusive from observer order effects. Device-feedback blocked with reopen trigger; distinct single-pass prefill eligible. No source gain, parity or saturation. Original12h clock/three-agent/one-M4 amendment unchanged. |
| m4-bf16-p512-o128 | Qwen3-0.6B c1899de | Apple M4 / 16 GiB | chat-p512-o128-b1 BF16 | OPEN | runs/mac-qwen3-opt-bootstrap/RESULT.md; fixed target optimization requested by owner |
| minicpm5-m4-agent-v1 | MiniCPM5-2B f974000 | Apple M4 / 16 GiB | agent-v1-b1-ctx4096-o256 BF16 | OPEN | campaigns/minicpm5-m4-agent-18h/continuation-24h/FINAL-DELIVERY-REPORT.md. Original18h/fixed24h history preserved. Qualifieddf295dd7 promoted45a9bf9b; parentless public1dc682fc real M4 hardware_qualified03:47:50Z. Source search stopped_incomplete by supported03:35:52 cutoff;7directions/3memory unresolved. No scientific saturation/roofline/parity claim or owner cell-status flip. |
| clef-flash9b-4bit-m4-text-b1-4k-v1 | CLEF-Flash9B b5adbe2 affine-Q4/BF16 head | Apple M4 Mac16,10 / 16 GiB | serial SystemOne typed decisions B1 <=4096, full logits/probabilities | OPEN | Owner selected a new bounded M4 experiment; `campaigns/clef-flash9b-m4-transfer-20261013-s01/OBJECTIVE.md` and registered intake `e5fbb5429674`. Trusted reference/gate bootstrap and fresh M4 headroom remain pending; M1 timing is not target evidence. Hard deadline 2026-10-13T16:34:32Z, one source candidate, unresolved common coverage means incomplete rather than saturation. |
| qwen3-asr-m2-offline-v1 | Qwen3-ASR-1.7B d69410f | Apple M2 / 16 GiB | offline-asr-b1-zh3-en3-o256 BF16 | OPEN | campaigns/qwen3-asr-m2-12h-20261007/OBJECTIVE.md; bootstrap/receipt.json; runs/asr-m2-aa-calibration/RESULT.md; owner-authorized twelve-hour target campaign, calibration/search unresolved |

2026-10-02 owner decision pending: propose **CLOSED-SATURATION** for
`m4-bf16-p512-o128` under EXPERIMENT§3.3/A4. After one integrated≥5% source
win, six successive bounded source cycles admitted no≥5% source improvement;
all eight registered directions and101 recipes are evidence-disposed. Exact
accepted f9bc609 independently qualified and archived in
`runs/m4-final-qualification/`: five positive original-public/final-fusion
paired blocks, median6.126347%,220/222 agreement and16 identical complete
semantic records. See `campaigns/qwen3-m4-bf16-opt/SATURATION-AUDIT.md` and
`FINAL-SCOREBOARD.md`. This proposes measured frontier closure; it does not
claim an absolute roofline or external-engine parity. Cell remains OPEN until
the owner confirms the status change.


2026-10-03 continuation owner decision pending: renewed finite-frontier closure
proposal after mandatory local/block/full-step graph and common-method coverage,
including OWNER-STABLE-GAIN's reopened sub1% candidates. Sole new source is the
independently accepted decoder block16955ccf; final exact-tip read-only archive
and manager audit confirm incremental2.312994092%/5positive and separate fresh
public cumulative15.220115089%/5positive,220/222 and16 unchanged original answers.
Full-step confirmation4/5positive and attention prefix/tail0/5 each fail the new
stability rule; every raw draw retained.11 directions/101 memory entries closed,
no unresolved measured applicable consumer, no hardware-ceiling claim. See
campaigns/qwen3-m4-bf16-continuation/FRONTIER-AUDIT.md and SCOREBOARD.md.
The cell remains OPEN until owner confirmation; canonical campaign terminal
and hardware-qualified delivery are separate from this owner ledger decision.

2026-10-09T21:16:33Z — Qwen3-0.6B / M4 realqa stage02 (qwen3-m4-engine-8h-20261009-s02) reached stopped_incomplete through its original source cutoff. Six tasks archived, no source gain admitted, exact unchanged d770 source independently qualified, prior hardware-qualified f09 target retained. Twelve directions and 37 relevant recipe entries remain unresolved. The realqa cell remains OPEN; this is resource closeout, not an owner closure proposal or saturation. See campaigns/qwen3-m4-engine-8h-20261009-s02/SEARCH-REPORT.md.
