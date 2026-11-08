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

2026-11-04 — **GPU/ANE wavefront on `minicpm5-m4-agent-v1`: direction STOP, cell
status unchanged.** This closes a *direction* inside an OPEN cell; it is not a
cell-status proposal and does not touch the cell's own OPEN evidence above. The
42-program ANE MLP wavefront on MiniCPM5-2B is stopped because the three escapes
from int8 per-channel are each blocked by a separate measurement: Core ML cannot
express affine Q4/group-64 so community MLX quantizations of this checkpoint
(`abenzerps/MiniCPM5-2B-MLX-{8,4}bit`, base `openbmb/MiniCPM5-2B` rev
`3497c460`) must be dequantized and re-quantized into the format that broke
(ledger L4 — this community-weights screen is a 2026-11-04 desk screen against
the ledger and the published model cards, with **no probe of its own**), and
they are GPU weights at a **different base revision than the frozen target
`f97400052a43d642bbc6e9975e2397e3ae6a6b52`**, so adopting one invalidates the oracle, the 16-case
reference trajectories and both gate layers — a new target, not a fix; per-block
int8/uint4 is not placed on the ANE (0.7 TF/s at T=512) and is *less* accurate
than per-channel, with only FP16 meeting the 2.5e-3 budget (L5); and int8
per-channel, the only survivor, produces **non-language output on both long
cells with 0 of 2 required facts preserved** (probe-7), while the same K=2 split
with the MLP on the GPU is token-identical to baseline on all 16 cases. Reopen
needs a Core ML weight format that did not exist at L4/L5, or a diagnosis that
probe-7's output is a fixable fusion/scale bug rather than the 3.5x-budget
accuracy the table predicts. **This is a model-level stop on MiniCPM5-2B, not on
the wavefront strategy**, which merged at +12.43% on Jev's 24 layers. Evidence
`runs/minicpm5-wf-probe-{3,4,5,6,7}/RESULT.md`, BACKLOG 2026-11-04 entry, the
private `graft` Apple ANE lessons ledger (L4, L5), and the write-up
`wasabi/experiments/ane-failed-cases/int8-quantization-closed.md`.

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

2026-11-08 owner decision pending: propose **frontier-converged closeout** for the Qwen-Image 2.1 / M4 line (`qwen-image21-m4-mlx-affine-q4-mixed-bf16-t2i-dual-v1`, mflux + ApxInf dual engines). This target was never registered as a cell above; this note is the closure proposal, not a status flip. Basis: round-15 NOT-WORTH direction-convergence verdict (pre-registered criteria, runs/qwen-image21-round15-hires-3tier-validate-20261107 §5), round-18 frozen baseline_pin attribution (upstream step-cache is ~4/5 of the L0→L1 gain; our engine changes −2.6%~−7.0% relative to L1), and the round-20 wrap-up (runs/qwen-image21-final-summary-20261108/SUMMARY.md): final vs-L1 mflux −36.8%/−38.9%/−36.3% and ApxInf −46.3%/−45.0%/−43.5% (512²/1024×576/1024², generate), every in-direction candidate terminally disposed (KEEP items default-on with rollback switches; STOP ledger with evidence), and remaining levers all priced below protocol distinguishability or gated on owner quality/demand rulings. This proposes measured frontier closure only; it claims no absolute roofline, no external-engine parity, and no saturation beyond the declared workload. Cell (if registered) remains OPEN until the owner confirms.
