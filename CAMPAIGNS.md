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

2026-11-12 — **Clef-Flash m4a012 W1 (78.125% ANE share) on
`clef-flash9b-4bit-m4-text-b1-4k-v1`: the length direction is closed on this
host; cell status unchanged (OPEN), and this is not a closure proposal.** What
closed is a *direction* inside the OPEN cell — end-to-end token-length probing
of the ANE/GPU MLP split — not the cell and not the candidate. Issue #309 broke
the T-versus-domain confound the registered 8-case timing suite cannot separate
(every registered case above 511 tokens is `inventory`), by building a
length x domain grid of nested ladders from real in-repo requests and running
one full ABBA per stratum. Result: the gain is a **T effect**, measured at five
tile-aligned points — tiles 4/7/8/11/15 → **+3.31% / +3.17% / +4.80% /
+7.43% (3/5 blocks partial) / +13.06%**, each against its own A/A floor
(0.77 / 0.37 / 1.28 / 0.40 / 0.48%), 12 (band, domain) cells all positive, and
no case anywhere crossing the target's 3% per-case guard. Two readings are
**refuted by measurement, one of them mine**: the "step at T~1024" story
(the tiles=8 point's window is exactly 897-1024 and its cases measured
970-1018 — it sits astride 1024, yet crossing it moves only +1.63 pp of the
+9.89 pp between tiles 7 and 15), and the smooth cost-model family
`c0+c1*T` / `c0+c1*tiles` / both, fitted per arm to 48 per-case medians
(in-sample error up to 8.8x the band's own floor). The curve is **flat, then
steep, and still accelerating** (-0.045 / +1.630 / +0.874 / **+1.410** pp/tile);
nothing saturates in range. **Mechanism is NOT established** — `_TILE` = 128
(`m4a012.py:2567`, `:2817`) is the only length quantization in the engine
(full-path grep finds no T-keyed threshold or branch), but amortizing a fixed
per-prediction cost predicts a *decelerating* ~1/tiles curve while the
measurement accelerates. More end-to-end points cannot settle that, which is
why this direction stops here and issue #316 takes it up as an in-arm
ANE/GPU/overlap decomposition instead.

**#316 has since measured it, and the mechanism is now established** (not a
back-out). At T~480 the additive decomposition gives MLP **52.1%** of the
production wall — not the ~12% the ceiling back-out predicted, a **4.3x** miss
— of which the **blocking ANE leg is 67%** and the GPU leg (262.3 ms) was
already hidden inside `async_eval`. The 78.125% lever shortens the hidden leg
and lengthens the blocking one, which the candidate arm confirms line by line:
ANE leg 534.7 -> 612.5 ms (67% -> **84%** of MLP), GPU leg 262.3 -> 116.2 ms,
marginal cost **ANE 0.0286 ms/col < GPU 0.0537 ms/col**, net serialized work
**-68.3 ms** — but the overlap collapses by **38.6 ms** at the same time and the
production wall does not move. **So "the length direction is closed on this
host" stands, on a measured mechanism rather than on arithmetic: the lever adds
work at the synchronization point, which is why short context saturates.** The
cell status is still unchanged (OPEN) and this is still not a closure proposal.
Evidence: `runs/clef-decompose-20261112/RESULT.md`.
**No acceptance is claimed and no criterion was relaxed**: `protocol_contract`
`DATA_ROOT(m4)` is absent so `qualify` / `gate.faithful` / `controls` /
`bench.paired` are NOT RUN, and the 542-request / 2386-question semantic review
has never been run on this candidate — that second gap is **not** blocked by the
data root (the corpora are in-repo and hash-bound by `BINDINGS`) and is
outstanding work, not an external blocker. The shipped default stays
5632/1248 int8; 78.125% remains opt-in behind `CLEF_ANE_INT8=8352`, reviewable
as such in PR #301, with the **default flip pending the owner's gate decision
and the semantic review**. Evidence
`runs/clef-length-domain-abba-20261112/RESULT.md` (three bands),
`runs/clef-tile-probe-20261112/RESULT.md` (probe suite, pre-registered forecast,
both probe rounds), `runs/clef-length-domain-suite-20261111/RESULT.md` (grid
build), receipts under `devlocal/clef-length-domain-suite/results/` in the five
per-stratum directories (band-0511, band-0512, band-1024, probe-tile08,
probe-tile11), and the EXPERIENCE entries of 2026-11-11 and 2026-11-12.
