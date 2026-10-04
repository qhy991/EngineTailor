# Prospective timing amendment v2, 2026-10-04

Authority: OBJECTIVE.md lines66-68 explicitly require a new prospective protocol
when A/A disproves the planned one. The sole manager reviews this change before
any new calibration or source search. No active or archived TASK is edited.
The original ten-pair calibration remains failed and immutable. Target, corpus,
precision, quality thresholds, metric, warmup, synchronization, freshness, clock
budget and independent-confirmation requirement are unchanged.

Evidence: AA-V1-REVIEW.md and aa-v1-manager-audit.json. Old two-arm AB then BA
blocks always place B inside and A outside each resulting ABBA quartet; the same
source returns a spurious0.6534801245984% apparent gain and every such quartet
is below1. The source of that association is unknown. The replacement tests
counterbalanced interior/exterior placement, rather than assuming a linear
drift repair suffices. No numerical bias is subtracted from future results.

## Fixed new collection and decision

Collect exactly TEN four-arm quartets,40 complete arms. Quartets0,2,4,6,8 use
ABBA;1,3,5,7,9 use BAAB. Thus both source roles occupy exterior and interior
positions equally, and each individual quartet balances a linear time trend.
This is a changed prospective design, not an unchanged redraw. Every arm is a
new immutable exact-source process running the unchanged registered benchmark
with repeats1: one full sixteen-case unmeasured warm pass, then one measured
pass. The trusted main balanced collector owns the common Metal lock for the
entire set and cleans up bounded children/source checkouts. Never wrap it.

For quartet i compute R_i=sqrt(B_i1*B_i2/(A_i1*A_i2)), where each arm metric is
the equal-category geometric mean of the raw sixteen synchronized request
latencies. Compute each case's quartet ratio by the same geometric formula.
Ten quartet log-ratios are the independent statistical units; never treat40
arms or the640 individual case measurements as independent units. Geometric
overall ratio=exp(mean(log R_i)); median=median(R_i). Keep the same one-sided95%
Student bound with df9 critical1.833112933 and standard error sd(log R)/sqrt10.
The assumed approximately independent normal quartet log-ratios remain a
limitation. Report all40 timestamps/raw cases, ABBA and BAAB subgroup ratios,
chronological drift, preparation/warmup/peak and any observed anomalies.

A/A requires identical candidate selections at the same exact commit, both
bounds containing1, abs(median ratio-1)<=0.03, and every case median quartet
ratio<=1.03. If this single new set fails, preserve it and stop source search
under v2. No redraw, trimming, optional stopping, new bias correction or relaxed
calibration threshold is authorized. Further replanning needs distinct measured
mechanistic evidence, not a desire for a passing draw.

Gain admission requires geometric ratio<1 AND upper one-sided95% bound<1 AND
every case median quartet ratio<=1.03 in BOTH the worker set and a fresh
independent manager set on exactly the same committed source pair. Any positive
stable gain remains eligible ENABLE; >=5% is only the optional WIN label.
Unchanged failed candidates cannot be redrawn. Numerical overall/per-language
>=98%, corrupt control, all16 complete frozen-answer semantic reviews, smoke,
guard and exact source/evidence binding are mandatory and unchanged.

## Budget and review

The initial twenty arms took1481.036762s;40 arms are forecast about2962s
(49.4minutes), a planning estimate only. The new read-only calibration task
retains90minutes. Subsequent source tasks will pre-register one candidate when
90minutes cannot cover preparation, collection and quality evidence; independent
confirmation is separate manager work and consumes the original campaign clock.
Do not dispatch work that cannot finish before03:24:24Z source-search cutoff;
hard end04:54:24Z, final90minutes reserved. No deadline extension is made.

The new helper reuses original trusted pin/hash/raw metric validators, bounded
child execution and summary statistics; it changes placement and aggregates
each role's two observations per quartet before the existing decision. The
original helper, benchmark, judges, oracle and frozen corpus are unchanged.
CPU tests must exercise placement balance, drift cancellation, hidden role
bias rejection, all-case guard, missing sample rejection and immutable evidence
output behavior before dispatch. The helper and amendment are committed first.
