# dlite decode P0 — RESULT

```yaml
round: dlite-decode-p0-20261113
kind: archive-only probe (no engine source touched, no candidate produced)
meta: runs/dlite-decode-p0-20261113/META.md  (commit e3af4589, device_runs: 0)
device_runs_after_meta: 1 sweep (150 windows planned, 148 valid, 2 VOID)
                        + 2 divergence probes + 2 body-quant probes
verdict:
  criterion_1_K_sweep:    FAIL  (both K!=7 arms; shipped K=7 retained)
  criterion_2a_body_quant: FAIL (both w8g64 and w4g32, vs threshold 0.98)
  criterion_2b:           NOT REACHED (2a is its precondition)
  criterion_3_head_cost:  MEASURED (no threshold; was 未知 before this round)
direction_verdict:
  round_cost_axis: PARK. Headroom above the bandwidth floor is 8.8-13.7% of the
                   round wall = 3.3-5.2% e2e, only at the pure-bandwidth floor.
                   A4's bar is 5% e2e. Every lever this round tested lives here.
  acceptance_axis: ELIGIBLE, UNTESTED. The byte floor bounds ms/ROUND; it does
                   not bound ms/accepted-token, which is ms/round / tokens/round.
                   Measured tokens/round is 3.464 of a possible 8, and 29.6% of
                   rounds accept nothing. Nothing in this round constrains it.
```

---

## 0. What the round was asked to do, and what the dispatch got wrong

The dispatch opened decode on three premises. Two were already corrected in META §0
before any measurement; this round's data corrects a third and a fourth, all of the
same shape — **a single case's number quoted as the suite's**.

| dispatch said | measured here | where the dispatch number comes from |
|---|---|---|
| decode ≈ 29.1% of e2e | **37.94%** weighted | agent-4096 alone |
| 4.6 accepted token/round | **3.464** suite-weighted | agent-4096 (4.56) |
| 140.3 ms/round | **120.1 ms/round** suite median | agent-4096 (125.8) |
| "decode 完全没碰过" | six prior campaign runs, two already `default_on` | — |
| draft head bf16 → int8 | head is already **w4g32**; int8 would read *more* | — |

The first and fourth were recorded in META §0. The second and third are new.
agent-4096 is the single heaviest case (w=0.150) and the *fastest*-accepting one,
so every quantity read off it flatters decode. **This is the round's most portable
lesson and it is not about decode at all: a headroom citation taken from one case
is not a headroom citation.**

---

## 1. Criterion ① — proposal-count sweep K ∈ {3,5,7}: FAIL

### 1.1 The numbers

Registered timing suite, 10 cases × 3 arms × 5 reps, arms interleaved inside one
process per (case, rep) with the arm order rotated per rep. 148 valid windows.

| case | T | w | K=3 ms/tok | K=5 | K=7 (shipped) |
|---|---:|---:|---:|---:|---:|
| code-zh-fix | 78 | .075 | 46.68 | **34.74** | 35.32 |
| tool-en-route | 85 | .075 | **29.59** | 30.56 | 32.50 |
| code-en-test | 89 | .075 | 34.26 | 28.48 | **25.99** |
| retrieve-en-summary | 133 | .100 | 38.50 | 36.42 | **35.85** |
| history-zh-plan | 172 | .100 | 63.15 | **60.05** | 61.10 |
| tool-zh-search | 407 | .075 | **56.44** | 58.43 | 63.27 |
| documents-2048 | 2048 | .100 | 48.38 | **44.25** | 44.67 |
| agent-4096 | 4096 | .150 | 35.12 | 29.57 | **27.62** |
| agent-8192 | 8192 | .150 | 35.95 | 29.39 | **27.88** |
| documents-8192 | 8192 | .100 | 51.38 | 49.24 | **48.96** |

**Weighted ms/accepted-token** (median over paired reps):

| arm | value | Δ vs shipped K=7 | paired bootstrap 95% CI (B=20000) | verdict vs −13.18% |
|---|---:|---:|---|---|
| K=3 | 43.325 | **+10.69%** | [+10.08%, +12.30%] | **FAIL** |
| K=5 | 39.257 | **+0.30%** | [−0.80%, +2.23%] | **FAIL** |
| K=7 | 39.140 | — | — | retained |

### 1.2 K=5 is *not* slower — it is indistinguishable

The three arms were measured interleaved inside one process, so the comparison is
paired; the bootstrap resamples rep labels **jointly across K** to keep that pairing
(a VOID drops that rep for the whole case, so documents-8192 contributes 3/5).

K=5's 95% CI **straddles zero**. The honest statement is "no measurable difference
from the shipped K=7", not "slower". K=3's CI lies entirely above +10%, so that arm
*is* slower. Neither comes within sight of the −13.18% the criterion required —
even K=5's lower bound is −0.80%.

A/A floor on the weighted statistic itself (same configuration, fresh processes):
K=7 4.02%, K=5 3.25%, K=3 2.43% spread. Per-cell spread: median 6.30%, max 8.69%.

### 1.3 "Shipped K is optimal overall" ≠ "shipped K is optimal per case"

Per-case best K is 7 in only **5/10** cases. K=3 wins tool-en-route and
tool-zh-search; K=5 wins code-zh-fix, history-zh-plan and documents-2048. The
shipped value wins the *weighted* statistic because agent-4096 and agent-8192
(w=0.150 each, the two highest-accepting cases at 4.56 and 4.63 tok/round) prefer
it strongly. These two facts are reported separately and must stay separate.

### 1.4 The premise ① was dispatched on no longer holds

See §3. K is not a free "same output, different speed" knob.

---

## 2. Criterion ② — draft-body quantisation: FAIL, and capped below A4 regardless

### 2.1 Quality (②a, threshold ≥0.98, ≥5 cases × ≥25 rounds)

Teacher-forced on a **shared bf16 trajectory**: both drafters are asked for proposals
at the *same* anchors and pivots, so the disagreement measured is the quantisation's,
not two streams drifting apart. The already-w4g32 sequential head is untouched.

Conforming sample — 5 cases × 25 rounds = 875 proposal slots, `swapout_delta: 0`:

| mode | body bytes | pooled agreement | verdict |
|---|---:|---:|---|
| w8g64 | 969.93 → 515.28 MB (0.531) | **0.9714** (850/875) | **FAIL** |
| w4g32 | 969.93 → 303.10 MB (0.313) | **0.8731** (764/875) | **FAIL** |

Per case (w8g64 / w4g32): history-zh-plan 0.9371 / 0.7943 · agent-4096 0.9886 /
0.8629 · agent-8192 1.0000 / 0.9829 · documents-2048 0.9657 / 0.8857 ·
documents-8192 0.9657 / 0.8400.

**Stated against the sample, not against the hope**: w8g64's naive binomial 95% CI
is [0.960, 0.983], whose upper end is above 0.98, and the per-case spread
(0.937–1.000 over 5 cases) is wider still. **The sample does not separate w8g64 from
0.98.** The pre-registered rule compares the point estimate to the threshold, so the
verdict is FAIL — but the uncertainty is recorded here rather than resolved by
rounding in either direction. §2.3 is why resolving it would not change anything.

Failure *shape* differs between the modes and matters more than the pooled number:

- **w8g64 breaks all-or-nothing.** 114 of 125 rounds are perfectly clean; per-position
  agreement is nearly flat (0.992/0.984/0.976/0.984/0.984/0.944/0.936), i.e. when a
  round breaks the whole proposal goes, not its tail.
- **w4g32 decays by position**: 0.968 → 0.784, with only 86/125 clean rounds.

### 2.2 First (non-conforming) run, and why it is reported anyway

The first ②a run used a case list in which `code-zh-fix` and `tool-en-route` EOS at
5–6 rounds, giving 78 rounds / 546 slots: 5 cases but **not** ≥25 rounds each. It is
reported because it is a device run that happened after the META was pushed, not
because it carries the verdict: w8g64 0.9414 (514/546), w4g32 0.7949 (434/546).
The criterion was re-run on five cases that can actually reach 25 rounds. **The
threshold was not touched.**

That first run also recorded `swapout_delta: 47224` on its w4g32 arm, caused by the
probe holding two quantised copies of the body at once. Agreement is not a timed
quantity, so the numbers are not corrupted by paging — **but had any timing been
claimed from that arm, the VOID rule would have taken the whole window.** The probe
now frees the previous mode before building the next (`body_quant.py`, with the
reason in the code); the conforming run shows `swapout_delta: 0` on both arms.

### 2.3 ② could not have cleared A4 even at agreement 1.000

The draft body is 969.93 MB of the round's 9747.97 MB = **9.95% of round bytes**.

| mode | bytes saved | share of round bytes | e2e at decode 37.94% |
|---|---:|---:|---:|
| w8g64 | 454.66 MB | 4.66% | **1.77%** |
| w4g32 | 666.83 MB | 6.84% | **2.60%** |

Both are below A4's 5% e2e **before quality is considered at all**. The lever is not
badly implemented; the target is too small. ②b was therefore never reachable.

**Correction to META §1/§3.2**: META computed the w8 body at 485.08 MB saved (4.98%
of round) by halving bf16. The measured quantised footprint including scales and
biases is 0.53125, not 0.5 — 68 bytes per group of 64 weights instead of 64 — so the
saving is **454.66 MB = 4.66%**. w4g32's 666.99 MB → 666.83 MB (6.84%) is unchanged
to the stated precision.

---

## 3. The structural finding: K is a numerically different engine

### 3.1 What was observed

`k_suite` flagged the K arms' token streams as not identical for exactly **2 of 10
cases** — `documents-2048` and `documents-8192`. The other 8 are token-identical
across K. The discriminating case is **agent-8192**: the longest context in the suite
(8192 tokens) yet identical across arms, because it EOSes at 126 tokens / 27 rounds.

**Divergence tracks ROUND COUNT, not context length.** The two divergent cases are
precisely the two that run to the 256-token budget cap (93–109 rounds).

Those two cases carry 0.200 of suite weight but **54.1% of weighted decode time**
(2.3877 s of 4.4157 s, measured in this round's sweep; META's pre-registration
arithmetic gave 2.4139 s of 4.4592 s from P0's numbers — same 54.1%).
"Runs to budget" is simultaneously why they weigh so much and
why they diverge, so this is structural, not coincidence.

### 3.2 Mechanism — direct evidence on one case, indirect on the other

Both cases pass the determinism control: **the same K run twice is token-identical**
(`same_K_deterministic: true`), so the divergence is caused by K and not by
nondeterminism in the engine.

| | documents-2048 | documents-8192 |
|---|---|---|
| first differing token | #45 | #161 |
| its position in the round | **bonus row** (start 41, acc 4) | **props[0]** (start 161, acc 6) |
| top1 / top2 at that row | **21.625 / 21.625 → margin 0.0** | n/a — see below |
| margin min / p05 / median | 0.0 / 0.125 / 1.625 | 0.0 / 0.125 / 1.375 |
| rounds with margin < 0.5 | 17 / 93 | 21 / 97 |

On **documents-2048** the evidence is direct: the first differing token is published
by the bonus row, and that row's top-1 and top-2 logits are **exactly equal in BF16**
(21.625 both). Changing K changes the verify forward's row count (K+1), which changes
GEMM tiling and reduction order, which changes which of two tied values argmax
returns. This is not a precision loss — **it is the tie-break rule changing with K**.

On **documents-8192 the probe's margin field does not bear on the divergence.**
`diverge.py` records the margin only at `logits[acc]`, the published bonus row; here
the first differing token is an accepted *draft* token, so the recorded 6.875 belongs
to a different token (#167) in the same round. The channel by which that case
diverges — draft proposals differing because the arms' rollback histories differ —
is **not measured by this round and is recorded as 未知.** What the case does supply
is the distribution: 21 of 97 rounds sit below margin 0.5, and `p05 = 0.125` is
exactly one BF16 ULP at that magnitude.

### 3.3 What it does to ①

S0 criterion ③ had already measured this mechanism's scale on this target
(agent-8192, top1/top2 margin 0.25 **smaller** than max|Δ| 0.3125–0.4375) and
recorded that agent-8192's argmax happened not to flip. On longer generations it
does flip, and in the hardest possible way: margin zero.

So ①'s framing must be restated. **A K change is not a speed knob over a fixed
output; it is a numerically different engine on any generation long enough to hit a
tie.** An engine like that can only be judged by the registered gate, which an
archive-only probe does not run and does not claim. ①'s *verdict* is unaffected —
both arms FAIL on speed alone, by margins far outside the noise floor — but no future
round may cite ① as "K is free to change".

---

## 4. Criterion ③ — section split and byte-explained share at the shipped tip

META §3.3 recorded that the only citable head cost (12.6–12.8 ms, `dlite-verify-split`,
archived 2026-10-30T18:24Z) predates `dlite-head-quant` (10-31T00:01Z), so the per-step
head cost **at the shipped w4g32 tip had never been measured**. It is measured now.

Suite-median round at shipped K=7:

| section | ms/round | % of round | byte floor @ 89–94 GB/s | byte-explained | residual |
|---|---:|---:|---|---|---|
| draft (body + head) | 17.365 | 14.5% | 14.22–15.02 ms | 81.9–86.5% | 2.35–3.15 ms |
| target verify | 101.794 | 84.7% | 89.48–94.51 ms | 87.9–92.8% | 7.28–12.31 ms |
| state select | 0.965 | 0.8% | — | — | — |
| **round** | **120.124** | 100% | **103.70–109.53 ms** | **86.3–91.2%** | — |

→ **recoverable above the pure-bandwidth floor: 8.8–13.7% of the round wall.**

Unexplained and recorded as 未知: the draft section costs **17.1–17.4 ms on eight
cases but 20.6–21.0 ms on agent-4096 and agent-8192**. The draft's own work does not
depend on context length (it attends over a block of 8), so this is either timer
attribution across the round boundary or something real. This round does not know
which and does not guess.

---

## 5. The direction's ceiling, and why the dispatch's ≥10% gate passed on a number that shrank

META §1.3 put the recoverable fraction at ≤22–26% by comparing the 9.7480 GB/round
byte floor against **P0's 140.3 ms/round — agent-4096's value**. The suite-median
round is **120.12 ms**. Against the suite the recoverable fraction is **8.8–13.7%**.

Translated to e2e at the measured decode share of 37.94%:

> **3.3% – 5.2% e2e, and only if an implementation reached the pure-bandwidth floor.**

### 5.1 What this ceiling does and does not bound

**It bounds ms/round. It does not bound ms/accepted-token**, which is
`ms/round ÷ tokens/round`. The byte floor is a statement about how fast one round's
weight traffic can possibly move; it says nothing about how many tokens that round
yields. The decode direction therefore has two axes, and this round tested only one:

| axis | lever class | bounded by §5's ceiling? |
|---|---|---|
| **round cost** | K, draft quantisation, scheduling, kernel work | **yes** — 3.3–5.2% e2e |
| **acceptance** | better drafter, tree/multi-candidate speculation, draft retraining | **no** |

Every lever ① and ② tested is on the round-cost axis. ② in particular made the draft
*cheaper*, never *better* — and a cheaper draft that proposes worse is a loss on both
axes at once, which is exactly what §2.1 measured.

### 5.2 Round-cost axis: PARK

A4's bar is 5% e2e. With every byte of weight traffic perfectly scheduled and every
non-bandwidth residual removed, this axis lands on the bar rather than above it:

| lever | ceiling (e2e) | status |
|---|---|---|
| proposal count K | — | FAIL measured; also a numerics change (§3) |
| draft body w8g64 | 1.77% | FAIL on quality; capped below A4 regardless |
| draft body w4g32 | 2.60% | FAIL on quality; capped below A4 regardless |
| draft head | — | already w4g32 (`dlite-head-quant` WIN) |
| target verify | — | out of scope: 86.3% of round bytes, needs 542-case qualify |

Note the asymmetry worth carrying forward: this ceiling is the *loosest* possible
reading, because the byte count covers weights only — not KV traffic, which grows
verify by +0.9–1.1 ms/round with context length (META §1.3). The true floor is higher
and the true headroom therefore smaller than 8.8–13.7%.

The addressable quantity on this axis is a fixed amount, not a fraction: the residual
above the byte floor is **10.59–16.42 ms/round** (120.124 − 103.70…109.53), of which
verify holds 7.28–12.31 ms. **This round did not profile what that residual is.**

### 5.3 Acceptance axis: untested, and it is where the room is

Measured at the shipped tip: **3.464 accepted token/round out of a possible 8**, and
**29.6% of rounds accept nothing at all** (§9) — those rounds pay the full 7-row
verify to publish one bonus token. Raising tokens/round does not have to make a round
any cheaper to pay off; it divides the same round cost over more tokens.

Nothing measured in this round constrains that axis. It is recorded as **ELIGIBLE and
untested**, not as parked, and a future round must not cite §5.2's ceiling against it.
What this round does hand such a round is the thing it would need to size itself: the
`a_r` distribution (§9), which META §5 listed as 未知 and P0 never recorded.

**Recommendation: PARK the round-cost axis** with the ceiling recorded so a later
round does not re-derive it; **leave the acceptance axis open**. A lever on target
verify would also reopen the round-cost axis, but that is a different scale of work
than a P0 probe.

---

## 6. Reconciliation against META §5's predictions

| # | META §5 predicted | outcome |
|---|---|---|
| 1 | K=3 worse than K=7; falsified if K=3's head section saved >18.5 ms/round | **CORRECT.** K=3 is +10.69% [CI +10.08, +12.30]. The whole draft section is 17.365 ms, so the falsifier was unreachable by construction. |
| 2 | ① FAILs overall, shipped 7 retained | **CORRECT**, though K=5 lands at "indistinguishable", not "worse" — a finer outcome than the prediction's resolution. |
| 3 | per-step head cost at the w4g32 tip = **未知** | now measured: draft section 17.365 ms/round, 14.5% of round (§4). Writing 未知 was right: the two citable numbers (12.6–12.8 ms BF16; head-quant's own 0.79 ms/GEMV) would both have been wrong here. |
| 4 | body w8 proposal agreement = **未知**, no interval | now measured: **0.9714**. Had an interval been guessed from the head's 1.0000, it would have been wrong in the direction that matters. |
| 5 | acceptance change under body quantisation = **未知** (②b's reason to exist) | still 未知: ②a FAILed, so ②b was never run. Recorded as not-measured, not as zero. |

The 未知 discipline held on all three places it was used. Where META did commit to a
number — the §1.3 ceiling — it was the single-case citation that moved (§5).

---

## 7. Defects found in this round's own instruments

Recorded because the method's value depends on these being reported, not filtered.

1. **META §3.1's derived-acceptance shortcut is not exact.** META asserted that if
   round *r* of K=7 accepts `a_r`, any K′≤7 accepts exactly `min(a_r, K′)` in that
   round, and made disagreement a VOID trigger. **Found by reading `engine.py:299-345`
   before any device run** (recorded in `devlocal/k_probe.py`): it is exact only for
   round 0, because from round 1 the arms stand at different stream positions, so the
   later rounds of a K′<7 arm are rounds the K=7 record never contained. §3's
   divergence finding is the same fact observed from the other side.

   Measured size of the error (`devlocal/derived_check.py`), derived vs the real arm:

   | arm | median abs err | max abs err | signed median |
   |---|---:|---:|---:|
   | K=5 | 0.69% | 2.09% | +0.00% |
   | K=3 | 3.19% | 13.27% | +2.08% |

   K=5 is near-exact (5 of 10 cases agree to the digit — those are cases where no
   round accepted more than 5, so `min(a_r,5) = a_r`, combined with identical
   streams). K=3's worst case is code-zh-fix, which has only 5 rounds.

   **The verdict never rested on the shortcut**: META also required real arms, and ①
   is judged entirely on them. A VOID clause whose premise is false cannot void arms
   that were measured directly. The thresholds were not changed.

2. **`noise.py` read a field that is always 0.** The `rep` index lives only in the
   receipt directory name; the `rep` field inside every row is 0, so the per-rep
   weighted statistic collapsed to a single value and printed nothing usable.
   `noise2.py` parses the rep from the path. **`judge_k.py` never reads `rep`, so ①'s
   verdict is unaffected.**

3. **`diverge.py` records the top-1/top-2 margin only on the published bonus row**,
   which is the divergent token for documents-2048 but not for documents-8192 (§3.2).
   Stated as a limit on that case's evidence rather than papered over.

4. **A cache belonging to another lane was deleted while clearing disk** for this
   round (`~/Library/Caches/apxinf-latency-worker-lut6`, in use by PID 22631,
   `ane-weave / E10-m4-lut6`). Regenerable Core ML bundle cache, but `lsof` was not
   run first. An add-only note was filed in that lane's receipts directory
   (`.../receipts/E10-m4-lut6/EXTERNAL-NOTE-20261113-cache-deletion.md`) recording the
   deletion, the missing check, and the evidence that their run showed no measurable
   impact. An earlier claim here that their `p-t1024` might need voiding was
   **retracted** — their ledger cache is a different path (`/private/tmp/e10m4-cache/`)
   and was untouched.

---

## 8. Measurement hygiene

- **VOID rule applied, never relaxed.** 2 of 150 planned windows dropped, both on
  `documents-8192` (the heaviest case), in different reps and on *different arms*
  (rep3 K=7, `swapout_delta: 508`; rep4 K=3, `swapout_delta: 3156`) — no systematic
  bias toward any arm. They sit in `dropped[]` and were never merged into `rows[]`.
  Across all 148 valid windows `swapout_delta` is **0**, max peak 10.80 GB.
- **No engine source changed.** K truncation and the quantised `lin()` live entirely
  in `devlocal/`; `enginetailor/` is byte-identical to the base commit.
- **Registered suite, criteria and oracle untouched.**
- **Every run took both Metal locks** (`/tmp/enginetailor-metal.lock` and
  `~/.cache/enginetailor/metal-measure.lock`) via `orchestrate/lock_run.py`.
- **K=7 identity proven, not assumed** (`devlocal/identity.py`): on 4 cases the probe's
  K=7 arm is token-identical to the shipped `engine.generate()` with identical round
  counts, `first_divergence: null`. K=3 reproduces the same stream in more rounds on
  those cases.
- **K=9 was not run**: `block_size=8` is in the draft checkpoint config and
  `contract.py:37 BLOCK = 8` is pinned to `DRAFT_REVISION`'s sha256 (META §2.1).
- **Pre-registration is verifiable**: META was committed with `device_runs: 0` and the
  branch `task/dlite-decode-p0-20261113` pushed **before the first device run**, so
  the ordering is checkable in refs rather than in a squashed merge.

## 9. Receipts

All under `devlocal/out/` in the worktree (gitignored; archived out-of-repo with this
round's bundle):

| what | path |
|---|---|
| K sweep, 150 windows | `k-<case>-rep<0..4>/receipt.json` |
| ① / ③ judge | `judge_k.json` (`devlocal/judge_k.py`) |
| A/A floor + paired bootstrap | `devlocal/noise2.py` (stdout) |
| derived-shortcut check + `a_r` histogram | `devlocal/derived_check.py` (stdout) |
| divergence, 2 cases | `diverge-qwen35_4b-documents-{2048,8192}/receipt.json` |
| ②a non-conforming first run | `body-quant/receipt.json` |
| ②a conforming run | `body-quant-long/receipt.json` |
| K=7 identity vs shipped engine | `identity/receipt.json` |

New fact recorded for later rounds — the `a_r` acceptance distribution at the shipped
K=7, which META §5 listed as 未知 (P0 kept only the pooled 96/189, 98/189). Pooled over
1598 rounds in 49 windows:

| a_r | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| share | **29.6%** | 19.4% | 17.6% | 10.0% | 7.4% | 6.4% | 3.9% | **5.5%** |

Nearly **three rounds in ten accept no draft token at all** and pay the full 7-row
verify for one bonus token; only 5.5% accept the whole proposal. (Rounds-pooled, so
the two budget-capped cases dominate; the suite-*weighted* tokens/round is 3.464.)
