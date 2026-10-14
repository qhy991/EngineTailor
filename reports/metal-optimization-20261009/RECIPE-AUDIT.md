# Local Metal recipe custody and curation audit — 2026-10-09

The canonical catalogue contains **107 recipes, all tracked in Git**. The local
M4 archive scan found **74 tracked RESULT reports** and **3 recipe drafts in
canonical archived patches; all 3 already have tracked, indexed catalogue
files**. This audit found no missing draft in that bounded scan. It added three
recent transfer notes and corrected one stale delivery status, without creating
new recipes from ordinary failed measurements.

This is a custody and curation audit, not a fresh numerical gate or a claim that
all 107 mechanisms have been independently re-proved. The complete machine
inventory, source hashes, per-run worker dispositions, recipe links and review
depth are in [RECIPE-INVENTORY.json](RECIPE-INVENTORY.json).

At05:30UTC the manager added a limited native-arithmetic design transfer to
`mlx-padded-batch-retains-m1-projection-reduction` after independently auditing
the Qwen async-prefix ENABLE. Its INDEX hook changed in the same curation.
The implementation does not use padded batching or establish physical overlap.
Exact evidence is in campaign preparation/LAZY-PREFILL-TERMINAL-AUDIT.json.
No duplicate recipe was created; catalogue count remains107. At05:34UTC the
changed recipe hash466d6bb6 was reclassified against the admitted scheduling
direction, with implementation-transfer limits retained. Recipe browser check:
107 entries,1 changed,0 errors,0 warnings. Stage-close check remains required.

## Scope and exact counts

Runs were selected by an existing `TASK.md` mentioning Apple M4 / M4 / Metal
and an existing `RESULT.md`. The 74 matches are the local October Qwen3 and
MiniCPM work, including the initial `mac-qwen3-local` baseline. Older M1 evidence
and remote CUDA experiments were not requalified. Worker `recipe_outcomes`
record consultation or application; a `HELD` label alone is not proof of a
performance transfer.

| Check | Result |
|---|---:|
| Catalogue recipes / Git-tracked recipes | 107 / 107 |
| Recipes whose primary hardware field names Apple/Metal | 11 |
| Catalogue recipes directly citing one of these M4 runs | 20 |
| M4 RESULT reports / Git-tracked RESULT reports | 74 / 74 |
| Structured recipe-outcome references / distinct IDs | 157 / 38 |
| Unknown referenced recipe IDs | 0 |
| Recipe drafts in top-level archived patches / curated files | 3 / 3 |
| Broken explicit local Markdown links in those 20 linked recipes | 0 |
| Recent Astra/Perf recipe-disposition sections reviewed | 13 |
| New recipes / added transfer annotations / stale status repairs | 0 / 3 / 1 |

`python3 -m enginetailor.recipe_browser --check` after the edits returned:

```text
recipes=107 changed=4 errors=0 warnings=0
```

The browser's changed count covers recipe documents, not INDEX or this report.
No target source, archived task contract, frozen corpus or campaign state was
changed. No model or GPU command was run.

## Draft custody

| Archived draft | Catalogue disposition |
|---|---|
| [last-position head diff](../../runs/minicpm-prefill-last-position-head/diff.patch) | [minicpm-prefill-last-position-head](../../recipes/minicpm-prefill-last-position-head.md): curated conditional mechanism; independent admission and later delivery are recorded. |
| [packed residual diff](../../runs/minicpm-packed-residual-ownership/diff.patch) | [minicpm-packed-residual-ownership](../../recipes/minicpm-packed-residual-ownership.md): curated ownership mechanism; accepted gain, release constraints and DSpark transfer retained. |
| [runtime normalizer diff](../../runs/minicpm-prefill-runtime-normalizer/diff.patch) | [minicpm-prefill-runtime-normalizer](../../recipes/minicpm-prefill-runtime-normalizer.md): curated conditional numerical mechanism from a rejected performance candidate; failed source draws remain explicit. |

Three additional October Metal mechanisms were curated in the canonical
catalogue outside those worker recipe diffs: [padded M1 projection](../../recipes/mlx-padded-batch-retains-m1-projection-reduction.md),
[shapeless draft geometry](../../recipes/mlx-shapeless-draft-geometry-partition.md),
and [speculative attention arithmetic](../../recipes/speculative-attention-arithmetic-changes-cycle-count.md).
Each already has an INDEX entry and archive/review references. A failed candidate
can therefore remain useful without retaining its runtime as a live variant.

## Repairs made now

1. **Query-only MSL cast-parity transfer:** added the 2026-10-08 MiniCPM result to
   [cross-backend-norm-rope-cast-parity](../../recipes/cross-backend-norm-rope-cast-parity.md).
   OFF/T1/block quality stayed 430/433 with all 22 state edges and answer reviews.
   Worker40 ratio 1.001584014, upper95 1.004486708; independent40 ratio
   0.998293063, upper95 1.003965550. Both fail stable-gain admission. The note
   records preserved casts and correctness, not a performance win.
2. **Fixed-row FFN graph counterexample:** added the faithful 624-call,
   twenty-arm complete-proposal screen to
   [mlx-shapeless-draft-geometry-partition](../../recipes/mlx-shapeless-draft-geometry-partition.md).
   Ratio 0.999063560068, upper95 1.000457480097 fails nomination. The existing
   boundary lesson applies; no new timing cause or general graph ceiling was
   established.
3. **Full-cache eval-root counterexample:** added the complete consumer result to
   [native-fragment-reachability-gates-fuse](../../recipes/native-fragment-reachability-gates-fuse.md).
   Removing 11,844 logical view constructions was not proved to remove physical
   copies. All 5,680 invocations retained state, but ratio 1.006274516712,
   upper95 1.019664448618 and the exact-capacity guard reject nomination.
4. **Delivery status:** the padded-M1 recipe still said public qualification was
   pending. Its [exact delivery report](../../campaigns/minicpm5-m4-dspark-24h/FINAL-DELIVERY-REPORT.md)
   establishes target `df20140e26ea1ef0951747fa192a3891afa24845` as qualified on
   2026-10-07. The note now reflects that completed qualification while retaining
   default OFF, two slower ON cases and incomplete optimization coverage.

The report is linked from [recipes/INDEX.md](../../recipes/INDEX.md), so future
reviewers can reach the complete custody inventory without searching campaign
transcripts.

## Recent results that do not warrant another recipe

The following thirteen curation decisions retain the report and raw evidence;
none supplies a new isolated transferable mechanism requiring a separate file.
Consulting an existing recipe is not itself a new transfer event.

| Run(s) | Curation decision |
|---|---|
| `minicpm-perf-seed-preparation` | Frozen-corpus and actual-consumer preparation; no candidate mechanism. |
| `minicpm-perf-own-quality-calibration` | A/A failed the historical resource rule; no kernel mechanism tested. |
| `minicpm-perf-telemetry-v2-quality-profile-aa` | Same-source calibration/profile; no source gain. |
| `minicpm-perf-msl-query-norm-rope` | Timed-out candidate preserved; later exact-source qualification supplies the result. |
| `minicpm-astra-os2701-calibration` | Incomplete calibration, not a new source mechanism. |
| `minicpm-astra-os2701-calibration-v2` | Completed same-source calibration; no optimization candidate. |
| `minicpm-astra-msl-query-qualification` | Existing cast-parity transfer updated above; performance STOP retained. |
| `minicpm-astra-final-source-qualification` | Read-only unchanged-source qualification, no new gain or mechanism. |
| `minicpm-astra-tapped-consumer-dispatch-diagnostic` | Reachability/observer evidence, not isolated recoverable cost. |
| `minicpm-astra-drafter-ffn-graph` | Existing geometry/consumer warning updated above. |
| `minicpm-astra-target-eval-roots` | Incomplete old screen; preserve all partials, no pooling or timing conclusion. |
| `minicpm-astra-target-eval-roots-prepared` | Complete new screen rejects nomination; existing counterexample updated above. |
| `qwen-astra-baseline-profile` | Worker A/A passes but independent A/A excludes 1 and fails; complete-head diagnostic is inconclusive. No admitted gain or isolated cause. |

Each exact RESULT path and SHA256 is retained in the JSON inventory. All thirteen
are present in `EXPERIENCE.md`. Of all 74 runs, only the initial
`mac-qwen3-local` infrastructure/baseline report lacks a slug mention in that
ledger; its dedicated tracked report is present and claims no optimization WIN.
It is not an unarchived candidate or a lost recipe.

## Existing whole-catalogue scope review and continuing management

The earlier [MiniCPM scope audit](../../campaigns/minicpm5-m4-performance-12h-20261007/memory-review/RECIPE-SCOPE-EVIDENCE.md)
and [manager review](../../campaigns/minicpm5-m4-performance-12h-20261007/memory-review/ROOT-RECIPE-SCOPE-REVIEW.md)
record reading all 107 recipe bodies on 2026-10-07: 69 relevant, 34 narrowly
not applicable and four selected equivalents. That is historical source-bound
classification, not this audit claiming to re-read every body or permission to
close a new Qwen campaign. The recipe bytes changed by this audit require fresh
memory synchronization and source-specific review before reuse.

For each new terminal task, the manager should keep one explicit disposition:
new general mechanism → curate recipe and INDEX; independently re-tested existing
mechanism → append bounded transfer; ordinary result/incomplete measurement →
retain archive and ledger with the reason no recipe was created. Record negative
transfers as well as wins, preserve original acceptance thresholds, and update
qualification status only from an exact receipt. Recipe recommendations never
replace the current numerical gate, semantic review, calibration or paired gain
rule. Do not mark a whole method complete merely because a consulted recipe's
related task is terminal.

The audit verifies catalogue structure, draft custody and the stated recent
curation decisions. It does not re-read every historical answer pair, rerun
historical performance, validate every external tensor blob, or prove all 107
recipe claims. Those limits remain explicit in the inventory.

## 2026-10-09 04:34 UTC manager curation

Updated existing minicpm-prefill-last-position-head with the Qwen transfer
limitation after rejected source 0c27 and exact archive 2a24f82b. Prefix head
work was already lazy-dead; aggregate timing cannot override the fixed case cap.
No duplicate recipe added. New SHA256
55009626ba46171785c388ad09f341cb6ec777305f4bd32baccb7632e76bcee9
was synchronized and reassessed through classify-memory as relevant to the
tested single-pass direction. Inventory remains 107 recipes. CPU smoke and
recipe INDEX/schema validation passed; stage-close browser audit remains due.


## Stage01 bounded rejects — 2026-10-09 07:00UTC

The manager audited the KV allocation and fresh-prefix block archives after the
async-prefix ENABLE. Both retained complete answer/state evidence but failed
prospective native case guards; prefix also lost the aggregate. No isolated
physical cause of those losses was proved. Their full reports/diffs remain in
runs/qwen-extreme-kv-allocation-quantum and runs/qwen-extreme-prefill-compilation.
No new recipe or generalized ANTI was created. Existing arithmetic, consumer
reachability and state-ownership lessons remain scoped methods. The campaign
terminal audits bind the exact files and decisions; catalogue count remains107.
This is incremental curation, not the required final stage browser check.


2026-10-09 07:23UTC preparation curation: archive3067d6ff preserves a failed
one-form native screen, ratio1.016307707/four case failures. Existing exact-key
orchestration recipe did not transfer performance; table-memo lifetime and
ordered arithmetic remain inherited properties. Observer/CPU interference
prevents a physical slowdown explanation. No new recipe or general ANTI; retain
all reconstruction evidence and prohibit unchanged redraw. Manager audit is
campaign preparation/DECODE-PREPARATION-TERMINAL-AUDIT.json.

2026-10-09 08:12 UTC head curation: archive0011a94b preserves the complete fixed
TM8/BM4 screen. Candidate/compiler ratio1.005567067774 and nine state guards
against each reference fail despite exact full logits. No production candidate
or HTTP admission was reached. This supports existing complete-consumer and
arithmetic review methods; it does not isolate a new mapping/register/traffic
mechanism. No new recipe, generalized ANTI or INDEX entry. The exact rejected
source and full arrays remain reconstructable through the archive retention spec.

The pinned-venv recipe browser check returned `recipes=107 changed=0 errors=0
warnings=0`. INDEX SHA256 remains
5753bac496193e3ffbc7c22f84125d005b50b17922620f4671ce7fabc53376ea.
This is the pre-final-task closeout check; repeat only if recipe files change
before final reporting. Unresolved recipe associations remain incomplete.

## Final source and failed public delivery custody — 2026-10-09 09:42UTC

Final source archive790269fc is independently green. Coordinator audit rehashed
141 files and3,840 output occurrences; this unchanged-source qualification is an
outcome, not a new recipe. Public target356799762765 later failed cleanup after30
complete arms; all103 sealed artifacts and1,488 observed outputs remain in campaign
delivery-qualification with a bound failure audit. The conditional CPU cleanup
probe does not isolate the real model shutdown cause and creates no general ANTI.

Existing107 recipes and INDEX remain intact. This stage's bounded last-position
head and padded-M1 arithmetic transfers remain the curated reusable updates; the
public failure does not falsify the admitted async-prefill source-pair gain. A
post-measurement final browser check returned `recipes=107 changed=0 errors=0
warnings=0`. Recipe INDEX SHA256 remains
5753bac496193e3ffbc7c22f84125d005b50b17922620f4671ce7fabc53376ea.
No duplicate recipe or unsupported closure-transfer claim was added. Eight
directions and25 memory associations remain incomplete.


## Repaired qualified delivery — 2026-10-09 10:20:44UTC

Targetf09c886f passed exact public hardware qualification with full40/1,920 joins
and sixteen complete identified reviews. Old356799 failure remains preserved.
The existing padded-M1 recipe transfer and INDEX now record final Qwen delivery;
this remains a native-arithmetic design constraint, not padded batching, physical
overlap or new performance evidence. No additional recipe was created. The
repair diagnosis and CPU/hardware evidence stay in the campaign archive.
Source search has seven unresolved directions and24 unresolved associations.
The new recipe hash is synchronized and reclassified against the existing
independently admitted lazy-prefill direction; catalogue remains107.

Final check after that transfer update: `recipes=107 changed=1 errors=0 warnings=0`.
INDEX SHA256: `7ce607714ba1294967fccc832122fb55b5f026e76b6e876690a8d3390a5f9b2c`. Exact classification and source hash are
in campaign preparation/RECIPE-CLOSEOUT-CHECK.json.
