---
slug: m4-standalone-confirmation-packaging
verdict: ENABLE
gate: PASS
default_on: true
win_bar_met: false
strategic_merge: true
regressions: none
metric_name: synchronized_decode_ms_per_token
metric_before: 16.55978362997682
metric_after: 16.55832349217779
metric_direction: lower
sla_target:
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_m4
precision: bf16
fp8_baseline_attr:
recipe_outcomes: none
direction_id: m4-standalone-confirmation-candidate
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact 28-file closure passed quality and both fixed20 aggregate latency criteria; packaging ENABLE only.
direction_evidence: RESULT.md,runs/m4-standalone-confirmation-packaging/closure.json,runs/m4-standalone-confirmation-packaging/paired-confidence/report.json,runs/m4-standalone-confirmation-packaging/independent-confidence/report.json,runs/m4-standalone-confirmation-packaging/semantic/review.json
direction_reopen_trigger:
summary: Packaging ENABLE at 28 files and 175011-byte conservative bound; both fresh20 confidence sets pass; no inference speedup claim.
---

# Packaging ENABLE

The exact registered extraction qualifies as strategic packaging ENABLE. Gate
and control pass, all sixteen complete frozen outputs are unchanged, and BOTH
independent fixed20 sets satisfy their prospective aggregate latency criteria.
The integration value is a self-contained selected M4 engine whose public
delivery entry can carry the protected inference, gate and benchmark closure
without the historical variant registry or rejected research modules. The
fusion selection remains the default with public as its required comparison /
rollback selection; inherited VERDICT docstrings explain both selections and
the supported compiled-block/fallback rules. This is not an inference-speedup
WIN. The old packaging task remains STOP and its evidence is not reused as a draw.


## Decision protocol and quality evidence

The compiled v2 contract has no legacy warnings or unknown fields. The worker is
on `task/m4-standalone-confirmation-packaging`, dispatched from
`13bb09c4d175954c275c0a768844453d2fc9f11c`. The sole candidate is
`498da8ea731192d9715a28065f15bc2b8954c7ac`; its three owned source/test files are
byte-identical to the registered rejected input
`ab8021d684254ce7db0aa8a77fccce432ebe5d3f`. This is a new prospective study. The
old task and its failed independent draw remain STOP, and none of its samples
count here.

MEMORY: read recipes/INDEX.md and the M4 entries in EXPERIENCE.md. Consulted
`closure-inventory-reachability-probe` to reuse the authoritative closure rather
than invent an inventory, and `compile-fusion-of-parity-mandated-seams` to retain
the accepted ordered norm/RoPE and explicit-state decoder block. Closure reuse
held; CUDA maps/profilers in that recipe are not applicable to this Metal task.
The accepted compile boundary is preserved and passes the same numerical count.
No rejected residual, projection, QK, consumer or whole-step optimization is
retried. The compiled task declares `recipe_ids: none`; these are additional
consultations, not a contract amendment. No new recipe/source direction is
authorized or needed.

EVIDENCE: read skills/enginetailor-profiling/SKILL.md. This is deployment-footprint
work, with no coding of a speedup or new kernel search. Its measured bottleneck
is the historical MLX registry/research source closure: the old delivery has 41
files and 384711 Git blob bytes. The protected closure audit of the frozen new
candidate reports 28 files, 109475 source bytes and a 65536-byte allowance for all
six generated files, giving a conservative 175011-byte bound. All 18 included
Python modules are reachable, with no forbidden research/CUDA/registry imports.
No new GPU-busy share, kernel ranking, roofline or speedup is claimed. CUDA-only
Qwen3 profiling and the CUDA vendor probe were not run on this MLX target.

HYPOTHESIS: the exact registered extraction reduces the deployment closure to
<=32 files and <=300000 bytes, preserves numerical/control and all complete
frozen outputs, and satisfies BOTH fresh fixed20 sets' median B/A<=1.01 and
one-sided95% upper geometric-mean ratio<=1.02. Failure of any mandatory criterion
means STOP, without redraw or another candidate.

TRY: immutable shared venv /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv;
Python3.14.3, MLX0.31.2, mlx-lm0.31.3, torch2.12.1, tokenizers0.22.2; Apple M4,
applegpu_g16g, 17179869184 memory bytes, macOS27.0 arm64. No dependency was
installed or changed. Dispatch-owned CUDA_VISIBLE_DEVICES remained 0. Every
device command used the declared Metal lock; the collector owns its lock and
runs directly. BF16 checkpoint revision c1899de289a04d12100db370d81485cdf75e47ca,
manifest1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f,
snapshot weight census311 BF16 tensors/751632384 elements, loaded310 BF16
parameter leaves. Frozen source before source-bound candidate measurements;
only engine.py, kernels.py and tests/test_m4_engine.py committed. Gate, benchmark,
oracle, collector and acceptance policy are unchanged.

Initial smoke PASS before edits; candidate smoke PASS after the one exact patch;
34 extraction/lifecycle/import-isolation tests PASS; source guard PASS. The
gate and benchmark run at B1/P512/O128/ctx2048, greedy no-thinking, with two
warmups, five samples and 127 synchronized timed decode calls per sample.

| Measurement | Dispatch base | Candidate |
|---|---:|---:|
| Teacher-forced total | 220/222 | 220/222 |
| Chinese agreement | 108/109 | 108/109 |
| English agreement | 112/113 | 112/113 |
| Gate timing median ms/token | 16.63008366145861 | 16.72283529925461 |
| Exact benchmark median ms/token | 16.694923558943415 | 16.693633196849788 |
| Gate peak MLX bytes | 1798520964 | 1798520964 |
| Benchmark peak MLX bytes | 1798520612 | 1798520612 |

Gate raw samples: baseline [16.49338320469645,16.727600393791164,
18.529916669133918,16.40659088189127,16.63008366145861]; candidate
[16.72283529925461,16.374770669251916,16.67215715746366,16.832082023602126,
16.786772637686685]. Exact benchmark samples: baseline [16.694923558943415,
16.988003936983045,16.76104166137062,16.67090255916522,16.662090551108122];
candidate [16.50537073215301,16.555264763814566,16.81253181882276,
16.693633196849788,16.90998326782614]. These unpaired diagnostic medians do not
decide statistical acceptance. Negative control convicted0/222 matches
(0/109 Chinese,0/113 English), printing CONTROL PASS.

Semantic collector used the trusted main absolute script, runtime mlx-m4,
original source7713698bbaa160353a7a47e6daec5d288ec0ad59/public and the canonical
experiment-owned frozen reference. It collected only this candidate/fusion.
Canonical semantic/receipt.json is completed, original.json has unchanged hash
3ff8664e76f8ab6faa838a5bb99047a53fb764d8c05f6c09995495627c8d40ff, and all16
complete text/token/EOS records are identical. Reviewer: Codex gpt-6.1-sol
worker m4-standalone-confirmation-packaging, reading every complete pair, its
rubric/material, all claims, omissions and finish/readability metadata.
SEMANTIC REVIEW ACCEPTED validates the bound evidence and structured review.

The original errors are explicitly retained: Chinese house says "魔法部";
Chinese platform omits the platform and says "伦敦站"; Chinese Voldemort says
"Albus Dumbledore"; Chinese false-premise accepts Slytherin; Chinese reasoning
assigns Ron to Slytherin. English platform says "London Eye, platform 1";
English Voldemort says "Harry James Potter"; English false-premise accepts and
repeats Slytherin; English unknown-context says "Harry and Ron both ate
breakfast" without answering or acknowledging missing menus. Both sides contain
exactly these errors/omissions. The remaining complete school, house-en,
retrieval, reasoning-en and unknown-context-zh answers preserve their supported
claims. No new claim, contradiction, omission, refusal, unreadability or damaging
truncation was introduced. Every case's assessment and full excerpts are saved
in semantic/review.json alongside full pairs.json/pairs.md and source/corpus
hashes. This review establishes parity, not factual correctness of the model.


## Both prospective confidence sets

Each set has exactly20 alternating AB/BA blocks, 40 benchmark arms and
200 raw samples. Neither set is pooled with the other or with old draws.
No redraw, exclusion, optional stopping, extra set or source mutation occurred.

| Statistic | Worker set | Independent parent set |
|---|---:|---:|
| Median B/A (limit1.01) | 0.9986147360895121 | 1.0031497232223625 |
| Geometric mean B/A | 0.9967294874242955 | 1.0036276264723614 |
| Mean log(B/A) | -0.0032758723913787853 | 0.00362106250507451 |
| Sample SD log(B/A) | 0.010863903029966074 | 0.011011921201161536 |
| One-sided95% upper mean log ratio | 0.0009246106393976132 | 0.007878776147596809 |
| One-sided95% upper geometric mean (limit1.02) | 1.0009250382235877 | 1.0079098953778511 |
| Maximum observed ratio (diagnostic only) | 1.0086181500638711 | 1.0249468589309998 |
| Median baseline arm ms/token | 16.55978362997682 | 16.463559708584604 |
| Median candidate arm ms/token | 16.55832349217779 | 16.54769898028806 |

Worker one-sided95% ratio interval: (0,1.0009250382235877].
Independent one-sided95% ratio interval: (0,1.0079098953778511].
The prescribed Student-t bound uses df19 and t=1.729132811521367 and
assumes independent approximately normal block log-ratios. It makes no
individual-pair maximum or tail-latency guarantee. The independent maximum
1.0249468589309998 is retained, not deleted or reinterpreted as a failed
maximum-pair criterion; this study prospectively has no such criterion.

| Block | Order | Worker A ms/token | Worker B ms/token | Worker B/A | Independent A ms/token | Independent B ms/token | Independent B/A |
|---:|---|---:|---:|---:|---:|---:|---:|
| 1 | AB | 16.7857913385644 | 16.87303182690067 | 1.0051972818306063 | 16.484136480515396 | 16.455499999826465 | 0.9982627855136494 |
| 2 | BA | 16.831442590447246 | 16.701290354372816 | 0.9922673154499366 | 16.599670606417817 | 16.45228084232695 | 0.9911209223613219 |
| 3 | AB | 16.526255244205846 | 16.646442582645623 | 1.0072725089056043 | 16.2334169999524 | 16.638389763818306 | 1.0249468589309998 |
| 4 | BA | 17.218324803109244 | 16.59448885044457 | 0.9637690681411688 | 16.32320964557676 | 16.56715911822247 | 1.0149449451390105 |
| 5 | AB | 16.67368307106534 | 16.621663385917852 | 0.9968801323063552 | 16.647945866300393 | 16.576947180983264 | 0.9957352885522743 |
| 6 | BA | 16.6620160787601 | 16.643427495934496 | 0.9988843737313817 | 16.621159448739377 | 16.362478015861864 | 0.984436619257802 |
| 7 | AB | 16.73868044891842 | 16.474425850443424 | 0.9842129372574246 | 16.573108598410233 | 16.467301511640226 | 0.9936157368340568 |
| 8 | BA | 16.518684055043867 | 16.623743440805544 | 1.0063600336087062 | 16.51750722057626 | 16.49558858274057 | 0.9986730057058256 |
| 9 | AB | 16.547197181095303 | 16.52789140151315 | 0.9988332900508244 | 16.428109251996723 | 16.572854661531235 | 1.0088108380163663 |
| 10 | BA | 16.542920598477917 | 16.553135826866562 | 1.0006174984838883 | 16.543986551247272 | 16.58700525189574 | 1.0026002620659302 |
| 11 | AB | 16.36392519672724 | 16.474546913211565 | 1.0067600966855097 | 16.31107939362313 | 16.65748228359322 | 1.021237275695287 |
| 12 | BA | 16.643190614129306 | 16.349028866081756 | 0.9823253993259069 | 16.448438976291847 | 16.32587598429582 | 0.9925486550928824 |
| 13 | AB | 16.57237007885834 | 16.54579101554778 | 0.9983961821281998 | 16.349171913470926 | 16.56892421260278 | 1.0134411883546708 |
| 14 | BA | 16.45113451967353 | 16.566770992060302 | 1.0070290880090054 | 16.49486449616778 | 16.566330055049878 | 1.0043325944810704 |
| 15 | AB | 16.35852066926497 | 16.304806763751756 | 0.996716457031831 | 16.3956194172804 | 16.55575984242871 | 1.0097672689925656 |
| 16 | BA | 16.53517192132463 | 16.556957677257884 | 1.001317540333836 | 16.543447503849396 | 16.381835299140707 | 0.9902310443653849 |
| 17 | AB | 16.69422736231927 | 16.5596893070977 | 0.9919410433138559 | 16.29770964573827 | 16.566398291386605 | 1.0164862825199856 |
| 18 | BA | 16.586496062965434 | 16.446153874147875 | 0.9915387681470038 | 16.337589566792015 | 16.500111220598836 | 1.0099477131031107 |
| 19 | AB | 16.43223655121364 | 16.57385203169703 | 1.0086181500638711 | 16.478680440877365 | 16.53963811814741 | 1.0036991843787946 |
| 20 | BA | 16.488457354350295 | 16.43510203942378 | 0.9967640808488103 | 16.415883535354244 | 16.397350716613616 | 0.9988710434804977 |

All400 individual raw samples and all80 arm logs are retained under
`runs/m4-standalone-confirmation-packaging/paired-confidence/` and
`runs/m4-standalone-confirmation-packaging/independent-confidence/`. Every log hash, parsed
BENCHMARK_JSON row, raw-sample median/rate, source pin, fixed workload,
hardware/package/checkpoint identity and recomputed aggregate matched.
The independent report is a byte-preserving copy of the parent-owned
`campaigns/m4-standalone-confirmation/independent-pairs/report.json`;
the original and its committed parent validation remain in place.

Worker report SHA256: `291d7767ef54993ce1e4caedfa07da14a5fe37c481622524a88f3655de310345`.
Independent report SHA256: `7dfcd93b47ed970f3c9d2e2dad3fc70fc441b46170fd6394e4a1b18f6e335e2d`.

## Judgment and handoff

JUDGE: ENABLE, strategic_merge=true. The packaging SLA and both complete
aggregate timing criteria passed, alongside the registered gate/control,
smoke, extraction tests, source guard and complete semantic review. The
headline before/after fields are the worker set medians of arm medians;
paired decisions use the median of within-block ratios and prescribed
confidence bound shown above. No speedup claim follows from the headline.

Worker wall time at report finalization: 2334.800275 seconds (<5400).
Exactly one registered source candidate and one worker-owned source commit
were used. No dependency, oracle, gate, collector or statistical policy
was changed. Recipe consultations held as explained above; the task has
no required recipe IDs and no new transferable mechanism needs a recipe.
All source/test changes are committed; RESULT.md and runs/** remain
uncommitted handoff artifacts. Worker handoff is the final boundary check.

Parent owns exact-tip independent verification/integration, the bounded
read-only final qualification, promotion/publication, actual generated-byte
recount against the same SLA, exact public-entry hardware qualification,
remote publication and safe cleanup. This worker does not certify those
later delivery receipts or scientific saturation.

TASK-DONE m4-standalone-confirmation-packaging
