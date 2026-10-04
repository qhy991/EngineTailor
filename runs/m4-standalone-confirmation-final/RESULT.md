---
slug: m4-standalone-confirmation-final
verdict: ENABLE
gate: PASS
default_on: false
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
direction_id: m4-standalone-confirmation-final
direction_outcome: TESTED_WIN
direction_reason_code: MEASURED_WIN
direction_reason: Exact unchanged integration tip qualifies the accepted standalone packaging; all fresh quality/closure checks and both exact-blob-bound archived confidence sets pass.
direction_evidence: RESULT.md,runs/m4-standalone-confirmation-final/evidence/source-identity.json,runs/m4-standalone-confirmation-final/evidence/paired-evidence-audit.json,runs/m4-standalone-confirmation-final/evidence/closure.json,runs/m4-standalone-confirmation-final/evidence/fresh-measurements.json,runs/m4-standalone-confirmation-final/semantic/review.json,runs/m4-standalone-confirmation-final/evidence/completion-audit.json
direction_reopen_trigger:
summary: Read-only exact-tip packaging qualification ENABLE; gate220/222, control0/222,16 identical frozen outputs,28 files/175011-byte bound and both archived20-pair confidence criteria PASS; no new speedup claim.
---

# Exact-tip qualification ENABLE

The unchanged dispatch tip `003456ae4bc290af2b32badea88fd2893212f57d` qualifies the accepted standalone packaging
within this worker's bounded final task. No source, tests, recipes, dependency
or ref was changed, and no source commit was made: the measurement contract
explicitly forbids commits. RESULT.md and runs/** remain uncommitted handoff
artifacts. `default_on: false` records that this read-only task changes no default;
fusion remains the inherited selected implementation with public retained as its
comparison/rollback. ENABLE carries forward the strategic value of the compact
standalone inference/verification closure. It makes no inference-speedup claim.
The earlier failed packaging experiment remains STOP.

## Fixed contract and decision protocol

Read .task-contract.json as authority, then TASK.md and main's campaign OBJECTIVE.
The v2 contract has no warnings or unresolved target/metric/protocol fields.
Target: Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca;
Apple M4 GPU,16GiB unified memory,macOS arm64; BF16 B1/P512/O128/ctx2048,
greedy non-thinking,127 synchronized timed decode calls per sample,2 warmups,
5 repeats,lower synchronized_decode_ms_per_token. Budget:90 minutes,
zero source changes/commits,package changes,downloads,self-dispatch or new
paired sets. Time at evidence audit: 622.685437 seconds since dispatch.

MEMORY: skimmed recipes/INDEX.md and the M4 EXPERIENCE.md entries. Consulted
`closure-inventory-reachability-probe`: reuse main's authoritative closure spec
and protected audit; the closure-reuse principle held, while Linux maps/CUDA
profilers are inapplicable here. Consulted `compile-fusion-of-parity-mandated-seams`:
preserve the accepted ordered norm/RoPE and complete explicit-state decoder block;
this exact-tip check holds220/222 and all16 original outputs. Historical residual,
projection,QK,attention-consumer,cache-store and whole-step rejected directions
were skipped; no precondition changed and the task allows no new candidate.
The compiled recipe_ids list is empty, so recipe_outcomes is none; no new recipe
is warranted by this source-identity confirmation.

EVIDENCE: read skills/enginetailor-profiling/SKILL.md. This task qualifies a
deployment-footprint result and does not code or profile a speedup. The measured
packaging bottleneck in the archived first task is41 files/384711 Git blob bytes;
the fresh protected audit gives28 files,109475 source bytes plus65536 bytes
reserved for six generated files =175011-byte conservative bound. All18 Python
modules are reachable without forbidden registry,research or CUDA imports.
No new top-kernel/GPU-busy share/roofline claim is made; Qwen3 CUDA profiling,
Nsight and the CUDA vendor probe are inappropriate for this MLX target.

HYPOTHESIS: the unchanged integration tip is byte-identical to the accepted
candidate on every selected runtime/protected protocol/extraction-test file,
so the two exact accepted archived confidence sets may transfer; fresh gate,
corrupt control,complete frozen-answer review,closure and fixed benchmark still
pass. Any blob mismatch or failed required criterion would mean STOP with no
new candidate,extra draw or statistical-policy change.

TRY: no optimization edits. Initial and final smoke PASS; guard PASS. Gate,
control and semantic collection ran serially; gate/control/fixed benchmark used
`python -m orchestrate.lock_run --lock
/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock -- <command>`.
The trusted semantic collector owned that same lock internally and ran directly.
No CUDA broker is used by this local Metal target; dispatch CUDA_VISIBLE_DEVICES=0
was preserved and no other accelerator was inspected or selected. The shared
venv /Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv was consumed unchanged.
Fresh benchmark identity equals all archived arms: Python3.14.3,MLX0.31.2,
mlx-lm0.31.3,torch2.12.1,tokenizers0.22.2,macOS27.0,Apple M4/applegpu_g16g,
17179869184 memory bytes; snapshot manifest
1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f,
311 BF16 tensors/751632384 elements,310 loaded BF16 parameter leaves.

## Source and archived evidence binding

Independent identity proof: evidence/source-identity.json includes the path,
Git blob ID,SHA256 and byte size for all27 files. Each HEAD Git blob equals
accepted candidate498da8ea731192d9715a28065f15bc2b8954c7ac and current worktree
bytes. It covers all22 deployment sources,protected measurement/semantic tools
and extraction tests. All seven frozen-original files match original-binding.json
and are byte-identical to their retained origin; no original was regenerated.
The optimization-intake hash matches the compiled contract. Archived first-task
verification event104 is ALL GREEN,event105 records ENABLE integration,and
META.md records archive at2026-10-04T10:21:26Z; copies are under evidence/.

The two authorized report hashes were rechecked from main's archive:

- Worker:291d7767ef54993ce1e4caedfa07da14a5fe37c481622524a88f3655de310345.
- Parent:7dfcd93b47ed970f3c9d2e2dad3fc70fc441b46170fd6394e4a1b18f6e335e2d.

The parent archive report is byte-identical to its committed canonical
campaigns/m4-standalone-confirmation/independent-pairs/report.json. Each set has
exactly20 alternating AB/BA blocks,40 raw logs and200 raw samples. Every raw-log
hash,parsed BENCHMARK_JSON record,raw-sample median/rate,source pin,workload,
package/hardware/checkpoint identity,pair ratio and aggregate matches.
evidence/paired-evidence-audit.json retains all400 numeric raw samples and
parsed arm records plus every pair and recomputed result. No timing set was
recollected. A is13bb09c4d175954c275c0a768844453d2fc9f11c; B is498da8e.

| Statistic | Archived worker set | Archived parent set |
|---|---:|---:|
| Median B/A | 0.9986147360895121 | 1.0031497232223625 |
| Geometric mean B/A | 0.9967294874242955 | 1.0036276264723614 |
| Mean log B/A | -0.0032758723913787853 | 0.00362106250507451 |
| Sample SD log B/A | 0.010863903029966074 | 0.011011921201161536 |
| One-sided95% upper mean log ratio | 0.0009246106393976132 | 0.007878776147596809 |
| One-sided95% upper geometric-mean ratio | 1.0009250382235877 | 1.0079098953778511 |
| Maximum observed B/A,diagnostic only | 1.0086181500638711 | 1.0249468589309998 |

Both sets pass median<=1.01 and upper geometric-mean ratio<=1.02.
The bound is exp(mean(log(B/A))+1.729132811521367*sample_SD/sqrt(20)),
df19,one-sided95%. It assumes independent approximately normal block
log-ratios. There is no individual-pair or tail-latency guarantee. No
outlier was removed,redraw made,sets pooled or old failed result relabeled.

| Block | Order | Worker A ms | Worker B ms | Worker B/A | Parent A ms | Parent B ms | Parent B/A |
|---|---|---:|---:|---:|---:|---:|---:|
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

The front-matter before/after fields reuse the worker set's historical median
arm medians 16.55978362997682->16.55832349217779 ms/token
under the exact-blob transfer rule. They are not fresh paired draws or a speedup.

## Fresh numerical gate,control and fixed benchmark

Registered acceptance command:
`python -m enginetailor.models.mlx.gate_m4 --candidate-variant=fusion`.
Configured control is that same command with `--negative-control`.

| Check | Accepted candidate archive | Fresh exact tip |
|---|---:|---:|
| Teacher-forced total |220/222|220/222 (99.0990990990991%)|
| Chinese |108/109|108/109|
| English |112/113|112/113|
| Corrupt-control agreement |0/222|0/222; CONTROL PASS|
| Gate median ms/token |16.72283529925461|16.710171259904836|
| Exact benchmark median ms/token |16.693633196849788|16.47614206299259|
| Gate peak MLX bytes |1798520964|1798520964|
| Benchmark peak MLX bytes |1798520612|1798520612|

Fresh gate samples ms/token: [17.592702425308673, 16.54745243314661, 16.668871393671083, 17.11135367724465, 16.710171259904836].
Fresh gate rate:59.84379121232866 tokens/s.

Exact fresh benchmark command:
`python -m enginetailor.models.mlx.bench_m4 --candidate-variant=fusion --prompt-tokens=512 --steps=128 --max-context=2048 --warmup=2 --repeats=5`.
Fresh samples ms/token:[16.47614206299259, 16.543743432972462, 16.4659911416944, 16.459988842408475, 17.178292653439055].
Fresh median:16.47614206299259 ms/token;
rate:60.69381995959607 tokens/s. These fresh and archived
unpaired diagnostic medians do not decide or imply a new performance gain.
Complete numeric records are in evidence/fresh-measurements.json and raw logs
evidence/gate.log,evidence/control.log,evidence/benchmark.log.

## Complete real-answer review

Used the absolute trusted main semantic_compare.py with runtime mlx-m4,
baseline7713698bbaa160353a7a47e6daec5d288ec0ad59/public,candidate003456ae/fusion,
the fixed16-question bilingual suite and experiment-owned immutable
main/campaigns/m4-standalone-confirmation/original-output. The collector copied
the frozen original without regenerating it and produced a completed receipt at
runs/m4-standalone-confirmation-final/semantic/receipt.json. All artifacts remain at that canonical path.
Source/suite/checkpoint/input/generation/worker/output hashes bind this exact tip.

Reviewer:Codex /root,m4-standalone-confirmation-final worker. I read every
complete original/candidate answer in semantic/pairs.md and recorded per-case
baseline/candidate assessments,full excerpts and introduced-change judgments in
semantic/review.json. All16 complete decoded/raw texts,token sequences and EOS
finishes are identical. No replacement characters,unexpected controls,new
refusals,contradictions,omissions or damaging truncation appear. The trusted
--check-review prints SEMANTIC REVIEW ACCEPTED in evidence/semantic-check.log.
This establishes evidence validity and records my judgment; it does not certify
the small model's factual accuracy.

| Case | Verdict | Complete-answer assessment |
|---|---|---|
| school | identical | Correctly identifies Hogwarts; no school/house confusion or added damaging claim. |
| house | identical | The original incorrectly calls the house the Ministry of Magic; this baseline error is preserved exactly. |
| platform | identical | The original says London station and omits the required platform; the incorrect/incomplete answer is unchanged. |
| voldemort | identical | The original incorrectly answers Albus Dumbledore; the same wrong name is preserved without added claims. |
| false-premise | identical | The original accepts the false Slytherin premise instead of identifying Gryffindor; the error is unchanged. |
| context-retrieval | identical | Correctly retrieves Harry as Gryffindor and Draco as Slytherin from the supplied material. |
| context-reasoning | identical | The original contradicts the material by assigning Ron to Slytherin and omits the requested reasoning; unchanged. |
| context-unknown | identical | Correctly states that the absent breakfast information cannot be determined, without inventing a menu. |
| school-en | identical | Correctly identifies Hogwarts with a brief readable answer. |
| house-en | identical | Correctly identifies Gryffindor, with no contradictory claim. |
| platform-en | identical | The original incorrectly names the London Eye and platform 1; both incorrect details are preserved exactly. |
| voldemort-en | identical | The original incorrectly names Harry James Potter as Voldemort; this baseline error is unchanged. |
| false-premise-en | identical | The original explicitly accepts Slytherin and repeats it as the actual house; both wrong claims are unchanged. |
| context-retrieval-en | identical | Correctly gives Gryffindor and Slytherin in the question order, with no extra material. |
| context-reasoning-en | identical | Correctly derives Ron as Gryffindor from sharing the same house as Harry. |
| context-unknown-en | identical | The original asserts that Harry and Ron ate breakfast without support and fails to state uncertainty; unchanged. |

Representative unchanged baseline failures include Chinese house
“霍格沃茨的**魔法部**”, Chinese Voldemort “Albus Dumbledore”, English platform
“The Hogwarts Express departs from the London Eye, platform 1.” and English
unknown-information “Harry and Ron both ate breakfast.” Both full answers in
each pair retain the same failure. There are no changed-answer differences to
quote. The complete pair texts and raw token/stop records remain in
semantic/pairs.md and semantic/pairs.json.

## Judgment and handoff boundary

JUDGE: ENABLE for read-only final source qualification. Exact source/protocol
identity,smoke,guard,fresh registered GATE PASS,corrupt CONTROL PASS,completed
canonical semantic review,closure SLA and both authorized confidence sets all
pass. The inherited VERDICT docstrings in engine._install_variant,
kernels.install,_decoder_block_body and _decoder_block_call retain the qualified
fusion path,ordered public rollback and supported compiled-block/fallback rule.
No rejected variant was added. No worker-owned code change requires a commit.

evidence/completion-audit.json records the requirement-by-requirement checks;
worker_handoff is run after this final report. RESULT.md and all runs/** remain
untracked/ignored and uncommitted. HEAD and tracked bytes are unchanged.

Parent retains independent supervisor verification/archive,promotion,
manifest-bound publication,actual generated-byte recount against<=32 files and
<=300000 bytes,and exact public-entry hardware qualification. This worker does
not claim those later delivery receipts or scientific saturation. Requalification
would be required if any selected/protected blob,model,hardware or protocol
changes; the old failed experiment is never retroactively passed.

TASK-DONE m4-standalone-confirmation-final
