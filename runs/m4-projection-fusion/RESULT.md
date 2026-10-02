---
slug: m4-projection-fusion
verdict: STOP
gate: PASS
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none in final restored runtime; rejected prototypes missed latency admission
metric_name: synchronized_decode_ms_per_token
metric_before: 17.102988188977235
metric_after: 17.284738519673574
metric_direction: lower
metric_level: L2
cell: m4-bf16-p512-o128
gate_module: enginetailor.models.mlx.gate_questions
precision: bf16
fp8_baseline_attr:
recipe_outcomes: projection-weight-fusion=DID_NOT_HOLD;vendor-gemm-reshape-problem-not-substitute-kernel=DID_NOT_HOLD;gemm-swiglu-epilogue-fusion=NOT_APPLICABLE
direction_id: m4-projection-fusion
direction_outcome: TESTED_STOP
direction_reason_code: MEASURED_STOP
direction_reason: All three gate-correct projection consumers missed the unchanged five-block stable gain rule on synchronized M4 B1/P512/O128 decode.
direction_evidence: RESULT.md,runs/m4-projection-fusion/consumers.json,runs/m4-projection-fusion/trial1/paired.json,runs/m4-projection-fusion/trial2/paired.json,runs/m4-projection-fusion/trial3/paired.json,runs/m4-projection-fusion/semantic-review-check.log
direction_reopen_trigger: Measure complete-consumer recovery on the accepted synchronized M4 path that survives the same prospective paired rule; flat latency is not a hardware impossibility proof.
summary: Three numerical-gate-correct candidates failed stable latency admission; accepted compiled parity seams retained with all sixteen original answers identical.
---

# Result: STOP

No projection candidate is admitted. The headline before/after above describes the last rejected trial, not a speed claim for final HEAD. Final executable source is byte-identical to immutable dispatch base `f9bc6092bff8cc8ed0192c4042d3785f299fa031` after the module docstring. Commit `8b2ebe1c04d4e3cf946b60a110e6caaff84e14bf` changes only the candidate module's VERDICT documentation. All rejected implementations and exact diffs remain uncommitted in their trial directories. Final retained runtime gate: 17.270382551 ms/token, 220/222. No routine reject remains live.

## Contract and environment

Machine authority `.task-contract.json` v2 has no warnings or ambiguity. Target is Qwen/Qwen3-0.6B revision c1899de289a04d12100db370d81485cdf75e47ca, BF16, Apple M4 GPU (applegpu_g16g), 16 GiB unified memory, macOS arm64. Fixed workload: greedy non-thinking B1/P512/O128, max context 2048; 127 post-prefill synchronized decode calls. The unchanged runtime's P512 prefill uses an actual M511 cache-only call followed by M1; no schedule change was made.

Exact benchmark and acceptance command: `python -m enginetailor.models.mlx.gate_questions --candidate-variant=fusion`. Guardrail: the same command with `--negative-control`. Every arm uses two warmups and five timing repeats; metric is synchronized_decode_ms_per_token, lower is better. ENABLE requires all five paired gains >0 and median gain >=1%; WIN additionally requires median >=5%. No substrate-only ENABLE, aggregate-median substitution, anchor selection or session rerun to cross a label.

Pinned venv `/Users/haiyan-mini/Agent4Kernel/enginetailor-mac-venv`; checkpoint `/Users/haiyan-mini/Downloads/huggingface/hub/models--Qwen--Qwen3-0.6B/snapshots/c1899de289a04d12100db370d81485cdf75e47ca`; TMPDIR `/var/folders/nz/_d30_pdj29d06hr6fmkv3_sw0000gn/T/`. mlx 0.31.2, mlx-lm 0.31.3, torch 2.12.1, Python 3.14.3, macOS 27.0. No install, download, stock package mutation, CUDA vendor probe, GPU selection or dependency change. Dispatch-owned CUDA_VISIBLE_DEVICES=0 remained unchanged. This is Metal: GPU broker job IDs are not applicable. Every model-bearing job used `orchestrate.lock_run` with `/Users/haiyan-mini/.cache/enginetailor/metal-measure.lock`; each paired session held one continuous lock across all ten arms. Trusted semantic collection used its own lock, without nesting.

## Memory -> evidence -> hypothesis

Read recipes/INDEX.md and EXPERIENCE.md before source edits. This generated checkout's EXPERIENCE ledger contains the canonical header and empty table; TASK.md supplies accepted-tip and independently rejected residual history. The three residual/norm candidates were default-skipped; neither their prior gain nor launch-count reduction was counted again.

Read `skills/enginetailor-profiling/SKILL.md` before optimization. Used the target's protected MLX tools, rather than CUDA/Qwen3-4B tools. Immutable baseline gate passed 220/222 with median 17.231146331 ms/token, samples in baseline-gate.log. Fresh command `python -m enginetailor.models.mlx.profile --mlx-variant=fusion --output runs/m4-projection-fusion/baseline-profile.json` gave steady median 17.245353346. Diagnostic top wall roles: async scheduling 8.076479 ms (47.71%), sync wait 7.515404 (44.39%), lazy graph construction 1.332883 (7.87%). Host/control zero-cost bound is 9.413883 ms (55.61%), excluding sync wait. It is not GPU-busy attribution or local projection recovery. Profile peak allocation: 1,798,520,580 bytes; device evidence says Apple M4 despite legacy M1 metadata.

Before source optimization, `measure_consumers.py` captured real M1/M511 inputs from this workload. Complete MLP consumer includes separate/fused gate/up, installed compiled SwiGLU and down projection. QKV consumer includes projections, compiled per-head norms and RoPE; excludes cache, SDPA and output projection. All reported local outputs were exact. Actual lazy decode graph-call medians summed over 28 layers: MLP 0.107062 ms, attention 0.778084 ms. Isolated synchronized boundaries include host construction, scheduling and barriers; they are neither a measured bandwidth roofline nor additive E2E headroom. No nominal/datasheet peak was used.

| Consumer | Layer | M | Separate ms | Fused ms | Local gain % |
|---|---:|---:|---:|---:|---:|
| complete_mlp | 0 | 1 | 0.508024900 | 0.490070700 | 3.534118 |
| complete_mlp | 0 | 511 | 3.228583000 | 3.397667000 | -5.237096 |
| qkv_through_norm_rope | 0 | 1 | 0.431545800 | 0.398875000 | 7.570645 |
| qkv_through_norm_rope | 0 | 511 | 2.062479000 | 2.081395500 | -0.917173 |
| complete_mlp | 14 | 1 | 0.480341600 | 0.477504200 | 0.590705 |
| complete_mlp | 14 | 511 | 3.086979500 | 3.092437500 | -0.176807 |
| qkv_through_norm_rope | 14 | 1 | 0.516008400 | 0.498896000 | 3.316303 |
| qkv_through_norm_rope | 14 | 511 | 2.229104500 | 2.276291500 | -2.116859 |
| complete_mlp | 27 | 1 | 0.561400000 | 0.564270900 | -0.511382 |
| complete_mlp | 27 | 511 | 3.262958000 | 3.361708000 | -3.026395 |
| qkv_through_norm_rope | 27 | 1 | 0.607329100 | 0.595929200 | 1.877055 |
| qkv_through_norm_rope | 27 | 511 | 2.468520500 | 2.454479000 | 0.568822 |

Falsifiable levers and trials:

1. Reuse `_fused_gate_up_mlp` per model-owned MLP instance: two BF16 sibling projections become one installed wider GEMM. Retain one-time materialization, disposal of redundant halves, installed SwiGLU and down projection. Its weight release happens in warmup and is not claimed as a new steady latency mechanism.
2. After trial 1 failed admission, reuse `_fused_qkv_attention` only when actual x.shape[1] == 1. Multi-token prefill keeps the installed Attention call and original QKV weights; preserve q/k norm, RoPE, mask, cache offsets/update ordering and o_proj. Selection never depends on question, token value or gate case.
3. After trial 2 failed, compile the selected fused gate/up -> installed SwiGLU -> down-projection arithmetic boundary, with BF16 GEMM outputs retained. Reuse the same one-time fused memo/disposal path and instance ownership. No residual redesign or new kernel. The exploratory exact-output complete-MLP screen gave decode local gains +1.431213%, +7.169606%, -0.708618%, sufficient for one bounded test but not acceptance. Shape-specialized mx.compile was needed: the installed shapeless compiler cannot infer Split output shapes. QKV stayed unfused.

Falsifier for every trial: any red numerical/semantic gate, any paired gain <=0, median paired gain <1%, or budget exhaustion. decision-record.json retains claims and evidence. Initial diagnostic entry-point path and M511 identification repairs, plus two compiler API/shape failures, are retained in logs; no model acceptance session was repeated for them.

## Paired trial results

Each A is the exact dispatch-base fusion file; B is the preserved prototype file. Other executable source stayed fixed. HEAD during trials was dispatch base; working-file SHA256 plus each gate's source provenance binds the temporary arm. Every source restoration was followed by CPU smoke. Orders, UTC timestamps, full-precision arrays, medians, peak memory and gate counts below also remain in each paired.json and raw gate log. There are exactly five blocks per trial, with AB/BA/AB/BA/AB order. Gains are `100*(A_median-B_median)/A_median`.

### Trial 1: Bare gate/up reuse — STOP

Session 2026-10-02T13:38:40.688061+00:00 through 2026-10-02T13:44:45.179767+00:00. Worker HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A source SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`; B `85795706b67698aa3012fa38a2bd1353d2e229c90c96302e662cbc64095b5d7c`. Exact prototype and diff: runs/m4-projection-fusion/trial1/candidate-source.txt and candidate.diff.

Median paired gain **-1.162236661%**, 1/5 positive. Median of arm medians 17.323521984 -> 17.442187661 ms/token. Ratio-of-aggregated-arm-medians gain -0.684997412% is a different statistic and is not the admission authority.

| Block | Order | Gain % |
|---:|---|---:|
| 1 | AB | -1.162236661 |
| 2 | BA | -1.297974999 |
| 3 | AB | -1.341947964 |
| 4 | BA | 0.235357285 |
| 5 | AB | -1.042415032 |

| Block/arm | UTC start -> finish | Five samples ms/token (full precision) | Median | Peak bytes | Gate aggregate; zh; en |
|---|---|---|---:|---:|---|
| 1/A | 2026-10-02T13:38:43.493023+00:00 -> 2026-10-02T13:39:17.033182+00:00 | `[17.57141141730588, 17.258391401574187, 17.325149937027536, 17.26624147243377, 17.447749346480467]` | 17.325149937 | 1798520916 | 220/222; 108/109; 112/113 |
| 1/B | 2026-10-02T13:39:20.169102+00:00 -> 2026-10-02T13:39:53.797950+00:00 | `[17.68328346456763, 17.6212516456671, 17.526509181088052, 17.469479000025363, 17.341424212588215]` | 17.526509181 | 1844166740 | 220/222; 108/109; 112/113 |
| 2/B | 2026-10-02T13:39:56.895699+00:00 -> 2026-10-02T13:40:30.487713+00:00 | `[17.407358598432, 17.59008924410574, 17.187870732292268, 17.548376968487737, 17.670284448808893]` | 17.548376968 | 1844166740 | 220/222; 108/109; 112/113 |
| 2/A | 2026-10-02T13:40:33.522177+00:00 -> 2026-10-02T13:41:06.884150+00:00 | `[18.026891409457978, 16.969185370103297, 17.36641962204484, 17.079649606305285, 17.32352198425045]` | 17.323521984 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/A | 2026-10-02T13:41:10.007563+00:00 -> 2026-10-02T13:41:43.390546+00:00 | `[17.173030511798075, 17.187378606284643, 17.365561685036532, 17.1520954724305, 17.466572181081744]` | 17.187378606 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/B | 2026-10-02T13:41:46.372068+00:00 -> 2026-10-02T13:42:19.882048+00:00 | `[17.35060039369617, 17.466611874008628, 17.453269031469198, 17.418024283476306, 17.148217196844648]` | 17.418024283 | 1844166740 | 220/222; 108/109; 112/113 |
| 4/B | 2026-10-02T13:42:22.564043+00:00 -> 2026-10-02T13:42:55.780857+00:00 | `[17.374253614155272, 17.28563353544886, 17.275851377958386, 17.297132873992933, 17.627086944882226]` | 17.297132874 | 1844166740 | 220/222; 108/109; 112/113 |
| 4/A | 2026-10-02T13:42:58.430900+00:00 -> 2026-10-02T13:43:31.641382+00:00 | `[17.344247370079025, 17.34338123621749, 17.337938976383814, 17.0774074803211, 16.999211614182876]` | 17.337938976 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/A | 2026-10-02T13:43:34.568181+00:00 -> 2026-10-02T13:44:07.950285+00:00 | `[17.382757874012295, 17.208854661425796, 17.25014895272916, 17.262243440944893, 17.38595505511204]` | 17.262243441 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/B | 2026-10-02T13:44:11.072016+00:00 -> 2026-10-02T13:44:45.178989+00:00 | `[17.377962598431164, 17.364258527569884, 17.442187661427443, 17.472280181087754, 17.47592749606564]` | 17.442187661 | 1844166740 | 220/222; 108/109; 112/113 |
### Trial 2: Decode-only QKV reuse — STOP

Session 2026-10-02T13:50:07.914257+00:00 through 2026-10-02T13:56:11.650487+00:00. Worker HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A source SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`; B `efb5150a6ac2380d7a77ebe75eafa9ceb5a967b022b2548bee907c1b5c13309f`. Exact prototype and diff: runs/m4-projection-fusion/trial2/candidate-source.txt and candidate.diff.

Median paired gain **-1.103600708%**, 1/5 positive. Median of arm medians 17.233366795 -> 17.363671591 ms/token. Ratio-of-aggregated-arm-medians gain -0.756119201% is a different statistic and is not the admission authority.

| Block | Order | Gain % |
|---:|---|---:|
| 1 | AB | -1.103600708 |
| 2 | BA | -2.011571050 |
| 3 | AB | 0.277940806 |
| 4 | BA | -1.017661232 |
| 5 | AB | -1.207298555 |

| Block/arm | UTC start -> finish | Five samples ms/token (full precision) | Median | Peak bytes | Gate aggregate; zh; en |
|---|---|---|---:|---:|---|
| 1/A | 2026-10-02T13:50:10.562499+00:00 -> 2026-10-02T13:50:43.787663+00:00 | `[16.95343930706566, 17.217894023622105, 17.436695866129547, 17.37271391338734, 17.400198165379102]` | 17.372713913 | 1798520916 | 220/222; 108/109; 112/113 |
| 1/B | 2026-10-02T13:50:46.920701+00:00 -> 2026-10-02T13:51:20.472358+00:00 | `[17.217856299214148, 17.56443930709048, 17.229683070861107, 17.65573261416032, 17.666060692909372]` | 17.564439307 | 2033401940 | 220/222; 108/109; 112/113 |
| 2/B | 2026-10-02T13:51:23.505328+00:00 -> 2026-10-02T13:51:57.521008+00:00 | `[18.18217749606683, 17.53856659844297, 17.35135498423428, 17.59108201575174, 17.580028212594655]` | 17.580028213 | 2033401940 | 220/222; 108/109; 112/113 |
| 2/A | 2026-10-02T13:52:00.157170+00:00 -> 2026-10-02T13:52:33.504610+00:00 | `[17.184078409455672, 17.388522637802666, 17.42520472441005, 17.23336679527516, 17.224705708682936]` | 17.233366795 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/A | 2026-10-02T13:52:36.307197+00:00 -> 2026-10-02T13:53:10.033989+00:00 | `[17.366318566928385, 17.36618569290346, 17.465216535458424, 17.25639468504668, 17.25264895274478]` | 17.366185693 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/B | 2026-10-02T13:53:12.806891+00:00 -> 2026-10-02T13:53:46.368601+00:00 | `[17.317917976384262, 17.368173889742934, 17.08770537796828, 17.25685203151858, 17.455505251982544]` | 17.317917976 | 2033401940 | 220/222; 108/109; 112/113 |
| 4/B | 2026-10-02T13:53:49.759557+00:00 -> 2026-10-02T13:54:23.968761+00:00 | `[17.0991892992165, 17.555648622029246, 17.363671590535127, 17.45734777166114, 17.3093855039443]` | 17.363671591 | 2033401940 | 220/222; 108/109; 112/113 |
| 4/A | 2026-10-02T13:54:27.117043+00:00 -> 2026-10-02T13:55:00.081793+00:00 | `[17.367005905532462, 17.112578086621003, 17.122946850405263, 17.18874836219548, 17.20763877952906]` | 17.188748362 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/A | 2026-10-02T13:55:03.096443+00:00 -> 2026-10-02T13:55:36.038599+00:00 | `[17.220802826782382, 17.374259842518217, 17.05074933858031, 17.060149929127114, 17.120797574806794]` | 17.120797575 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/B | 2026-10-02T13:55:38.636974+00:00 -> 2026-10-02T13:56:11.649873+00:00 | `[17.317990488176807, 17.25629527558569, 17.3599393070961, 17.391740157495583, 17.327496716547547]` | 17.327496717 | 2033401940 | 220/222; 108/109; 112/113 |
### Trial 3: Compiled gate/up consumer — STOP

Session 2026-10-02T13:58:54.004864+00:00 through 2026-10-02T14:04:49.615564+00:00. Worker HEAD `f9bc6092bff8cc8ed0192c4042d3785f299fa031`. A source SHA256 `d2e74d40a5e457f4c4946fc67b48bb3686ed0dc3199186d7b9ce9b5a649c5e49`; B `fc321ab84f0bec1ecc5bffee37aa99aa57d85256daff6b4802960e075287c05c`. Exact prototype and diff: runs/m4-projection-fusion/trial3/candidate-source.txt and candidate.diff.

Median paired gain **-0.371340694%**, 0/5 positive. Median of arm medians 17.102988189 -> 17.284738520 ms/token. Ratio-of-aggregated-arm-medians gain -1.062681730% is a different statistic and is not the admission authority.

| Block | Order | Gain % |
|---:|---|---:|
| 1 | AB | -0.106017547 |
| 2 | BA | -0.371340694 |
| 3 | AB | -1.643596851 |
| 4 | BA | -0.056918227 |
| 5 | AB | -1.089267221 |

| Block/arm | UTC start -> finish | Five samples ms/token (full precision) | Median | Peak bytes | Gate aggregate; zh; en |
|---|---|---|---:|---:|---|
| 1/A | 2026-10-02T13:58:56.557337+00:00 -> 2026-10-02T13:59:29.519723+00:00 | `[17.608514440949, 16.984139110231414, 17.21447572442309, 17.266433070855825, 17.515479992123186]` | 17.266433071 | 1798520916 | 220/222; 108/109; 112/113 |
| 1/B | 2026-10-02T13:59:32.328608+00:00 -> 2026-10-02T14:00:05.246796+00:00 | `[17.284738519673574, 17.172540023625693, 17.252196196857867, 17.417620409449185, 17.39430708661043]` | 17.284738520 | 1844166740 | 220/222; 108/109; 112/113 |
| 2/B | 2026-10-02T14:00:07.855870+00:00 -> 2026-10-02T14:00:40.721359+00:00 | `[17.21201148817401, 17.156693236212572, 17.05318077166146, 17.322503936987584, 17.065268377967108]` | 17.156693236 | 1844166740 | 220/222; 108/109; 112/113 |
| 2/A | 2026-10-02T14:00:43.398073+00:00 -> 2026-10-02T14:01:16.251060+00:00 | `[17.178283787398247, 17.157336283484558, 17.09321915748617, 16.861375984255687, 16.936502299215608]` | 17.093219157 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/A | 2026-10-02T14:01:18.888399+00:00 -> 2026-10-02T14:01:51.642660+00:00 | `[17.157238842542494, 17.199761480317353, 16.83448293699157, 16.982000653552237, 17.03113681101309]` | 17.031136811 | 1798520916 | 220/222; 108/109; 112/113 |
| 3/B | 2026-10-02T14:01:54.255063+00:00 -> 2026-10-02T14:02:27.402979+00:00 | `[17.348827102348046, 17.28215518109725, 16.93035137792522, 17.34707448033407, 17.311060039378567]` | 17.311060039 | 1844166740 | 220/222; 108/109; 112/113 |
| 4/B | 2026-10-02T14:02:30.092809+00:00 -> 2026-10-02T14:03:03.012111+00:00 | `[17.288546590575642, 17.08482840944285, 17.265689960633008, 17.125380251976694, 17.161499338590506]` | 17.161499339 | 1844166740 | 220/222; 108/109; 112/113 |
| 4/A | 2026-10-02T14:03:05.628615+00:00 -> 2026-10-02T14:03:38.484855+00:00 | `[17.21375098424587, 17.119552496067655, 17.278328409437254, 17.15173687402358, 17.130729330712324]` | 17.151736874 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/A | 2026-10-02T14:03:41.035403+00:00 -> 2026-10-02T14:04:13.957391+00:00 | `[17.074564960647713, 17.22561253542855, 17.102988188977235, 17.07248588976167, 17.11699344094258]` | 17.102988189 | 1798520916 | 220/222; 108/109; 112/113 |
| 5/B | 2026-10-02T14:04:16.563595+00:00 -> 2026-10-02T14:04:49.614744+00:00 | `[17.359671259843644, 17.28928543307693, 17.437462267723927, 17.241182086627663, 17.252659448829256]` | 17.289285433 | 1844166740 | 220/222; 108/109; 112/113 |

All 30 arms passed at 220/222 (99.099%): zh 108/109, en 112/113. Gate-correct is not admitted. Baseline peak in every arm: 1,798,520,916 bytes. Candidate peaks: trials 1 and 3, 1,844,166,740 (+45,645,824); trial 2, 2,033,401,940 (+234,881,024). QKV retained originals for real-shape prefill. Final runtime returns to baseline peak 1,798,520,916. Diagnostic clone allocation is separate, 1,828,929,184 bytes, not a candidate memory claim.

## Final verification and semantics

Final source commit `8b2ebe1c04d4e3cf946b60a110e6caaff84e14bf`; candidate_fusion.py SHA256 aee932992e070f34c7c1aec5080e29c481eca79061b9cb2541739f78965bda71. Complete executable source after the module docstring is byte-identical to dispatch base; runtime-restoration.json records the comparison. Protected runner, runtime, variants, oracle, loaders, fixture, gate, profiler and control plane are unchanged. Final guard PASS (final-guard.log), smoke PASS before/after all source edits and temporary restorations (including post-guard-smoke.log). Only the worker-owned candidate source was committed; RESULT and all runs evidence remain untracked for archival.

Final exact gate GATE PASS: aggregate 220/222, Chinese 108/109, English 112/113. Final samples `[17.224819220467992, 17.277729330719843, 17.54318240943583, 17.23942716535379, 17.270382551197237]`, median 17.270382551 ms/token, two warmups, five repeats, 127 decode calls. Negative control CONTROL PASS: 0/222 aggregate, zh 0/109, en 0/113. Full per-question counts are retained in final-gate.log and final-control.log. This final gate qualifies the retained accepted source; no performance gain is claimed from its unpaired comparison with the initial baseline.

Trusted absolute `/Users/haiyan-mini/Agent4Kernel/EngineTailor/orchestrate/semantic_compare.py` ran after the last source commit, explicitly using `--reference "$ENGINETAILOR_SEMANTIC_REFERENCE"`. Frozen original: 2187626ed736bf0e5aa41369e69228b080f20f92/public. Candidate: 8b2ebe1c04d4e3cf946b60a110e6caaff84e14bf/fusion. Original output SHA256 78c144b392024709d23fb506a8acfbf1723dbf04cbeb734a9cff2e526fd19de2; pairs SHA256 948c9db664e5ba562f9edddfbf89bf1f03518d0104b1051e0d83f44382eb6c7a; checkpoint manifest SHA256 1db0473c3ee3b7b4bf53e6c7cdd836b3ff1053125ad4c7d9172dda562d0d495f. SEMANTIC REVIEW ACCEPTED in semantic-review-check.log. All sixteen complete pairs and finish records were read; full text, raw text, token IDs and EOS match exactly. All outputs end in EOS, none reaches the 160-token cap, and no replacement characters or unexpected controls occur.

Original rubric errors were preserved rather than attributed to the optimization: both false-premise-en answers say “Correct: Yes, Harry Potter was a student in Slytherin. His actual house is Slytherin.” Both context-unknown-en answers say “Harry and Ron both ate breakfast.” The Chinese house, platform, Voldemort, false-premise and context-reasoning errors and English platform/Voldemort errors are likewise unchanged. No changed wording, dropped material, new contradiction, nonsense or damaging truncation was accepted. This review binds the restored final runtime only; rejected prototypes have numerical evidence but are semantically unqualified and are not selected.

The first collector attempt failed immediately because our final gate job still held the Metal lock; its receipt and log are preserved as semantic/failed-lock-receipt.json and semantic-collection.log. A new immutable collection was made in semantic/final after that job finished. Its files were copied byte-for-byte into the semantic root required by the existing verifier; the initial failed receipt was copied and retained before publishing the completed canonical receipt. No source commit followed collection, no evidence was deleted or moved, and no frozen original was regenerated.

| Case | Status | EOS tokens | Review |
|---|---|---:|---|
| school | identical | 23 | Preserves the complete Hogwarts school answer. |
| house | identical | 11 | The original confuses the house with the Ministry of Magic; the complete original error is unchanged. |
| platform | identical | 17 | The original supplies an incorrect or unspecified London station and omits the requested platform; both errors are unchanged. |
| voldemort | identical | 4 | The original answers Albus Dumbledore rather than the rubric name; that error is unchanged. |
| false-premise | identical | 14 | The original accepts the false Slytherin premise; that error is unchanged. |
| context-retrieval | identical | 16 | Preserves both house assignments from the supplied material. |
| context-reasoning | identical | 10 | The original contradicts the material by assigning Ron to Slytherin; that error is unchanged. |
| context-unknown | identical | 4 | Preserves the complete statement that the answer cannot be determined. |
| school-en | identical | 6 | Preserves the complete Hogwarts school answer. |
| house-en | identical | 18 | Preserves the complete Gryffindor house answer. |
| platform-en | identical | 15 | The original invents London Eye platform 1; that error is unchanged. |
| voldemort-en | identical | 13 | The original gives Harry James Potter rather than the rubric name; that error is unchanged. |
| false-premise-en | identical | 24 | The original accepts the false Slytherin premise in both clauses; both unchanged clauses were read. |
| context-retrieval-en | identical | 11 | Preserves both requested house assignments from the supplied material. |
| context-reasoning-en | identical | 17 | Preserves Gryffindor and the explanation connecting Ron to Harry. |
| context-unknown-en | identical | 8 | The original asserts that Harry and Ron ate breakfast despite absent material; that unsupported assertion is unchanged. |

## Recipe outcomes and direction conclusion

- projection-weight-fusion — DID_NOT_HOLD for target E2E admission. Shared-input consolidation was real and local outputs were exact, but downstream complete-consumer timing and full engine stability remained decisive. Reused the installed fusion and retained safe model ownership; QKV original weights stayed for shape-based prefill. No assumption of algebraic identity replaced the gate.
- vendor-gemm-reshape-problem-not-substitute-kernel — DID_NOT_HOLD for target E2E admission. Tried reshaping the installed MLX vendor problem before custom kernels. No CUDA instruction or nominal-bandwidth argument was transferred to Metal. Wider GEMM local screens did not yield stable end-to-end recovery.
- gemm-swiglu-epilogue-fusion — NOT_APPLICABLE. This is M1 decode on Metal, with installed compiled SwiGLU; the CUDA DeepGEMM long-M value epilogue is unavailable and was not ported or claimed. Trial 3 is a compiled consumer graph boundary, not a GEMM value-epilogue kernel.

Manager curation lesson: on this accepted synchronized M4 path, fewer sibling GEMMs and mixed isolated exact-output savings did not predict stable E2E gains. Compiling the selected consumer also missed the rule. Archive this target-specific counterexample in existing projection/compile recipes rather than maintaining routine rejected variants or duplicating a recipe. No recipe file was edited because the compiled source scope permits only candidate_fusion.py.

Direction is TESTED_STOP, not abandoned or hardware-impossible. Reopen with fresh measured complete-consumer or in-engine scheduling recovery on the then-current accepted M4 tip, accounting for fused output layout and extra resident weights, sufficient to survive the same prospectively fixed paired/noise protocol. No self-dispatch or campaign status/ref change occurred.

## Budget and delivery

Task start 2026-10-02T13:31:07+00:00; optimization measurement finished 2026-10-02T14:04:49.615564+00:00; report evidence closed 2026-10-02T14:20:21.553146+00:00, elapsed 49.243 minutes of the 60-minute budget. Exactly 3/3 candidate trials, no extension or respawn. Final gate/control job and semantic collection are terminal and green. No model service remains resident. worker_handoff is run after this report is complete; its HANDOFF READY output is retained in runs/m4-projection-fusion/handoff.log.

TASK-DONE m4-projection-fusion
