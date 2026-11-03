# Does the real ANE int8 path produce correct answers? Reading rules, written before the numbers

The owner decided to amend the gate, and chose to measure this first. That
ordering is right, and the reason is specific: every favourable semantic
number on this direction so far came from **MLX simulating the weight error**,
not from the ANE executing. probe-4 §4 quantize-dequantized each projection in
MLX and left the forward path on the GPU. probe-5 and probe-6 ran the real
thing, and it failed top-1 on both long cells with logits deviating by
24.10400390625 (en) and 56.03125 (zh), reproducibly to the bit.

So the candidate that a gate amendment would admit has never been semantically
evaluated. Measuring it is what sets the threshold; guessing the threshold
first would be fitting the gate to a candidate whose behaviour is unknown.

## The structural fact that shapes this run

The wavefront is **prefill-only and length-gated at T≥1024**. Of the 16 frozen
corpus cases, exactly **two** exceed that floor:

| case | prompt T | frozen answer length |
|---|---|---|
| `retrieve-en-exception` | 2029 | 42 |
| `retrieve-zh-exception` | 2032 | 33 |

The other 14 are 76–342 tokens and never reach the split, so the int8 ANE
programs are never called on them and their answers are **bit-identical to
baseline by construction**. This is not an assumption to be stated; it is
checked in arm `wavefront` by running all 16 and asserting that the 14 short
cases reproduce the frozen trajectory exactly. If any short case moves, the
lever is not length-gated the way the receipts say and the run is void.

This means the semantic question has a much smaller surface than the gate's
433-token count suggests: **the real ANE int8 path can only change two
answers.** It also means a per-language top-1 clause computed over all cases
dilutes the only two cases that carry risk, which is a defect in the measure,
not a property of the candidate.

## What is measured

Free-running greedy generation, following the frozen convention exactly
(`semantic_compare.greedy_answer`: greedy, 256 max new tokens, stop at EOS),
decoded to text. Prefill runs through the wavefront for T≥1024 and through the
production path below it; decode is always the production GPU path, because the
lever does not touch decode.

Three arms:

| arm | prefill for T≥1024 | purpose |
|---|---|---|
| `baseline` | production | must reproduce the frozen answers, or the harness is broken rather than the lever |
| `gpu_k2` | K=2 split, GPU MLP | isolates the split *order* from the ANE. probe-5/6 measured it bit-exact in KV and logits; if its text is also identical, any divergence in `wavefront` belongs to the ANE int8 MLP alone |
| `wavefront` | K=2 split, per-layer int8 ANE MLP | the candidate |

`gpu_k2` is the arm that makes this an attribution rather than an observation.

## The grading rule, fixed in advance

These two cases are needle-in-a-haystack retrieval: 40 near-identical change-log
entries with one exception hidden among them. Correctness is objective, so it is
scored by extraction rather than by review.

Required facts, taken from the frozen answers (which are themselves the oracle's
output, not my reading of the prompt):

- `retrieve-en-exception`: exception id `R19A`, owner `Mira`, retention
  `30 days`, unblock condition names checksum validation. JSON-parseable.
- `retrieve-zh-exception`: owner `Mira`, mentions snapshot restore and checksum
  validation, and states that rebuilds are blocked until the exception clears.

A fact is present or absent. I am not scoring fluency, and a reworded answer
carrying all the facts is a **pass** — that is exactly the case top-1 agreement
scores as a failure and the reason option D separates the two layers.

Verdicts:

1. **Semantics hold.** Both long cases carry every required fact in both
   arms, and all 14 short cases are bit-identical. The real ANE int8 path is
   semantically sound despite failing top-1, and the gate's top-1 clause is
   measuring stability, not correctness. This is the case option D is built for.
2. **Semantics break.** Either long case loses a required fact in `wavefront`
   while `baseline` carries it. **No gate amendment admits this candidate**,
   and option D's semantic layer must reject it. The amendment still has value
   as a measure, but this direction has no candidate.
3. **Split.** One cell holds and one breaks. Then the semantic layer must be
   per-case, not aggregate, and the threshold is whatever rejects the broken
   cell.
4. **The lever is not length-gated.** Any of the 14 short cases moves. Void;
   diagnose before reading anything else.

If `gpu_k2` diverges in text, the attribution to int8 fails and the finding is
about the K=2 split instead. That is a real possible outcome and it changes
which lever is at fault, so it is called out rather than assumed away.

## What this run cannot say

- **Anything about other corpora.** 2 long cases is not a long-context
  semantic suite. #99 is the parked task that would build one. A pass here
  means these two answers survive, not that long-context semantics are safe.
- **Decode semantics.** The lever does not touch decode and this run does not
  vary it.
- **Whether the gate should be amended.** It supplies the number the threshold
  is set from. The amendment is a separate change to a protected path and is
  the owner's call, already made.
- **Timing.** probe-5 and probe-6 own that. Nothing here is a speedup claim.

## Validity conditions, also fixed in advance

- Swapouts flat across the run. A paging event during generation would make the
  output a function of host state.
- `baseline` reproduces all 16 frozen trajectories bit-identically. If it does
  not, the snapshot, tokenizer or convention has drifted and no arm is readable.
- The 42 programs assert at 37,802,092 bytes ± 2% each, the same guard probe-6
  used, because a quantizer that silently failed to apply would make this an
  fp16 run reporting int8 semantics.
- Generation is greedy, so repeated runs of one arm must produce identical
  text. One arm is run twice as a determinism check; if the two differ, the
  measurement is not reproducible and nothing is reported.
