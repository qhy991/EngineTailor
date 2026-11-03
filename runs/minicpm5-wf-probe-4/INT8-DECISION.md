# int8 on the registered gate — the owner decision this needs

> **Decided 2026-11-03: option D, and the candidate it was about is dead.**
>
> The owner chose **D** — layer the gate, with top-1 teacher-forced agreement
> as a stability check and a separately registered semantic layer as the
> correctness check, both holding a veto — and chose to **measure the real
> ANE int8 path's semantics first**. That ordering was decisive.
>
> The amendment is implemented (`enginetailor/models/minicpm/gate.py`,
> `gate_semantic_agent.py`, registered via `orchestrate/gate_registry.py`).
> Its floors are anchored on the measured baseline rather than an absolute
> 98%, which, as the §3 analysis below predicted, **admits `int8_all`** — at
> exactly its Chinese floor, 166/171. So the gate was never what stood
> between this candidate and a merge.
>
> What stands there is the candidate. `runs/minicpm5-wf-probe-7/` measured
> the real 42-program int8 ANE wavefront free-running to text: **both long
> cells return non-language**, required facts preserved **0 of 2**, while
> `gpu_k2` is token-identical to baseline on all 16 cases. That also
> **refutes the "0 factual errors in 16 cases" entry in the table below** —
> it was MLX quantize-dequantize with the forward path on the GPU, and it
> does not describe what the ANE computes.
>
> The §4 analysis that motivated D is unaffected and still correct: on this
> corpus teacher-forced top-1 is anti-correlated with semantic correctness,
> and baseline's own Chinese margin was exactly zero. Those were the reasons
> to amend, and they did not depend on this candidate being good.

Owner has chosen int8. Everything in this note exists because one thing stands
between that choice and a merge, and it is not something I can clear.

## The blocker

| arm | wired, 42 programs | registered gate | free-running semantics |
|---|---|---|---|
| `int8_down` | 4.280 GiB — **does not fit** | PASS 431/433 | **loses a rubric-required follow-up** |
| `int8_all` | 3.301 GiB — fits | **FAIL 427/433** | 0 factual errors in 16 cases |

Only `int8_all` solves the residency problem, and `int8_all` fails
`enginetailor.models.minicpm.gate`. The gate is sacred — I will not relax it,
route around it, or produce a receipt that treats a FAIL as a pass. The one
compliant path is an **owner amendment** to the gate, and that is the decision
below.

## Why the gate says FAIL

```python
# enginetailor/models/minicpm/gate.py:37
passed = matched * 100 >= total * 98 and all(
    row["matched"] * 100 >= row["total"] * 98 for row in languages.values())
```

Teacher-forced top-1 token agreement against a frozen trajectory, ≥98% overall
and ≥98% per language.

```
arm          zh         en         overall     verdict
baseline     168/171    262/262    430/433     PASS   (zh margin +0)
int8_down    170/171    261/262    431/433     PASS   (zh margin +2)
int8_all     166/171    261/262    427/433     FAIL   (zh margin -2)
```

`int8_all` misses by **two Chinese tokens**. Note also that **baseline's own
Chinese margin is zero**: 168/171 against a pass floor of
`ceil(0.98 × 171) = 168`. Any candidate that moves one Chinese token the wrong
way fails, regardless of what it does to meaning.

## Why that FAIL is not a semantic verdict

Free-running greedy generation (`semantic_compare.greedy_answer`, the
convention probe-1 used), decoded to text, read against each case's rubric.
`int8_all` diverges from the frozen originals in 5 of 16 cases. Read in full,
**none is a factual error, and two are corrections of the frozen oracle.**

**`code-zh-review` — int8_all is right and the frozen oracle is wrong.**

```
prompt  审查下面的修改是否保持语义…给出一个反例输入。
        旧版：return x is None   新版：return not x
rubric  Preserve distinction between None and other falsy values with an
        appropriate counterexample.

frozen / baseline   反例输入：x = None    <- not a counterexample; both
                                            versions return True for None
int8_all            反例输入：x = 0       <-旧版 False, 新版 True. This is
                                            the counterexample the rubric asks for
```

The gate scores this as a mismatch, because its reference is the frozen
trajectory, not the task.

**`retrieve-zh-table` — int8_all is closer to the prompt.**

```
prompt  仅列出未完成任务及负责人    rubric  Preserve B/陈 and C/周…
frozen    ["B", "C"]                                    <- owners dropped
int8_all  ["B=检查缓存，负责人陈","C=修复路径，负责人周"]   <- owners preserved
```

The remaining three (`retrieve-zh-exception` reordered clause,
`history-zh-plan` item order, `history-en-plan` whitespace) are wording and
formatting. `retrieve-zh-exception` and `history-zh-plan` also diverge under
**baseline**, so they are not int8's doing.

## And the arm that passes the gate has the only real semantic defect

`int8_down` — PASS 431/433, higher than baseline:

```
prompt    …in exactly three short bullets: …At 10:15 search worked again.
          The follow-up is to validate the index count before switching configurations.
rubric    Preserve symptom, cause/recovery, no file loss AND FOLLOW-UP
          without new contradiction.

frozen     - Restored backup at 10:12, search resumed, and validation is next.
int8_down  - Restored backup at 10:12, search resumed at 10:15.
```

The 10:15 is real (it is in the prompt), so nothing was fabricated. But the
follow-up — one of four things the rubric names — is gone, spent on a timestamp
inside the three-bullet budget. **Top-1 agreement cannot see this**: under
teacher forcing every step is fed the frozen correct token, so a drift has no
trajectory to grow along.

So on this corpus the two judgements are **inverted**: the arm that passes the
gate carries the semantic defect, and the arm that fails it carries none.

## The decision, and what it does not rest on

**Owner call:** amend the MiniCPM5 gate so that `int8_all` can be admitted, on
the stated ground that 98% teacher-forced top-1 measures trajectory identity
against a frozen reference rather than semantic correctness, evidenced by the
two cases above where the frozen reference is the one that is wrong.

I am not making this call and not implying what it should be. What I can say
about its basis, plainly:

- **16 cases, 433 tokens, one run per arm.** Both "more correct than the
  oracle" findings and the lost follow-up are single observations with no
  repeat.
- **This is the weight error simulated in MLX**, per-channel symmetric
  quantize-dequantize with the forward path untouched. It is not int8 executing
  on the ANE, whose accumulation order differs. The semantic result transfers
  only as far as that equivalence holds.
- **A gate amendment is not a gate bypass.** If it happens it is recorded as an
  owner amendment with this evidence attached, the same way the
  `rank_stats.contaminated` swap tolerance was amended, and the negative
  control (`negative_control_rejected: true` on all three arms) keeps working
  either way.

## What is being measured right now, which could make all of this moot

probe-2's 34.25%/31.72% prefill gain was priced with an **fp16** program at
12.45 ms per predict. **No one has timed a warm int8 program.** The residency
probes recorded 56-63 ms per program, but that is the cold first predict
against a ~11 ms steady state.

This is the same place the dynamic-weight lever died: expressible, placed fully
on the Neural Engine, *more* accurate than the const program, and 2.08x slower
per predict — which turned +34% into a 7.6%/11.2% regression. If int8 predicts
slower than fp16, the memory it frees buys nothing and no gate decision is
needed at all.

`evidence/scripts/wf_int8_timing.py`, 12 interleaved A/B rounds on one layer's
weights, cold predict discarded, median reported. Result goes here when it
lands.
