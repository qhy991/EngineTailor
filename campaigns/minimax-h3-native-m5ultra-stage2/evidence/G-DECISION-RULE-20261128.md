# Phase G: pre-registered decision rule for the attention-side gate (manager, 2026-11-28T14:05Z)

Committed **before** `oracle-gate-discriminators-a` is dispatched. Nothing in it may change after that task's results
are seen. Changing it afterwards would be optional stopping on the control set.

## Basis

**Owner's question on the G2a result, verbatim** (2026-11-28):

> the single-block gain controls are non-monotone in the gain … If the int8/bit-width negatives alone are a
> defensible controlled set, state whether the 3x bar is met on them, on which reference and modality, and what that
> does to the phase-G decision.

**Fresh opus review**, `evidence/oracle-gate-calibration-a/REVIEW-opus-20261128.md`. The manager accepts its verdict:
- {n1, n2, n3} is defensible as negatives. n1's harm is asserted by the OBJECTIVE but not measured.
- On that set, 3× is met on **audio only**: R_attn 7.55×, R_gemm 10.19× (excess, max over k ∈ {0, 6, 13, 19}). Video
  fails: 2.56× and 2.76×.
- The candidate proxy q1 lands **on the harmful side on audio**: 2.39× over the geometric-mean bar.
- The registered **attention-side positive p6** (BF16 flash attention) was never measured at M2.
- Every "worst positive" G2a used is GEMM-side. Against R_attn that pairing is not an attention-precision quantity.
  The pre-dispatch design (PLAN 08:17Z; G2a TASK table) paired GEMM controls with R_gemm and attention controls with
  R_attn.
- M4 (op level) separates on registered controls by ≥ 1069× (K1 vs N1). But it detects precision class, not harm: any
  M4 bar rejects the candidate K2, and no BF16-class kernel faster than MPSGraph exists. So **M4 has no O-phase
  consumer**.
- The OBJECTIVE's literal STOP trigger ("no metric separates") is not met. The two measurements that decide the
  lever are cheap.

**Manager's phase-G decision: option (iii).** One bounded m4 discriminator task, under the rule below.

## The rule

The statistic is fixed. It is the primary G2a statistic:

> excess_m(c) = d(v_c, v_R_attn) − d(v_stock, v_R_attn), where d is the velocity rel-L2, teacher-forced on the stock
> m4 trajectory, **max over k ∈ {0, 6, 13, 19}**, computed separately for m = video and m = audio.

**Attention-side positive band**, per modality:
- P_m = max over {**p6**, **r0**, **hm**} of excess_m:
  - p6 = a faithful BF16 attention. It is K1, or the explicit MPSGraph BF16 QK^T → FP32 softmax → BF16 PV fallback.
    The task records which.
  - r0 = the G2a QDQ host round trip and row-major SDPA, with no quantization.
  - hm = `H3_DISABLE_HEAD_MAJOR_SDPA=1`.
- If any of the three is byte-identical to stock, it contributes 0.
- **Floor:** P_m := max(P_m, 1.0e-3), so that the ratio is defined.
- The GEMM-side positives p1–p4 are reported against R_gemm, but they do not enter P_m.

**Harm anchor N_m:** n1, per-tensor int8 QK, as **registered** by the OBJECTIVE.
- The task re-measures it. It must reproduce G2a's values (video 8.088e-2, audio 1.337e-1) byte-equivalently,
  since M2 is deterministic. If it does not, the rule is void and the task reports why.
- n2 and n3 are reported but do not enter the rule. Anchoring on n2 would be a loosening, and that is an owner
  recalibration.

**Candidate numerics K_m:** **k2f**, the real K2 numerics.
- Per-(head, 64-token) amax/127 symmetric int8 on Q and on K.
- K smoothing: per-head, per-channel mean over tokens, subtracted from K only.
- Dequantized in FP32 and evaluated with **FP32 SDPA**, i.e. route-matched to R_attn.
- So the excess isolates the int8 QK quantization error.

**Conditions:**
- **C1 (an attention gate exists):** N_m ≥ 3 · P_m, for **both** video and audio.
- **C2 (the candidate is admissible in principle):** K_m ≤ √(P_m · N_m), for **both** video and audio.

**Outcomes:**

| result | phase G | O-phase consequence |
|---|---|---|
| C1 and C2, **and** the owner withdraws the gain controls (n4, n5, n7, n8) as harm negatives | continue to G2b (p362) on this statistic and bar, with a fresh review and a report to the owner before any wiring (OBJECTIVE §G) | `int8-attention` stays open; its kernel port starts after G2b |
| C1 and not C2 | **G STOP** (option i) | record a **measured falsification of O1 at K2 numerics**: int8-QK attention is separable from faithful attention, and the candidate lands on the harmful side. `int8-attention` → tested_stop |
| not C1 | **G STOP** (option i) | record that **no attention-side gate is constructible on M2** with registered controls. M4 admits only BF16-class kernels, and none is faster. `int8-attention` → tested_stop, `bf16-flash-attention` stays parked |
| the owner keeps the gain controls as registered negatives | **G STOP** (option i) regardless of C1/C2: M2 cannot pass with that list | as above |
| instrument void (zero floor or n1 reproduction fails) | no decision; the task reports the defect | re-run once at most |

After a G STOP, the OBJECTIVE STOP rule applies: byte-identical candidates only, and an early close. The video VAE
decode route is non-byte-identical, so it is barred unless the owner rules a post-DiT gate in scope (separate owner
question).

## Reported, not in the rule

These are reported so the owner and the next review can see them. None of them changes the outcome above.
- p1–p4 against R_gemm;
- n2 and n3;
- q1 re-measured (it must equal G2a);
- the `25:1.0001` floor probe;
- the M4 bridge: n1, q1 and k2f QDQ emulations through K0 on the 9 stock dump points, with M4 split by sequence
  segment (text, video, audio);
- M1 at production length for n1 and q1, plus the D6 PNGs (first, middle and last frame) for n1, q1 and stock.
