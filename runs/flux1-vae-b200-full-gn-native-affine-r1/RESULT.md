---
slug: flux1-vae-b200-full-gn-native-affine-r1
verdict: STOP
gate: n/a
default_on: false
win_bar_met: false
strategic_merge: false
regressions: none
metric_name: vae_decode_ms
metric_before: 16.836607933044434
metric_after: 16.91995143890381
metric_direction: lower
sla_target:
metric_level: L2
cell: 16
gate_module: omoe.gate_flux_vae
precision: bf16
fp8_baseline_attr:
recipe_outcomes: native-elementwise-256bit-vectorization=NOT_APPLICABLE;standalone-native-operator-c-abi-seam=NOT_APPLICABLE;native-fragment-reachability-gates-fuse=NOT_APPLICABLE;compile-fusion-of-parity-mandated-seams=NOT_APPLICABLE;residual-add-norm-fusion=NOT_APPLICABLE
direction_id: flux-vae-full-gn-native-affine-r1
direction_outcome: BLOCKED
direction_reason_code: IMPLEMENTATION_BLOCKED
direction_reason: The mandatory pre-edit B/B session found a foreign compute process using 3360 MiB on leased GPU 2 before model load, so the task's explicit no-foreign-compute noise contract prohibited source work.
direction_evidence: RESULT.md,runs/flux1-vae-b200-full-gn-native-affine-r1/evidence/pre-edit-bb.json
direction_reopen_trigger: A newly dispatched run with exclusive GPU 2 and no foreign compute process before or during its one formal pre-edit B/B session.
summary: The pre-edit B/B spans were stable, but a foreign process invalidated the leased-GPU noise contract and required an immediate source-clean STOP.
---

# Outcome

`STOP / BLOCKED`. The task's mandatory pre-edit B/B session was not admissible:
before model load, `nvidia-smi -i 2` reported foreign PID `3173482`
(`/opt/kda/.venv/bin/python`) using `3360 MiB` on the dispatch-leased physical
GPU 2. The frozen noise contract requires an exclusive GPU with no foreign
compute process, and required sequence step 2 says to STOP on a violation.

No runtime source, test, package, oracle, gate, benchmark, selector, precision,
or workload was changed. The rejected full-boundary patch and p4 native source
were read but not reconstructed. Commit
`6f3e80a22023798d457c8a98ba9c43b33c696abf` is an empty task receipt; HEAD's
source tree therefore remains byte-for-byte equal to dispatch base
`1e497ab21b1f64cd4f4112d7708c5540aecccade`.

# Five-step decision record

1. **Memory.** Read all five task-bound recipes, the immutable baseline RESULT,
   the immediately preceding full-boundary RESULT and complete rejected patch,
   and the p3/p4 native-affine lineage (`24030ce79`, `a5a6fa155`, final p4 tip
   `0f89e8bca`). The intended candidate would have reused the archived 8-warp
   16-site boundary and the p4 C ABI with first-class 256-bit activation,
   weight, bias, and output packs. All five recipe outcomes are
   `NOT_APPLICABLE` because the mandatory environmental gate stopped the task
   before any candidate mechanism could be instantiated or judged.
2. **Evidence.** Pre-edit `python -m omoe.smoke` printed `SMOKE PASS`. The raw
   B/B artifact records exactly 12 alternating AB/BA pairs, all samples, output
   comparison, input hash, fixed selectors, GPU state, and process census.
   Arm spans were individually within the numeric budget, but the foreign
   process recorded before model load violates the independent exclusivity
   clause of the same noise contract.
3. **Hypothesis.** The prerequisite hypothesis was that the immutable dispatch
   base could produce one exclusive, noise-valid same-process B/B session on
   the leased GPU before source reconstruction. This is a required falsifier,
   not an optimization result.
4. **Try.** Ran smoke, checked physical GPU 2 only, then ran one fresh formal
   B/B session in `$HOME/.venvs/omoe-flux-r2-runtime` with
   `ANE_MODEL_DIR=$HOME/models/flux1-dev-r2/vae` and
   `CUDA_VISIBLE_DEVICES=2`. No sample was filtered or redrawn.
5. **Judge.** The prerequisite failed because exclusivity was false. Per the
   fixed sequence, no source edit, operator screen, SASS claim, full-model
   candidate gate, rollback gate, formal A/B, NSYS capture, or second candidate
   is legal in this task.

# Raw pre-edit B/B result

- A samples, in execution order:
  `[16.6939830780, 17.0177288055, 16.8785915375, 16.6968955994,
  16.6387844086, 16.6154880524, 16.9675197601, 16.7946243286,
  17.0027523041, 16.9957122803, 16.7920646667, 16.8938884735]`.
- B samples, in execution order:
  `[17.0238075256, 17.1494712830, 16.8032646179, 16.6959686279,
  16.6017608643, 16.7205753326, 17.0928325653, 16.8160953522,
  17.0243835449, 17.2444152832, 16.6975364685, 17.0505924225]`.
- A median/span: `16.8366079330 / 0.4022407532 ms`.
- B median/span: `16.9199514389 / 0.6426544189 ms`.
- Per-arm budget: `max(1 ms, 2% median) = 1.000000 ms`.
- Paired B-minus-A median: `+0.0633592606 ms`.
- Outputs: bit-equal, rel-L2 `0.0`, cosine `0.9999999404`, finite BF16
  `(1,3,1024,1024)`.
- Input SHA256:
  `14d79453062222945d67db7dbe8473fa6bd831fa2144e0b503c3f06ad74671a4`.
- Before model load: GPU UUID
  `sha256:6069c548e731b045ba01a5dfdc3e2ce94e2093aa679861ff24f9cfe0afd575eb`, NVIDIA B200, driver
  `610.43.02`, and foreign PID `3173482` consuming `3360 MiB`.

The numeric spans are preserved as observations, not acceptance authority.
The full evidence is untracked at
`runs/flux1-vae-b200-full-gn-native-affine-r1/evidence/pre-edit-bb.json`;
the exact driver is beside it as `pre_edit_bb.py`.

# Verification and delivery boundary

- Branch: `task/flux1-vae-b200-full-gn-native-affine-r1`.
- Dispatch base: `1e497ab21b1f64cd4f4112d7708c5540aecccade`.
- Worker receipt commit: `6f3e80a22023798d457c8a98ba9c43b33c696abf`.
- Tracked source diff from dispatch base: empty.
- `RESULT.md` and `runs/**`: intentionally uncommitted for supervisor archive.
- Faithful gate: `n/a`, because the task requires STOP before candidate work
  when the pre-edit noise contract is violated.

TASK-DONE flux1-vae-b200-full-gn-native-affine-r1
