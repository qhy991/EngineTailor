# Reuse Metal operators in a new target

The generated `base-metal` profile keeps the portable Llama example and adds a
function-organized library of retained Apple inference optimizations. Start at
the [library index](../metal-library/README.md). Model and backend names are filters;
they do not create parallel copies of an operator. Every entry identifies its
source symbols, input/state contract, dependencies, reuse readiness and evidence.
Nothing here transfers a previous model's correctness verdict or gain to a new target.

## Library organization

| Area | Contents |
|---|---|
| `metal-library/operators/` | Projection/quantization, normalization, RoPE, attention, gated recurrence, convolution and MLP/activation |
| `metal-library/execution/` | Graph compilation, KV/state ownership, speculative verification and prefill/frame/heterogeneous scheduling |
| `metal-library/reference/` | Original/external backend context and reports with missing candidate source |
| `metal-library/history/` | Original Git bytes of deliberately recovered historical implementations, stored as non-importable text |
| `metal-library/sources/` | Generated source-text views of maintained implementations and their context, bound to the profile's source commit |

`metal-library/catalog.json` is the authoring owner. Navigation is generated from
it. Code stays owned by its original maintained module or historical Git blob;
the source shelf is a text view rather than another runtime implementation.
The catalogue explicitly omits corpus-only definitions from mixed implementation
files. All other bytes remain unchanged; direct runtime files and historical
snapshots cannot use omissions. Lifecycle verification reconstructs each view
from the source commit and the reviewed catalogue.
The source-text suffix prevents accidental import of model-bound code and avoids
installing every model's MLX/Core ML dependency just to browse the library.

```bash
python -m orchestrate.metal_library list --group projection
python -m orchestrate.metal_library list --family minicpm
python -m orchestrate.metal_library list --backend msl
python -m orchestrate.metal_library show qwen3-qkv-projection-fusion
python -m orchestrate.metal_library source qwen3-qkv-projection-fusion \
  --path enginetailor/models/mlx/runner.py --symbol _fused_qkv_attention
```

`direct` is the independent callable subset. `adapt` includes coupled operators,
blocks and schedules with their original callers. `reference` includes retained
historical code or external runtime context. `evidence_only` has a real report but
no exact candidate source; the restored baseline is never substituted for it.

## Direct-call subset

The callable module is `enginetailor.models.d3lite.kernels`. Its package initializer
is inert, the module imports only the standard library until a callable needs
MLX, and its five `.metal` assets remain in the adjacent `native/` directory.
The complete d3-lite model is not installed as a runnable engine. Other d3-lite
mechanisms and reference helpers are available in the source-text catalogue.
Existing `NOTICE`, `LICENSE` and `licenses/Apache-2.0.txt` retain the source notices.

| Callable | Preserved input and state contract | Limit to check before reuse |
|---|---|---|
| `gated_delta` | B1 BF16 q/k/v/beta, FP32 gate and caller-owned state; returns BF16 output and FP32 final state | Dk is a multiple of 32; Dv is a multiple of 16 or 32 for the chosen layout; value heads are a multiple of key heads |
| `causal_conv` | BF16 `[1,L,C]` input and `[C,S,1]` weights; FP32 accumulation in original tap order | Zero history only; it does not implement cached decode convolution |
| `half_split_rope` | Float `[B,H,T,D]`, I32 `[B,T]` positions and FP32 inverse frequencies; partial rotary tail is retained | Half-split rotary only; this is not a complete multimodal multi-axis position implementation |
| `fused_prep` | BF16 contiguous q/k/v projection rows; convolution, SiLU, splitting and q/k normalization | Four convolution taps, the documented q/k/v layout and the original q scaling are required |

Read the callable docstrings and validation in `kernels.py` before binding an
operator. Importing the module or reading its assets does not compile it. A new
target can call these functions directly after installing its own pinned MLX
environment. Preserve the producer, layout, casts, state initialization and
consumer together; a matching final shape alone is insufficient.

The Metal profile does not force one MLX or Core ML version on every model.
Its `requirements.txt` remains the portable CPU rehearsal dependency set.
Backend API checks and target-local dependency pins belong to bring-up. This
profile's checks establish source closure, not a device-qualified operator menu.

## Find the relevant experience

The canonical [recipe index](../recipes/INDEX.md) remains shared by both profiles.
Use each recipe's preconditions, failure modes, transfer records and exact result
links. A recorded WIN is scoped to its source workload; a CONDITIONAL entry is
not a default selection.

| Question | Read first | Decision it informs |
|---|---|---|
| Does a fused norm or RoPE preserve the model's casts? | [Cross-backend parity](../recipes/cross-backend-norm-rope-cast-parity.md) | Find the first divergent boundary before replacing arithmetic |
| Can position-only work be prepared once? | [Position-table memoization](../recipes/parity-seam-table-memoization.md) | Separate invariant tables from request-dependent state |
| Which compilation boundary should be tested? | [Ordered-chain compilation](../recipes/compile-fusion-of-parity-mandated-seams.md) | Distinguish local seams, decoder blocks and complete steps |
| Can projection calls be batched without changing reductions? | [Spaced-row projection](../recipes/mlx-padded-batch-retains-m1-projection-reduction.md) | Check row layout and the actual reduction path |
| Should weight precision differ by phase? | [M-scoped Metal W8](../recipes/weight-only-w8-scoped-by-m-metal.md) | Keep quality, decode traffic and prefill cost separate |
| Would fewer launches improve the full request? | [Residual and norm fusion](../recipes/residual-add-norm-fusion.md) | Measure exposed cost under the production graph |
| Is a new MPP implementation legal on this SDK? | [Operand and scratch contract](../recipes/metal-mpp-cooperative-operand-contract.md) | Inspect installed APIs and scratch lifetime before tuning |

The existing measurement-design skill supplies `host_check.py`, A/A admission
power and paired statistics, plus its Metal reference. The additional
`skills/metal-profile-report/` supplies CPU parser tests and authorized collection
instructions. Discovery copies under `.agents/` and `.claude/` are projections of
that same canonical skill, maintained by `scripts/sync-skills.sh`.

Do not run shader capture, replay, compilation or model probes merely because
the tooling is present. Use the target's authorized budget, device owner and
shared locks. CPU `SUBSTRATE CHECK PASS` remains a Llama rehearsal result.

## Model-bound implementations are included

The catalogue includes Qwen3/MLX/M4, MiniCPM/DSpark, Clef GPU+ANE, d3-lite,
Qwen3-TTS, retained ASR MSL portfolios and Qwen-Image C011/fc25 mechanisms.
It covers weight packing and GEMM, norm/RoPE and numerical seams, recurrent
consumers, decoder blocks, full-step/frame compilation and stateful scheduling.
Jev original-path and llama.cpp external-backend entries identify baseline context
instead of claiming custom optimization wins.

For example, `mlx/fusion_kernels.py` needs runner fallback and table state, while
the TTS kernels need weight helpers and frame scheduling. Their code is now in
the reference projection with those constraints; coupling is not a reason to omit
an implementation from the library. Selecting it for a new target still requires
adapting its producer, casts, layout, state lifetime, dependencies and consumer.

Only code and source-context material are projected. Weights, real input suites,
frozen answers, raw measurements and launchers remain outside. In particular,
image collectors containing experiment prompts are evidence owners, not source
payload. Missing historical code remains explicitly missing. The source checker
requires newly discovered Apple-backend files to have a catalogue/support role
or an explicit exclusion, so future model optimizations do not silently disappear.

## Why there is one generator

An independent Metal generator and full copied inventory would make shared
verification and exclusions drift. The chosen design uses one common inventory,
`base-manifest.metal` for direct additions, and the catalogue for source-text
projections. Source views retain the original bytes except for explicitly named
corpus-only definitions. The lifecycle binds the catalogue and reconstructs every
view while checking the complete path union. Direct source and historical
snapshots remain byte-identical.
This makes the Metal workspace selectable without creating a second source or
recipe authority.
