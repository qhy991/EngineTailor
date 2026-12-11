---
id: resolve-the-call-site-before-the-kernel-whitelist
op: e2e.pipeline
technique: measurement-discipline
bottleneck: dispatch-fallback
hardware: applegpu_g16g (Apple M4) + Apple M1 Pro; MLX 0.31.2 / 0.32.3 / 0.32.4
regime: both — the deciding discriminator is which phase the call site forces (q_len<=8 decode vs q_len>8 prefill) on the same model
verdict: ANTI
effect: matching a config field against a vendor kernel whitelist produced 3 suspected coverage gaps on delivered targets and 0 of 3 survived call-site resolution — (a) "clef-flash9b decode head_dim 72 has no vector kernel": the 72 is vision_config (hidden 1152 / 16 heads), text_config.head_dim is 256 and is in BOTH the full and vector whitelists; (b) qwen-image21's 6 quantized-dispatch gaps: it never calls mx.quantized_matmul (7 custom-MSL GEMMs + 4 mx.dequantize); (c) clef's GDN shape whitelist: it never calls mx.fast.gated_delta_update (vendored mx.fast.metal_kernel MSL). The one gap that survived (SDPA head_dim 256 prefill with 8<T<2048) is worth <=0.19% suite wall / 0.62% worst single request on clef and <=0.10% on jev. Cost of the whole census: one config read plus ~6 greps, device_runs 0.
evidence: archive_only, gate NOT_RUN, device_runs 0 — no ms in the census was measured by it; shares are quoted from already-merged paper rounds (runs/clef-attention-direction-20261112/RESULT.md:66,97-102 and runs/jev-profile-r3/RESULT.md:215-221), dispatch is read from the MLX tag sources for the version each target pins. runs/mlx-coverage-gap-census-20261117/RESULT.md sections 2.4, 3 and 8.
source: runs/mlx-coverage-gap-census-20261117 (PR #482 + #484, issue #481)
date: 2026-11-17
model-scope: any
preconditions: a framework whose fast op dispatches on a shape/dtype whitelist (MLX mx.fast.*, sdpa/flash-attn backend selection, cuDNN/cuBLASLt heuristics, flashinfer JIT); a multi-module checkpoint (VLM, encoder-decoder, hybrid attention) OR a model whose engine ships its own kernels; you are pricing "shapes the vendor does not cover" rather than fixing a measured regression
failure-modes: reading a top-level config field when the value lives in a per-submodule block; assuming a submodule reachable in every request when it is gated (image-only, long-context-only, speculative-only); pricing a whitelist the live path never reaches; assuming one framework version per machine when each target pins its own; citing a tower's parameter as the decoder's in a write-up and letting a later round inherit it
code: enginetailor/models/clef_flash/vis009.py:create,create_vision; enginetailor/models/qwen_image21/engine.py; enginetailor/models/clef_flash/contract.py:MODEL,REVISION; enginetailor/models/clef_flash/snapshot_contract.py:ASSETS
---

# Resolve the call site before you match a shape against a kernel whitelist

## MECHANISM

A vendor whitelist is a predicate over **a call**, not over **a model**. It
reads a shape, a dtype, a sequence length and a mask kind — and every one of
those is fixed by *which call site* produced them, not by the checkpoint.
So a parameter lifted out of a config file, with no call site attached, cannot
be matched against the whitelist at all: you are comparing an unbound value to
a bound predicate and the answer is noise.

Three independent ways the binding goes wrong, all seen in one census:

**1. The field name is scoped to a submodule.** A multi-module checkpoint
repeats the same field names in each block. `clef-flash-4bit`'s `config.json`
has `vision_config.hidden_size 1152 / num_heads 16` → head dim **72**, and
`text_config.head_dim` → **256**. "The model's head_dim" is not a well-formed
quantity. Reading the wrong block answers a question nobody asked.

**2. The submodule pins the regime, which is the other half of the predicate.**
MLX's SDPA whitelists are split by `q_len`: the full-kernel list
(`q_len>8`) contains 72 and 80; the vector list (`q_len<=8`) does not. So
head dim 72 "has no decode kernel" — true, and **unreachable**, because the
only module with head dim 72 is the vision tower, which `engine.load` installs
at `model.backbone.vision_tower` and `Model.get_input_embeddings` invokes
**only for requests carrying images** (`vis009.py:6-8`), always over a token
block, i.e. always `q_len>8`. The tower cannot produce a `q_len<=8` call, so
the vector list is unreachable by construction, not by shape. A call site
constrains `q_len`, batch, mask kind and dtype just as firmly as it constrains
the head dim, and those are the predicate's other arguments.

**3. The whitelist only binds calls that reach it.** If the module ships its
own kernel, the vendor's predicate set is dead code for it. qwen-image21's
seven production GEMMs are `mx.fast.metal_kernel` with hand-written MSL plus
`mx.dequantize`, and the module calls `mx.quantized_matmul` **zero** times —
so all six `QuantizedMatmul::eval_gpu` dispatch gaps are irrelevant to it.
Clef's GDN layers go through `mlx_vlm`'s own `mx.fast.metal_kernel`
(`qwen3_5/gated_delta.py:109,540`), never `mx.fast.gated_delta_update`, so
MLX's `supported_gated_delta_shape` whitelist is irrelevant there too — and it
would have passed anyway, which is exactly why passing it proves nothing.

The economics are what make this worth a recipe. Each of these checks is one
grep or one config read. The thing they protect against is a round that prices
a nonexistent gap, or worse, a sentence like "a delivered target has been
running a no-kernel fallback" entering the record and being inherited.

## PROCEDURE — three questions, in this order, before the whitelist

Answer all three with a repo artifact and a line number. Only then match.

1. **Which call site?** Grep the vendor entry point on the live path, not the
   op name. `grep -rn "mx.quantized_matmul\|mx.fast.gated_delta_update" <module>`
   returning nothing is a finished answer: the whitelist does not apply.
   A hit gives you the file:line whose arguments you then read.
2. **Which submodule's parameter?** Read the nested config block, never the
   top level. Write the block name into the citation
   (`text_config.head_dim 256`, not `head_dim 256`) so the next reader cannot
   re-make the mistake from your own note.
3. **Which regime does that call site force?** Who calls the module, and for
   which requests? A module gated on images, on long context, on speculative
   decode or on a batch predicate cannot reach the whitelist branch keyed on
   the complementary condition. Check the registered workload too: both clef
   targets are named `-text-b1-4k` and `intake.json:121` says text-only, so
   the image path is not in the suite being priced at all.

Then, and only then: **4. which version?** The pin is per *target*, not per
machine — this repo had five MLX versions live at once, and 0.31.2's SDPA is
a different shape of object from 0.32.x (absent kernel vs present kernel that
a heuristic declines). Read the target's lock
(`delivery/requirements.lock.txt:23,26` → `mlx==0.32.3`) and then confirm the
installed `dist-info` matches it, because a lock is an intent and an
environment is a fact.

## GENERALIZATION — what to carry, not what happened

- **"Config field X = V" is not a finding; "call site F:L passes V for
  parameter P" is.** A write-up that states the first has not done the work.
- **A repeated field name across submodules is a naming hazard, and the
  hazard is one-directional:** the decoder's value is the one a reader assumes,
  so a tower's value quoted bare is always read as the decoder's.
- **A whitelist you pass proves as little as one you fail**, when the call
  never reaches it. Establish reachability first; the predicate is second.
- **"The machine has version V" is not a fact in a multi-target repo.**
  Targets pin; machines host.
- **Reachability is cheaper than pricing.** Do question 1 before any share
  arithmetic — a dead call site makes the whole share calculation moot, and
  costs one grep to find.

## GOTCHAS

- A census that answers "is this a gap?" with *yes* is the cheap outcome to
  get wrong, because nobody re-checks a gap that confirms the plan. Spend the
  three questions on the candidates you *want* to be real.
- `q_len>8` vs `q_len<=8` is MLX-specific, but every fast-attention stack has
  a prefill/decode split in its dispatch, and in all of them the splitting
  variable is set by the caller. Translate, don't copy the constant.
- When a suspected gap evaporates, the write-up still owes the reader the
  arithmetic for whatever *did* survive. Here one gap survived on both
  targets and it was the same one (SDPA head dim 256 prefill below the
  `q_len>=2048` escape), at 0.10–0.19% of suite wall — stated, then closed,
  rather than dropped because it was small.
- This recipe prices nothing and measures nothing. It only decides which
  candidates are worth pricing. Keep the gate as the sole acceptance authority.
- The third-party line numbers quoted above are **version-bound and outside
  the repo**: `mlx_vlm/models/qwen3_5/gated_delta.py:109,540`,
  `mlx_vlm/models/base.py:263-277,422`, `qwen3_5/language.py:893` at
  `mlx-vlm 0.7.4`, and MLX's SDPA dispatch at
  `mlx/backend/metal/scaled_dot_product_attention.cpp:749-754` (full list),
  `:773-779` (vector list), `:795` (`q_len x gqa <= 32`), `:837-906`
  (dispatch order) at tag `v0.32.3`. Re-resolve them against whatever the
  target pins before quoting them; the whole point of the recipe is that the
  pin is a per-target fact.
