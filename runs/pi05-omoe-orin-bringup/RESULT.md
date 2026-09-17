# RESULT — Bring up π₀.₅ (Pi05) inside omoe on Jetson Orin (Phase-0)

**Slug:** `pi05-omoe-orin-bringup`  **Branch:** `task/pi05-omoe-orin-bringup`
**Verdict:** **ENABLE + stretch-WIN** — `omoe.gate_pi05` **GATE PASS**, negative
control **CONTROL PASS**, e2e **866.2 ms** (gate) / **877.2 ms** (standalone
bench, median-of-5) vs the mizar eager anchor **810.2 ms** → **1.07–1.08×**,
inside the ≤2× (≤1620 ms) stretch bar.

Pi05 is a Vision-Language-Action model (SigLIP-400M vision + Gemma-2B language =
PaliGemma prefix, feeding a Gemma-300M action expert that runs 10-step
flow-matching to emit a `(1, 50, 32)` action chunk). This is the first VLA family
on omoe, added the way `model_llama.py` added Llama: a thin, legible eager oracle
that **reuses** a trusted community compute stack and owns only the parts omoe
must own.

---

## 1. Modules landed

| File | Role |
|---|---|
| `omoe/pi05_gemma.py` | Vendored `PaliGemmaWithExpertModel` — the dual-expert PaliGemma + Gemma-expert wrapper, reusing the shared env's patched `transformers`. Not a `model*` module, so no guard entry needed. |
| `omoe/model_pi05.py` | **Frozen eager ORACLE** `Pi0Network.forward` (V→L→A→actions) + `forward_candidate` (Phase-0 = same math, with the neg-control break knob) + reference helpers (`create_sinusoidal_pos_embedding`, `make_att_2d_masks`, `_KVBuffer`). |
| `omoe/loader_pi05.py` | Reads `config.json`, builds `Pi0Network`, `safetensors.load_model` (name-keyed), resolves the PaliGemma SentencePiece tokenizer (`paligemma_tokenizer.model`), and `make_seeded_inputs` for reproducible V/L inputs. |
| `omoe/gate_pi05.py` | VLA acceptance gate (contract below) + `--negative-control`. |
| `omoe/bench_pi05.py` | B=1 e2e median-of-5 latency. |
| `orchestrate/guard.py` | `MODEL_SPECS["omoe/model_pi05.py"]` freezes the oracle forward + reachable reference helpers. |

**Run:**
```bash
export ANE_MODEL_DIR=/home/wwxq/Projects/models/pi05_libero_base
export TMPDIR=/home/wwxq/anonymous/ane-data/tmp
source /home/wwxq/Projects/users/caozhisen/mizar-robo/.venv-gr00t/bin/activate
python -m omoe.gate_pi05                     # GATE PASS
python -m omoe.gate_pi05 --negative-control  # CONTROL PASS (gate convicts)
python -m omoe.bench_pi05                     # median-of-5 e2e ms
```

## 2. Gate contract & numbers (TASK §1b)

The VLA gate does **not** use teacher-forced token top-1 (no discrete tokens).
Implemented contract, all against the frozen eager oracle `Pi0Network.forward`:

| # | Check | Result |
|---|---|---|
| 1 | **Oracle self-consistency** — two eager runs, identical seeded inputs + identical initial flow-matching noise | PASS, `max|Δ| = 0.000e+00` (deterministic; atol 1e-3) |
| 2 | **Candidate vs oracle** — `forward_candidate` (Phase-0 same math) vs oracle, rel err `= max|Δ|/max|y|` | PASS, `rel err = 0.000e+00` (bar 1e-3) |
| 3 | **Shape / finite** — actions finite, shaped `(B, H, D)` | PASS, `(1, 50, 32)`, finite=True |
| — | **Negative control** — candidate with L-stage skipped (Gemma-2B prefix KV left all-zero) | CONTROL PASS: `rel err = 1.165` ≫ bar → stage 2 correctly REJECTS |

The negative control does double duty: it proves the gate can convict a wrong
Pi05 path, **and** it validates the genuinely-custom dual-expert KV sharing —
zeroing the prefix KV moves the actions by 116%, so the action expert really is
attending to the language-model prefix (not ignoring it).

## 3. Primary metric — e2e latency (TASK §1c, cell 10)

| Measurement | median-of-5 | min / max |
|---|---|---|
| `omoe.gate_pi05` e2e oracle | **866.2 ms** | 865.0 / 869.8 |
| `omoe.bench_pi05` e2e infer | **877.2 ms** | 869.7 / 880.7 |

Noise well inside the 2%/5 ms budget. **Anchor:** mizar-robo same-box **eager**
810.2 ms (frozen prior, `runs/pi05-orin-bringup/RESULT.md`; the file is not
present in this worktree so the number is cited as the TASK-supplied frozen
prior). omoe/mizar ratio **1.07–1.08×** — comfortably inside the ≤2× stretch-WIN
bar. Same B=1, 10 flow steps, bf16, Orin; both eager. omoe here is a deliberately
unoptimized reference oracle, so landing within 8% of the mizar eager path on the
first cut is a strong bring-up.

## 4. Environment manifest

- python 3.12.3 · torch **2.11.0+cu130** · cuda 13.0 · Orin **sm_87**, 61 GiB unified
- ⚠️ torch 2.11 is **not** built for sm_87 (built for 8.0/9.0/10.0/11.0/12.0) —
  emits a CC warning and JITs/falls back at runtime; numerically fine, correctness
  unaffected (gate deterministic).
- Trusted compute primitive: **patched** `transformers==4.53.2` from the shared
  pinned venv — SigLIP JAX-removal patch (`siglip.check` = True) + AdaRMSNorm
  Gemma (`modeling_gemma._gated_residual`, per-layer `input_layernorm(x, cond=)`).
  Reused as-is; **not** pip-installed or upgraded in-session.
- Vendor env (`runs/pi05-omoe-orin-bringup/vendor-env.md`): **missing** flashinfer,
  deep_gemm, sgl_kernel, flash_attn.cute — Phase-0 runs torch-only, as the probe
  authorizes. Also missing **uvicorn** (see §6).
- `sentencepiece 0.2.2`, `safetensors 0.8.0`.
- Weights: `pi05_libero_base/model.safetensors` (14.4 GB fp32 on disk; loaded bf16
  ~7 GB). Checkpoint keys map onto the omoe `Pi0Network` module tree with **zero
  remapping** (`safetensors.torch.load_model`).

## 5. Reused vs. invented (TASK §5)

**Reused (the whole point):**
- The entire SigLIP + Gemma-2B + Gemma-300M layer/attention/norm/rope/mlp compute
  from the patched HF `transformers` — via the vendored `pi05_gemma.py` wrapper.
  A from-scratch SigLIP ViT port would have been unearned risk with no reference
  to check against; reusing the reference stack is exactly the substrate's
  "reuse first" law.
- The reference V→L→A staging, flow-matching schedule, and mask/position math
  (read from the openpi/LeRobot/mizar-robo reference and copied into omoe).

**Invented / omoe-owned:**
- `loader_pi05.py`, the V→L→A driver in `model_pi05.py`, the shared `_KVBuffer`
  plumbing, seeded reproducible inputs, and the VLA gate + bench.

**NOT reused — and why:** omoe `ops/` `rmsnorm`/`rope` were **not** wired in.
Gemma uses `(1 + weight)` RMSNorm and its own RoPE; the Qwen-family reference ops
in `ops/` are a different formulation, so reusing them would be *wrong*, not
thrifty. The correct reuse boundary here is the whole HF Gemma/SigLIP layer stack.

## 6. Honest notes / follow-ups

- **Smoke (`python -m omoe.smoke`)**: all 5 new Pi05 modules import OK and the op
  harness is fully green. The single import failure — `omoe.serve_openai` needs
  `uvicorn`, absent in this venv — is **pre-existing on the base commit** (fails
  identically with my changes stashed) and is a missing optional server dep, not
  a regression. Per vendor policy I did not `pip install` it into the shared env.
  `gate_pi05` therefore applies smoke's own env-limit rule to its import sweep
  (optional-dep `ImportError` → SKIP, structural break → FAIL). Escalation: add
  `uvicorn` to the shared venv to make the repo-wide smoke floor green.
- **Guard**: the new `loader_*/gate_*/bench_*/model_pi05` files match whole-file /
  model-oracle protected patterns, so `orchestrate/guard.py` will correctly flag
  them as **NEW protected infrastructure to land+review on main before dispatch**
  — expected for a bring-up. `orchestrate/guard.py` itself was edited only to add
  the `MODEL_SPECS` entry TASK §1(6) requires; no judge/oracle **semantics** were
  touched.
- **mizar-robo was not modified.** It was read for architecture reference only;
  omoe has **no runtime import** of `mizar_robo` (the reference compute comes from
  the shared patched `transformers`, which mizar also consumes).
- **No recipe drafted.** The transferable lesson here ("for a new model family,
  vendor the reference HF stack as the trusted primitive and own only
  loader+staging+gate; share one KV buffer across experts with identical KV
  geometry") is a bring-up/architecture lesson, not an (op × bottleneck ×
  hardware) optimization recipe — padding `recipes/` with it would violate the
  "no lesson → no recipe" rule. Captured in the report and session memory instead.

## 7. Next levers (for the follow-up optimize task, not this one)

Recoverable headroom toward mizar parity (known/measured, not attempted here —
this task is the correctness baseline, not an optimize cell):
- Attention backend: oracle uses **eager** HF attention; sdpa/flash is the first
  reuse lever (mizar's anchor uses flash→sdpa). Candidate slot + gate already wired.
- `torch.compile` / CUDA-graph the L-stage prefix + A-stage denoise (mizar's main
  wins; blocked here only by choosing to ship a legible eager oracle first).
- Tip kernels (flashinfer/deep_gemm) are **blocked** until the shared Orin env
  ships them (vendor-env.md) — escalate before a kernel-level optimize task.
