# SPDX-License-Identifier: Apache-2.0
# Contains reference helpers derived from the openpi / LeRobot reference
# implementation (Apache-2.0), including `make_att_2d_masks`.
# Copyright 2025 Physical Intelligence and The HuggingFace Inc. team.
# See NOTICE.
"""π₀.₅ (Pi05) eager ORACLE for omoe — the new VLA model family on the substrate.

omoe was decoder-LLM shaped (Qwen3 / Qwen3.5 / Llama). Pi05 is a
Vision-Language-Action model: SigLIP-400M vision + Gemma-2B language (PaliGemma,
the **V**+**L** prefix) feeding a Gemma-300M action expert that runs
flow-matching denoising (the **A** stage) to emit a chunk of continuous robot
actions. This file is the frozen eager ORACLE — the obviously-correct reference
`forward` the Pi05 gate (`omoe.models.pi05.gate`) trusts. Never optimize it.

Design (mirrors `model_llama.py`'s "thin, legible vertical slice" intent):

  * The heavy Gemma/SigLIP compute is **reused** from the shared pinned env's
    patched `transformers==4.53.2` via the vendored `omoe.pi05_gemma`
    wrapper — the same reference stack openpi / LeRobot / mizar-robo use. omoe
    owns the loader, the V→L→A staging, the flow-matching loop, the KV plumbing
    and the gate; it does not import mizar-robo at runtime (mizar was read for
    architecture reference only and is never modified).
  * The dual-expert attention (the action expert attends to the prefix KV
    produced by the language model **plus** its own suffix keys) is the
    genuinely-custom part — both Gemma stacks have identical KV geometry
    (1 kv-head × head_dim 256 × 18 layers), so a single `_KVBuffer` is shared:
    the L-stage writes 968 prefix positions, each A-stage denoise step reads
    them and concatenates its own 50 suffix positions behind an explicit mask.
  * omoe `ops/` (rmsnorm/rope) are NOT reused here: Gemma uses `(1 + weight)`
    RMSNorm and its own RoPE, which differ from the Qwen-family reference ops;
    reusing them would be wrong, not thrifty. The reuse boundary is the whole
    HF Gemma/SigLIP layer stack instead.

Prefix layout (B=1, libero): 3 image views × 256 SigLIP tokens + 200 language
tokens = 968 prefix tokens. Output actions: (B, action_horizon=50, action_dim=32).
"""

from __future__ import annotations

import dataclasses
import math
import os

import torch
import torch.nn.functional as F
from torch import nn

from omoe.models.pi05.gemma import PaliGemmaWithExpertModel


# ---- small reference helpers (copied from the openpi/LeRobot reference) ---- #
def get_safe_dtype(target_dtype, device_type):
    """CPU can't do bf16 well; fall back to fp32. fp64 kept where requested."""
    if device_type == "cpu":
        if target_dtype == torch.bfloat16:
            return torch.float32
        if target_dtype == torch.float64:
            return torch.float64
    return target_dtype


def create_sinusoidal_pos_embedding(time, dimension, min_period, max_period, device="cpu"):
    """Sinusoidal timestep embedding for the flow-matching schedule (reference)."""
    if dimension % 2 != 0:
        raise ValueError(f"dimension ({dimension}) must be divisible by 2")
    if time.ndim != 1:
        raise ValueError("time tensor must be shape (batch_size,)")
    dtype = get_safe_dtype(torch.float64, device.type if hasattr(device, "type") else str(device))
    fraction = torch.linspace(0.0, 1.0, dimension // 2, dtype=dtype, device=device)
    period = min_period * (max_period / min_period) ** fraction
    scaling_factor = 1.0 / period * 2 * math.pi
    sin_input = scaling_factor[None, :] * time[:, None]
    return torch.cat([torch.sin(sin_input), torch.cos(sin_input)], dim=1)


@dataclasses.dataclass
class _GemmaConfig:
    width: int
    depth: int
    mlp_dim: int
    num_heads: int
    num_kv_heads: int
    head_dim: int


_GEMMA_CONFIGS = {
    "gemma_2b":   _GemmaConfig(2048, 18, 16384, 8, 1, 256),
    "gemma_300m": _GemmaConfig(1024, 18,  4096, 8, 1, 256),
    "dummy":      _GemmaConfig(  64,  4,   128, 8, 1,  16),
}


def _get_gemma_config(variant: str) -> _GemmaConfig:
    base = variant.removesuffix("_lora")
    if base not in _GEMMA_CONFIGS:
        raise ValueError(f"unknown gemma variant: {variant!r}. available: {list(_GEMMA_CONFIGS)}")
    return _GEMMA_CONFIGS[base]


def make_att_2d_masks(pad_masks, att_masks):
    """Block-causal 2D attention mask from a padding mask + a per-token att mask.

    A token attends to earlier tokens in the same attention block (cumsum of
    att_masks), gated by padding validity. Reference-faithful.
    """
    if att_masks.ndim != 2:
        raise ValueError(att_masks.ndim)
    if pad_masks.ndim != 2:
        raise ValueError(pad_masks.ndim)
    cumsum = torch.cumsum(att_masks, dim=1)
    att_2d_masks = cumsum[:, None, :] <= cumsum[:, :, None]
    pad_2d_masks = pad_masks[:, None, :] * pad_masks[:, :, None]
    return att_2d_masks & pad_2d_masks


class _KVBuffer:
    """Shared prefix/suffix KV store, duck-typed to the HF Cache interface.

    Both Gemma stacks have identical KV geometry, so one buffer serves both: the
    L-stage `update()`s the prefix KV, and each A-stage denoise step reads it
    (read-only, `use_cache=False`, so suffix keys are concatenated for the
    attention math but never persisted — the buffer stays prefix-only across all
    denoise steps). Eager reference; no CUDA-graph static-address marking.
    """

    def __init__(self, num_layers, num_kv_heads, head_dim, max_seq_len, device, dtype):
        self._max_seq_len = max_seq_len
        self._actual_seq_len = 0
        self.key_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]
        self.value_cache = [
            torch.zeros((1, num_kv_heads, max_seq_len, head_dim), device=device, dtype=dtype)
            for _ in range(num_layers)
        ]

    def get_seq_length(self, layer_idx: int = 0) -> int:
        return self._actual_seq_len

    def get_usable_length(self, new_seq_length: int, layer_idx: int = 0) -> int:
        return self._actual_seq_len

    def __getitem__(self, layer_idx: int):
        return self.key_cache[layer_idx], self.value_cache[layer_idx]

    def __len__(self) -> int:
        return len(self.key_cache)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        actual_seq_len = key_states.shape[2]
        self.key_cache[layer_idx][:, :, :actual_seq_len, :].copy_(key_states)
        self.value_cache[layer_idx][:, :, :actual_seq_len, :].copy_(value_states)
        if layer_idx == 0:
            self._actual_seq_len = actual_seq_len
        return (
            self.key_cache[layer_idx][:, :, :actual_seq_len, :],
            self.value_cache[layer_idx][:, :, :actual_seq_len, :],
        )


def _candidate_attn_impl():
    """Attention backend(s) for the CANDIDATE path, read from the environment.

    The eager→SDPA lever for this cell lives entirely on the candidate path so
    the frozen oracle `Pi0Network.forward` is never touched (it hard-sets
    ``_attn_implementation='eager'`` in ``__init__`` and does not consult this).

    Returns ``(lm_impl, ex_impl)`` — the backend for the L-stage Gemma-2B prefix
    (``lm``) and the A-stage Gemma-300M denoise expert (``ex``) independently, so
    a subset of the two attention stages can be swapped:

      * ``$ANE_PI05_ATTN``   — default for BOTH stages (back-compat). Default
        ``sdpa`` after owner recalibration 2026-07-23 (bar 5e-3). Set to
        ``eager`` to force Phase-0 identity (candidate == oracle math).
      * ``$ANE_PI05_ATTN_L`` — override the L-stage (prefill) backend only.
      * ``$ANE_PI05_ATTN_A`` — override the A-stage (denoise) backend only.

    ``sdpa`` routes that stage's Gemma attention through torch
    ``F.scaled_dot_product_attention``. On this box (Orin sm_87, head_dim 256,
    additive block mask, GQA 8:1) FLASH and cuDNN SDPA kernels are unavailable,
    so SDPA dispatches to the **mem-efficient** backend — measured ~4.8x
    (prefill) / ~3.5x (denoise) faster than the eager fp32 math per attention
    call (scratch/probe_sdpa_backends.py). Owner-accepted: sdpa-both clears
    `omoe.models.pi05.gate` at AGREE_RELERR_BAR=8e-3 (owner 2026-07-24; SDPA class
    ~4.4e-3, compiled-A fusion class ~7.8e-3) and wins
    −42.8 ms / 4.8% vs the eager tip — see RESULT.md.
    """
    import os  # local: keep module-level bindings byte-identical for the guard
    default = os.environ.get("ANE_PI05_ATTN", "sdpa").strip().lower()
    lm = os.environ.get("ANE_PI05_ATTN_L", default).strip().lower()
    ex = os.environ.get("ANE_PI05_ATTN_A", default).strip().lower()
    # flashinfer is an L-stage-only backend (Gemma-2B prefill, head_dim 256 on
    # sm_87 via a vendored/path-pinned FlashInfer build; see
    # backends/pi05_flashinfer_attn.py). It is opaque to torch.compile, so it is
    # only wired on the eager L-prefill; the A-stage denoise expert has no
    # flashinfer path. Registering here is idempotent + cheap.
    if lm == "flashinfer":
        from omoe.backends.pi05_flashinfer_attn import register_flashinfer_attention
        if not register_flashinfer_attention():
            raise RuntimeError(
                "ANE_PI05_ATTN_L=flashinfer but flashinfer is unavailable "
                "(set ANE_FLASHINFER_SITE to a pinned sm_87 build).")
    if lm not in ("eager", "sdpa", "flashinfer"):
        raise ValueError(f"ANE_PI05_ATTN_L={lm!r} not in {{'eager','sdpa','flashinfer'}}")
    if ex not in ("eager", "sdpa"):
        raise ValueError(f"ANE_PI05_ATTN_A={ex!r} not in {{'eager','sdpa'}}")
    return lm, ex


class Pi0Network(nn.Module):
    """Eager π₀.₅ network. `forward` is the frozen oracle (V→L→A→actions).

    Parameter tree matches the released checkpoint exactly, so
    `safetensors.torch.load_model(net, path)` loads with no key remapping.
    """

    def __init__(self, action_dim=32, action_horizon=50,
                 paligemma_variant="gemma_2b", action_expert_variant="gemma_300m",
                 torch_dtype=torch.bfloat16):
        super().__init__()
        self.action_dim = action_dim
        self.action_horizon = action_horizon
        self.paligemma_variant = paligemma_variant
        self.action_expert_variant = action_expert_variant
        self._torch_dtype = torch_dtype

        paligemma_config = _get_gemma_config(paligemma_variant)
        action_expert_config = _get_gemma_config(action_expert_variant)

        precision = "bfloat16" if torch_dtype == torch.bfloat16 else "float32"
        self.paligemma_with_expert = PaliGemmaWithExpertModel(
            paligemma_config, action_expert_config,
            use_adarms=[False, True], precision=precision,
        )

        self.action_in_proj = nn.Linear(action_dim, action_expert_config.width)
        self.action_out_proj = nn.Linear(action_expert_config.width, action_dim)
        self.time_mlp_in = nn.Linear(action_expert_config.width, action_expert_config.width)
        self.time_mlp_out = nn.Linear(action_expert_config.width, action_expert_config.width)

        torch.set_float32_matmul_precision("high")

        # Oracle uses explicit (eager) attention for determinism/legibility.
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = "eager"
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = "eager"

    # ---- masks / positions -------------------------------------------------- #
    def _prepare_attention_masks_4d(self, att_2d_masks):
        att_2d_masks_4d = att_2d_masks[:, None, :, :]
        return torch.where(att_2d_masks_4d, 0.0, -2.3819763e38).to(self._torch_dtype)

    def sample_noise(self, shape, device, generator=None):
        return torch.normal(mean=0.0, std=1.0, size=shape, dtype=self._torch_dtype,
                            device=device, generator=generator)

    # ---- V-stage: embed images + language ----------------------------------- #
    def embed_prefix(self, images, img_masks, lang_tokens, lang_masks):
        embs, pad_masks, att_masks = [], [], []
        bsize = images[0].shape[0]
        stacked = torch.cat(images, dim=0)                              # [N*B, C, H, W]
        all_img_embs = self.paligemma_with_expert.embed_image(stacked)  # [N*B, tok, dim]
        img_emb_list = all_img_embs.split(bsize, dim=0)

        for img_emb, img_mask in zip(img_emb_list, img_masks, strict=True):
            num_img_embs = img_emb.shape[1]
            embs.append(img_emb)
            pad_masks.append(img_mask[:, None].expand(bsize, num_img_embs))
            att_masks += [0] * num_img_embs

        lang_emb = self.paligemma_with_expert.embed_language_tokens(lang_tokens)
        lang_emb = lang_emb * math.sqrt(lang_emb.shape[-1])
        embs.append(lang_emb)
        pad_masks.append(lang_masks)
        att_masks += [0] * lang_emb.shape[1]

        embs = torch.cat(embs, dim=1)
        pad_masks = torch.cat(pad_masks, dim=1)
        att_masks = torch.tensor(att_masks, dtype=torch.bool, device=pad_masks.device)
        att_masks = att_masks[None, :].expand(bsize, len(att_masks))
        return embs, pad_masks, att_masks

    # ---- A-stage: embed suffix (noisy actions + time) ----------------------- #
    def embed_suffix(self, noisy_actions, timestep):
        time_emb = create_sinusoidal_pos_embedding(
            timestep, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=timestep.device,
        ).type(dtype=timestep.dtype)
        action_emb = self.action_in_proj(noisy_actions)

        x = self.time_mlp_in(time_emb)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        adarms_cond = F.silu(x)

        bsize, action_time_dim = action_emb.shape[:2]
        pad_masks = torch.ones(bsize, action_time_dim, dtype=torch.bool, device=timestep.device)
        att_masks = torch.tensor([1] + [0] * (self.action_horizon - 1),
                                 dtype=torch.bool, device=action_emb.device)
        att_masks = att_masks[None, :].expand(bsize, self.action_horizon)
        return action_emb, pad_masks, att_masks, adarms_cond

    # ---- L-stage: Gemma-2B prefix forward (writes shared KV) ---------------- #
    def run_language_model_prefix(self, prefix_embs, attention_mask, position_ids, kv_buffer):
        lm_model = self.paligemma_with_expert.paligemma.language_model
        hidden_states = prefix_embs.to(self._torch_dtype)
        position_embeddings = lm_model.rotary_emb(hidden_states, position_ids)
        cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        for layer in lm_model.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=kv_buffer, use_cache=True, cache_position=cache_position,
                position_embeddings=position_embeddings,
            )[0]
        hidden_states, _ = lm_model.norm(hidden_states)
        return hidden_states

    # ---- A-stage: Gemma-300M expert forward (reads shared KV) --------------- #
    def run_action_expert_forward(self, suffix_embs, attention_mask, position_ids,
                                  kv_buffer, adarms_cond, position_embeddings):
        expert_model = self.paligemma_with_expert.gemma_expert.model
        hidden_states = suffix_embs.to(self._torch_dtype)
        cache_position = torch.arange(hidden_states.shape[1], device=hidden_states.device)
        for layer in expert_model.layers:
            hidden_states = layer(
                hidden_states, attention_mask=attention_mask, position_ids=position_ids,
                past_key_value=kv_buffer, use_cache=False, cache_position=cache_position,
                position_embeddings=position_embeddings, adarms_cond=adarms_cond,
            )[0]
        hidden_states, _ = expert_model.norm(hidden_states, cond=adarms_cond)
        return hidden_states

    def _denoise_cache(self, prefix_pad_masks, kv_buffer, ref_tensor):
        """Step-independent A-stage tensors (masks/positions/RoPE are constant
        across denoise steps because the suffix layout never changes)."""
        batch_size = prefix_pad_masks.shape[0]
        suffix_len = self.action_horizon
        kv_max_len = kv_buffer._max_seq_len
        actual_prefix_len = prefix_pad_masks.shape[1]
        if kv_max_len > actual_prefix_len:
            padding = torch.zeros(batch_size, kv_max_len - actual_prefix_len,
                                  dtype=prefix_pad_masks.dtype, device=prefix_pad_masks.device)
            prefix_pad_masks_ext = torch.cat([prefix_pad_masks, padding], dim=1)
        else:
            prefix_pad_masks_ext = prefix_pad_masks
        prefix_pad_2d = prefix_pad_masks_ext[:, None, :].expand(batch_size, suffix_len, kv_max_len)

        suffix_pad_masks = torch.ones(batch_size, suffix_len, dtype=torch.bool, device=prefix_pad_masks.device)
        suffix_att_masks = torch.zeros(suffix_len, dtype=torch.bool, device=prefix_pad_masks.device)
        suffix_att_masks[0] = True
        suffix_att_masks = suffix_att_masks[None, :].expand(batch_size, suffix_len)
        suffix_att_2d = make_att_2d_masks(suffix_pad_masks, suffix_att_masks)
        full_att_2d = torch.cat([prefix_pad_2d, suffix_att_2d], dim=2)

        prefix_offsets = torch.sum(prefix_pad_masks, dim=-1)[:, None]
        position_ids = prefix_offsets + torch.cumsum(suffix_pad_masks, dim=1) - 1
        full_att_2d_4d = self._prepare_attention_masks_4d(full_att_2d)

        expert_model = self.paligemma_with_expert.gemma_expert.model
        position_embeddings = expert_model.rotary_emb(ref_tensor.to(self._torch_dtype), position_ids)
        return full_att_2d_4d, position_ids, position_embeddings

    def _all_conds(self, num_steps, device):
        """Batch all timestep→AdaRMSNorm conditionings (one GEMM, not N)."""
        time_vals = torch.tensor([1.0 - i / num_steps for i in range(num_steps)],
                                 dtype=self._torch_dtype, device=device)
        all_time_embs = create_sinusoidal_pos_embedding(
            time_vals, self.action_in_proj.out_features,
            min_period=4e-3, max_period=4.0, device=device,
        ).type(dtype=self._torch_dtype)
        x = self.time_mlp_in(all_time_embs)
        x = F.silu(x)
        x = self.time_mlp_out(x)
        return F.silu(x)

    def denoise_step(self, kv_buffer, x_t, denoise_cache, adarms_cond):
        suffix_embs = self.action_in_proj(x_t)
        full_att_2d_4d, position_ids, position_embeddings = denoise_cache
        suffix_out = self.run_action_expert_forward(
            suffix_embs, full_att_2d_4d, position_ids, kv_buffer, adarms_cond, position_embeddings)
        suffix_out = suffix_out[:, -self.action_horizon:]
        return self.action_out_proj(suffix_out)

    # ---- ORACLE forward (THE correctness authority; never optimize) --------- #
    @torch.inference_mode()
    def forward(self, images, img_masks, lang_tokens, lang_masks, num_flow_steps=10, noise=None):
        """Eager V→L→A. Returns denoised actions (B, action_horizon, action_dim).

        `noise` (fixed seeded initial x_t) makes the run deterministic — the gate
        passes identical noise to two runs to prove self-consistency, and drives
        the negative control through the same path.
        """
        device = images[0].device
        bsize = images[0].shape[0]

        # V-stage
        prefix_embs, prefix_pad_masks, prefix_att_masks = self.embed_prefix(
            images, img_masks, lang_tokens, lang_masks)
        prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
        prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
        prefix_mask_4d = self._prepare_attention_masks_4d(prefix_att_2d)

        # L-stage: fill the shared prefix KV
        prefix_len = prefix_embs.shape[1]
        expert_cfg = _get_gemma_config(self.action_expert_variant)
        kv_buffer = _KVBuffer(
            num_layers=expert_cfg.depth, num_kv_heads=expert_cfg.num_kv_heads,
            head_dim=expert_cfg.head_dim, max_seq_len=prefix_len, device=device,
            dtype=self._torch_dtype)
        self.run_language_model_prefix(prefix_embs, prefix_mask_4d, prefix_position_ids, kv_buffer)

        # A-stage: flow-matching denoise
        actions_shape = (bsize, self.action_horizon, self.action_dim)
        x_t = noise.to(device=device, dtype=self._torch_dtype) if noise is not None \
            else self.sample_noise(actions_shape, device)
        denoise_cache = self._denoise_cache(prefix_pad_masks, kv_buffer, x_t)
        all_conds = self._all_conds(num_flow_steps, device)
        for step in range(num_flow_steps):
            v_t = self.denoise_step(kv_buffer, x_t, denoise_cache, all_conds[step:step + 1])
            x_t = x_t - v_t / num_flow_steps
        return x_t

    # ---- CANDIDATE forward (gate validates this vs the oracle) -------------- #
    @torch.inference_mode()
    def forward_candidate(self, images, img_masks, lang_tokens, lang_masks,
                          num_flow_steps=10, noise=None, break_stage=None):
        """Phase-0 candidate path — the SAME math as the oracle `forward`
        (`break_stage=None`), so the gate expects exact agreement. `break_stage`
        is the negative-control knob the gate uses to prove it can convict:

          * ``"skip_L"`` — skip the Gemma-2B prefix forward, leaving the shared
            KV all-zeros, so the action expert attends to garbage. Actions must
            then diverge from the oracle and the candidate-vs-oracle stage FAILS.
          * ``"zero_out"`` — zero the action output projection, collapsing every
            action to the bias; also must be convicted.

        The optimized Pi05 path ships two stacked levers on this slot:

          1. **Attention backend** via ``$ANE_PI05_ATTN{,_L,_A}`` (default
             ``sdpa`` after owner recalibration; see `_candidate_attn_impl`).
             Configs are flipped only for this call and restored in ``finally``.
          2. **CUDA-graph replay of the frozen denoise step** (default-ON on
             CUDA; see `omoe/graph_pi05.py`). Kill switch: ``ANE_PI05_GRAPH=0``
             → eager denoise loop. Negative-control / CPU always take the eager
             loop so the gate still convicts through the reference body.
        """
        device = images[0].device
        bsize = images[0].shape[0]

        # eager→SDPA lever: flip the CANDIDATE attention backend per stage,
        # restore after. lm = L-stage (Gemma-2B prefix), ex = A-stage expert.
        lm_impl, ex_impl = _candidate_attn_impl()
        lm_cfg = self.paligemma_with_expert.paligemma.language_model.config
        ex_cfg = self.paligemma_with_expert.gemma_expert.model.config
        _saved = (lm_cfg._attn_implementation, ex_cfg._attn_implementation)
        lm_cfg._attn_implementation = lm_impl
        ex_cfg._attn_implementation = ex_impl
        # omoe custom bf16 op lever (default-ON WIN; ANE_PI05_CUSTOM_OPS=off kills
        # it). Swaps the L-stage Gemma-2B down_proj to a Triton fp32-accumulate
        # GEMM that beats cuBLAS's slow bf16 large-K NT fallback on sm_87 (2.49x
        # microbench). When on, compile_stages() also drops A-fusion (bit-identical
        # manual A-graph) so the combined path stays gate-safe (relerr 5.86e-3);
        # net e2e 340.6 ms vs 383.9 tip (+11.2%). Candidate-only: modules are
        # restored in `finally` before the gate times / re-runs the frozen oracle.
        # Composes with the compiled L-prefix (the swap is a torch.library
        # custom_op) and the eager / A-graph paths. Negative-control / CPU keep the
        # reference body (maybe_custom_ops requires CUDA; the op falls to F.linear
        # off-CUDA and the L-stage is skipped under skip_L anyway).
        from omoe.backends.pi05_bf16_ops import maybe_custom_ops
        _cm = maybe_custom_ops(self)
        _cm.__enter__()
        _lq_cm = None  # L-W8A8 quant swap (entered after calibration, below)
        try:
            prefix_embs, prefix_pad_masks, prefix_att_masks = self._embed_prefix_candidate(
                images, img_masks, lang_tokens, lang_masks, device, break_stage)
            # Per-call orchestration cache (env-gated ANE_PI05_ORCH_CACHE, tip
            # default ON; kill =0): the block-causal prefix additive mask + position_ids are
            # INVARIANT for the fixed contract (functions of the padding pattern +
            # frozen shapes, not the pixels/tokens/noise), so build them ONCE and
            # reuse across calls as NORMAL tensors — which also lets the compile
            # entry skip its per-call clone. Faithful: keyed on an exact torch.equal
            # of the padding masks, so a changed pattern/shape rebuilds (never a
            # stale reuse). Kill switch OFF = rebuild-per-call (byte-identical tip).
            # See backends/pi05_orch_cache.py; negative-control rebuilds (cache OFF
            # for break_stage) so the gate still convicts through the reference glue.
            from omoe.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache
            _orch = get_orch_cache(self) if (orch_cache_enabled() and break_stage is None) else None
            if _orch is not None:
                prefix_mask_4d, prefix_position_ids = _orch.prefix(
                    self, prefix_pad_masks, prefix_att_masks)
            else:
                prefix_att_2d = make_att_2d_masks(prefix_pad_masks, prefix_att_masks)
                prefix_position_ids = torch.cumsum(prefix_pad_masks, dim=1) - 1
                prefix_mask_4d = self._prepare_attention_masks_4d(prefix_att_2d)

            prefix_len = prefix_embs.shape[1]
            expert_cfg = _get_gemma_config(self.action_expert_variant)

            # L-stage W8A8 SmoothQuant (env-gated ANE_PI05_QUANT_L, default OFF).
            # Calibrate the SmoothQuant scales ONCE (an eager L-prefix + hooks on
            # a throwaway KV), then swap the 18 Gemma-2B mlp modules for the fused
            # int8 W8A8 _QuantMLP for the duration of this candidate call — so they
            # trace inside the STAGES=LA inductor compile of the L-prefix (same seam
            # as the custom bf16 down op) and are restored in `finally`. Kill switch
            # / non-CUDA / negative-control keep the bf16 L path (reference math).
            # quant_l_mode() joins the compile signature so toggling rebuilds the
            # compiled L-prefix. See backends/pi05_quant_l.py.
            from omoe.backends.pi05_quant_l import (
                quant_l_enabled, ensure_l_quant_calibrated, install_quant_l)
            if quant_l_enabled() and break_stage is None and device.type == "cuda":
                try:
                    ensure_l_quant_calibrated(
                        self, prefix_embs, prefix_mask_4d, prefix_position_ids,
                        prefix_len, device)
                    _lq_cm = install_quant_l(self)
                    _lq_cm.__enter__()
                except Exception as exc:  # any calib/swap failure → bf16 L fallback
                    if os.environ.get("ANE_PI05_QUANT_L_STRICT", "0") == "1":
                        raise
                    _lq_cm = None
                    if not getattr(self, "_quant_l_warned", False):
                        print(f"[pi05] L-W8A8 quant unavailable, bf16 L fallback: "
                              f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
                        self._quant_l_warned = True

            # torch.compile (inductor) path — default-OFF kill switch
            # ANE_PI05_COMPILE (see omoe/compile_pi05.py). Drives the FROZEN
            # L-prefix / denoise-step through inductor fusion; the L-prefix is the
            # ~66%-of-wall lever the manual graph could not reach (compute-bound to
            # launch overhead, but fusible). Takes precedence over the A-graph when
            # enabled; falls back cleanly on any compile/capture failure. Only the
            # normal path on CUDA takes it; negative-control / CPU use the eager
            # body so the gate still convicts.
            from omoe.models.pi05.compile import compile_enabled
            use_compile = (
                break_stage is None
                and device.type == "cuda"
                and compile_enabled()
            )
            if use_compile:
                try:
                    return self._denoise_compile_forward(
                        prefix_embs, prefix_pad_masks, prefix_mask_4d,
                        prefix_position_ids, prefix_len, num_flow_steps, noise,
                        device, bsize)
                except Exception as exc:  # unsupported compile → clean fallback
                    if os.environ.get("ANE_PI05_COMPILE_STRICT", "0") == "1":
                        raise
                    self._pi05_compiled = None
                    if not getattr(self, "_compile_warned", False):
                        print(f"[pi05] torch.compile path unavailable, falling back: "
                              f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
                        self._compile_warned = True

            # CUDA-graph denoise (default-ON; ANE_PI05_GRAPH=0 kills it). Only the
            # normal path on CUDA replays the graph; negative-control / CPU fall
            # through to the eager reference loop below.
            use_graph = (
                break_stage is None
                and device.type == "cuda"
                and os.environ.get("ANE_PI05_GRAPH", "1") != "0"
            )
            if use_graph:
                try:
                    return self._denoise_graph_forward(
                        prefix_embs, prefix_pad_masks, prefix_mask_4d,
                        prefix_position_ids, prefix_len, num_flow_steps, noise,
                        device, bsize)
                except Exception as exc:  # capture unsupported → clean eager fallback
                    if os.environ.get("ANE_PI05_GRAPH_STRICT", "0") == "1":
                        raise
                    self._denoise_graph = None
                    if not getattr(self, "_graph_warned", False):
                        print(f"[pi05] CUDA-graph denoise unavailable, eager fallback: "
                              f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
                        self._graph_warned = True

            kv_buffer = _KVBuffer(
                num_layers=expert_cfg.depth, num_kv_heads=expert_cfg.num_kv_heads,
                head_dim=expert_cfg.head_dim, max_seq_len=prefix_len, device=device,
                dtype=self._torch_dtype)
            if break_stage != "skip_L":  # negative control skips the L-stage
                self.run_language_model_prefix(prefix_embs, prefix_mask_4d, prefix_position_ids, kv_buffer)

            actions_shape = (bsize, self.action_horizon, self.action_dim)
            x_t = noise.to(device=device, dtype=self._torch_dtype) if noise is not None \
                else self.sample_noise(actions_shape, device)
            denoise_cache = self._denoise_cache(prefix_pad_masks, kv_buffer, x_t)
            all_conds = self._all_conds(num_flow_steps, device)
            for step in range(num_flow_steps):
                v_t = self.denoise_step(kv_buffer, x_t, denoise_cache, all_conds[step:step + 1])
                x_t = x_t - v_t / num_flow_steps
            if break_stage == "zero_out":
                x_t = torch.zeros_like(x_t)
            return x_t
        finally:
            _cm.__exit__(None, None, None)
            if _lq_cm is not None:
                _lq_cm.__exit__(None, None, None)
            lm_cfg._attn_implementation, ex_cfg._attn_implementation = _saved

    # ---- V-stage compile helper (candidate slot; oracle `embed_prefix` frozen) #
    def _embed_prefix_candidate(self, images, img_masks, lang_tokens, lang_masks,
                                device, break_stage):
        """Return `embed_prefix` (SigLIP vision + language embed, the V-stage),
        inductor-compiled when ``"V" in ANE_PI05_COMPILE_STAGES`` and the compile
        path is live. The V-stage is the last eager stage (~49 ms / ~13% of the
        383.9 ms tip); compiling it fuses the SigLIP norms/activations the eager
        path launches unfused. Negative-control / CPU take the eager oracle so the
        gate still convicts. Falls back cleanly on any compile failure (unless
        ``ANE_PI05_COMPILE_STRICT=1``)."""
        from omoe.models.pi05.compile import compile_enabled, compile_stages
        v_active = (
            break_stage is None
            and device.type == "cuda"
            and compile_enabled()
            and "V" in compile_stages()
        )
        if not v_active:
            return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)
        try:
            return self._embed_prefix_compiled(images, img_masks, lang_tokens, lang_masks)
        except Exception as exc:  # unsupported compile → clean eager fallback
            if os.environ.get("ANE_PI05_COMPILE_STRICT", "0") == "1":
                raise
            self._v_compiled = None
            if not getattr(self, "_v_compile_warned", False):
                print(f"[pi05] torch.compile V-stage unavailable, eager fallback: "
                      f"{type(exc).__name__}: {str(exc).splitlines()[0][:100]}")
                self._v_compile_warned = True
            return self.embed_prefix(images, img_masks, lang_tokens, lang_masks)

    def _embed_prefix_compiled(self, images, img_masks, lang_tokens, lang_masks):
        """Inductor-compiled `embed_prefix`. Same grad-mode dance as
        `_denoise_compile_forward`: torch.compile cannot trace under
        `torch.inference_mode`, so re-enter `inference_mode(False)` + `no_grad()`
        and clone the inference-mode inputs to NORMAL tensors first. The compiled
        callable is persistent (reused across calls; rebuilt only when the V mode
        changes). ``fullgraph=False`` because `embed_prefix` builds the att-mask
        list in Python (graph-broken glue) around the SigLIP/embed compute.
        VERDICT: see runs/pi05-omoe-orin-compile-v-fullgraph/RESULT.md."""
        v_mode = os.environ.get("ANE_PI05_COMPILE_VMODE", "default").strip()
        sig = (v_mode,)
        with torch.inference_mode(False), torch.no_grad():
            c = getattr(self, "_v_compiled", None)
            if c is None or getattr(self, "_v_compiled_sig", None) != sig:
                c = torch.compile(self.embed_prefix, mode=v_mode,
                                  dynamic=False, fullgraph=False)
                self._v_compiled = c
                self._v_compiled_sig = sig
            imgs = [im.clone() for im in images]
            imms = [m.clone() for m in img_masks]
            lt = lang_tokens.clone()
            lm = lang_masks.clone()
            pe, ppm, pam = c(imgs, imms, lt, lm)
            return pe.clone(), ppm.clone(), pam.clone()

    # ---- CUDA-graph denoise helper (candidate slot; oracle `forward` frozen) - #
    def _denoise_graph_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d,
                               prefix_position_ids, prefix_len, num_flow_steps,
                               noise, device, bsize):
        """Persistent-graph twin of the eager denoise loop. Reuses one persistent
        shared KV buffer (refilled in place by the L-prefix each call) and a
        persistent denoise-cache, so a single captured graph replays every step of
        every call. Bit-identical to the non-graph loop at the same attn backend.
        """
        from omoe.models.pi05.graph import Pi05DenoiseGraph
        g = getattr(self, "_denoise_graph", None)
        if g is None or g.prefix_len != prefix_len or g.dtype != self._torch_dtype:
            g = Pi05DenoiseGraph(self, prefix_len, device, self._torch_dtype)
            self._denoise_graph = g
        # Refill the persistent shared KV in place (L-prefix, fixed address).
        self.run_language_model_prefix(prefix_embs, prefix_mask_4d,
                                       prefix_position_ids, g.kv)
        actions_shape = (bsize, self.action_horizon, self.action_dim)
        x_t = noise.to(device=device, dtype=self._torch_dtype) if noise is not None \
            else self.sample_noise(actions_shape, device)
        # Orchestration cache (ANE_PI05_ORCH_CACHE, tip default ON): the A-stage
        # denoise cache (masks/positions/RoPE) + Euler-schedule all_conds are
        # invariant → build once, reuse; skip the refresh copy once this graph's
        # persistent buffers already hold the (constant) values.
        from omoe.backends.pi05_orch_cache import orch_cache_enabled, get_orch_cache
        _orch = get_orch_cache(self) if orch_cache_enabled() else None
        if _orch is not None:
            denoise_cache, all_conds = _orch.denoise(
                self, prefix_pad_masks, g.kv, x_t, num_flow_steps)
            if _orch.needs_refresh(g):
                g.refresh_denoise_cache(denoise_cache)
                _orch.mark_refreshed(g)
        else:
            denoise_cache = self._denoise_cache(prefix_pad_masks, g.kv, x_t)
            g.refresh_denoise_cache(denoise_cache)
            all_conds = self._all_conds(num_flow_steps, device)
        g.ensure_captured(x_t, all_conds[0:1], all_conds)
        return g.run(x_t, all_conds, num_flow_steps)

    # ---- torch.compile denoise helper (candidate slot; oracle frozen) ------- #
    def _denoise_compile_forward(self, prefix_embs, prefix_pad_masks, prefix_mask_4d,
                                 prefix_position_ids, prefix_len, num_flow_steps,
                                 noise, device, bsize):
        """Inductor-compiled twin of the candidate forward (see omoe/compile_pi05.py).

        torch.compile cannot trace this Gemma stack under `torch.inference_mode`
        ("Inference tensors cannot be saved for backward"), so this re-enters
        `inference_mode(False)` + `no_grad()` and clones the (inference-mode)
        inputs to NORMAL tensors before handing them to the compiled callables;
        the persistent KV / denoise-cache the compiled path allocates are likewise
        normal tensors. Reuses one `Pi05Compiled` per (prefix_len, dtype, stages,
        modes) — rebuilt only when that signature changes.
        """
        from omoe.models.pi05.compile import Pi05Compiled, compile_stages, compile_attn, compile_fullgraph
        stages = compile_stages()
        fg_l, fg_a = compile_fullgraph()
        l_mode = os.environ.get("ANE_PI05_COMPILE_LMODE", "default").strip()
        a_mode = os.environ.get("ANE_PI05_COMPILE_AMODE", "reduce-overhead").strip()
        # Compile-path attention: WIN defaults L=eager (fusion-only drift, fast),
        # A=sdpa (fast bit-identical graph). Overrides the sdpa-both that
        # forward_candidate set from _candidate_attn_impl; the caller's `finally`
        # restores the frozen oracle 'eager' values, so nothing leaks.
        l_attn, a_attn = compile_attn()
        # flashinfer L attention is an opaque custom op → it cannot live inside
        # the inductor-compiled L-prefix (graph break / untraceable plan()). When
        # selected, register the HF backend and DROP "L" from the compiled stages
        # so run_language_model_prefix runs EAGER with flashinfer attention (the
        # A-stage graph/compile is untouched). This is the honest graph-coverage
        # tradeoff: a 1.5× attn kernel bought at the cost of whole-L-prefix fusion
        # — see backends/pi05_flashinfer_attn.py + RESULT.md. Env-gated, default
        # OFF; kill-switch = ANE_PI05_ATTN_L=eager.
        if l_attn == "flashinfer":
            from omoe.backends.pi05_flashinfer_attn import register_flashinfer_attention
            if not register_flashinfer_attention():
                raise RuntimeError(
                    "ANE_PI05_ATTN_L=flashinfer but flashinfer is unavailable "
                    "(set ANE_FLASHINFER_SITE to a pinned sm_87 build).")
            stages = stages - {"L"}
        self.paligemma_with_expert.paligemma.language_model.config._attn_implementation = l_attn
        self.paligemma_with_expert.gemma_expert.model.config._attn_implementation = a_attn
        # Custom-op mode joins the compile signature: toggling ANE_PI05_CUSTOM_OPS
        # must rebuild Pi05Compiled so the L-prefix retraces with (or without) the
        # swapped Triton down_proj custom op baked into the inductor graph.
        from omoe.backends.pi05_bf16_ops import custom_ops_mode
        # L-W8A8 quant mode also joins the signature: toggling ANE_PI05_QUANT_L must
        # rebuild Pi05Compiled so the L-prefix retraces with (or without) the fused
        # int8 _QuantMLP swapped into the 18 Gemma-2B layers.
        from omoe.backends.pi05_quant_l import quant_l_mode
        sig = (prefix_len, self._torch_dtype, frozenset(stages), l_mode, a_mode,
               l_attn, a_attn, fg_l, fg_a, custom_ops_mode(), quant_l_mode())
        with torch.inference_mode(False), torch.no_grad():
            c = getattr(self, "_pi05_compiled", None)
            if c is None or getattr(self, "_pi05_compiled_sig", None) != sig:
                c = Pi05Compiled(self, prefix_len, device, self._torch_dtype,
                                 stages, l_mode, a_mode, fg_l, fg_a)
                self._pi05_compiled = c
                self._pi05_compiled_sig = sig
            # Clone the inference-mode inputs into normal tensors for compile.
            # Cached orchestration tensors (ANE_PI05_ORCH_CACHE) are already NORMAL
            # (built once under inference_mode(False)) → skip their per-call clone;
            # content-varying inputs (embs, noise) always clone.
            def _norm(t):
                return t if (t is None or not t.is_inference()) else t.clone()
            pe = prefix_embs.clone()
            ppm = _norm(prefix_pad_masks)
            pm4 = _norm(prefix_mask_4d)
            ppos = _norm(prefix_position_ids)
            nz = noise.clone() if noise is not None else None
            out = c.run(pe, ppm, pm4, ppos, num_flow_steps, nz, bsize,
                        self.action_horizon, self.action_dim)
            return out.clone()
