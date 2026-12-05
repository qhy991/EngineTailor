# SPDX-License-Identifier: Apache-2.0
"""In-tree Qwen4-35B-A3B-FP8 native execution (no oMLX HTTP server).

Follows the Inkling-2 native engine architecture (``enginetailor/models/inkling2/native.py``):
* Vendors oMLX 0.8.2 ``mlx_vlm/models/qwen4_exp`` under ``vendor/`` so 100% of Qwen4
  model, cache, GDN, QSA, HC, and MTP code is under EngineTailor git control.
* Runs directly in-process under oMLX-bundled cpython-3.11 + ``framework-mlx-base``
  (MLX 0.32.4), eliminating HTTP/SSE/scheduler overhead and B2 server lifecycle issues.
* Verifies against the same content-addressed Frozen Golden Capture
  (``qwen4-capture.json``, 384 positions across e1k/e4k/e16k).
"""

from __future__ import annotations

import importlib
import json
import os
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Iterable, Sequence

APP_RESOURCES = Path("/Applications/oMLX.app/Contents/Resources")
APP_PYTHON = APP_RESOURCES / "Python"
VENDOR_MLX_VLM = Path(__file__).resolve().parent / "vendor" / "mlx_vlm"


def python_env() -> dict[str, str]:
    """Interpreter and paths providing mlx/mlx_vlm/omlx patches for native execution."""
    return {
        "PYTHONHOME": str(APP_PYTHON / "cpython-3.11"),
        "python": str(APP_PYTHON / "cpython-3.11" / "bin" / "python3"),
        "resources": str(APP_RESOURCES),
        "site_packages": str(APP_PYTHON / "framework-mlx-base" / "lib" / "python3.11" / "site-packages"),
    }


def ensure_vendor_registered() -> Path:
    """Prepend this repo vendor tree to ``mlx_vlm.__path__`` before qwen4_exp imports."""
    import mlx_vlm
    import mlx_vlm.models

    vendor_root = VENDOR_MLX_VLM.resolve()
    vendor_models = (vendor_root / "models").resolve()
    if str(vendor_root) not in mlx_vlm.__path__:
        mlx_vlm.__path__.insert(0, str(vendor_root))
    if str(vendor_models) not in mlx_vlm.models.__path__:
        mlx_vlm.models.__path__.insert(0, str(vendor_models))

    mod = importlib.import_module("mlx_vlm.models.qwen4_exp")
    loaded = Path(mod.__file__).resolve()
    if vendor_models not in loaded.parents:
        raise RuntimeError(
            f"mlx_vlm.models.qwen4_exp resolved to {loaded}, not repo vendor {vendor_models}"
        )
    return loaded


def _env_flag(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None or not raw.strip():
        return default
    return raw.strip().lower() not in {"0", "false", "no", "off"}


def load(
    model_dir: str | Path,
    *,
    ple_mode: str = "resident",
    mtp_enabled: bool | None = None,
    wide_projections: bool | None = None,
):
    """Load the vendored Qwen4-35B-A3B-FP8 model in-process; returns ``(lm, tokenizer, config)``."""
    import mlx.core as mx
    import mlx_vlm.utils as vlm_utils
    from mlx_lm.tokenizer_utils import load as load_tokenizer

    ensure_vendor_registered()

    from omlx.patches.mlx_vlm_qwen4_exp_compat import (
        apply_mlx_vlm_qwen4_exp_compat_patch,
        configure_qwen4_exp_runtime,
    )
    from omlx.patches.moe_gate_up_fusion import apply_moe_gate_up_fusion
    from omlx.patches.qwen35_fa256_attention import apply_qwen35_fa256_attention_patch
    from omlx.patches.qwen35_gdn_chunked import apply_qwen35_gdn_prefill_patch
    from omlx.patches.qwen35_gdn_prework import (
        apply_qwen35_gdn_prework_patch,
        configure_qwen4_decode,
    )
    from omlx.patches.qwen35_q4_mlp import (
        apply_qwen35_q4_mlp_patch,
        apply_qwen35_q4_prefill_linear_patch,
    )
    from omlx.patches.sdpa256_attention import apply_sdpa256_attention_patch
    from omlx.utils.model_loading import (
        expand_per_layer_quant_keys,
        maybe_apply_pre_load_patches,
    )

    path = Path(model_dir).expanduser().resolve()
    if not (path / "config.json").is_file():
        candidate = path / "Qwen4-35B-A3B-FP8"
        if (candidate / "config.json").is_file():
            path = candidate

    if mtp_enabled is None:
        mtp_enabled = _env_flag("QWEN4_MTP", False)
    if wide_projections is None:
        wide_projections = _env_flag("QWEN4_GDN_WIDE_PROJ", False)

    # Re-assert our vendor path stays at index 0 even after oMLX compat patch runs.
    apply_mlx_vlm_qwen4_exp_compat_patch()
    ensure_vendor_registered()
    maybe_apply_pre_load_patches(str(path), None, for_vlm=True)
    configure_qwen4_exp_runtime(str(path), mode=ple_mode, mtp_enabled=mtp_enabled)

    orig_load_config = vlm_utils.load_config

    def _expanded_load_config(model_path, **kwargs):
        return expand_per_layer_quant_keys(orig_load_config(model_path, **kwargs))

    vlm_utils.load_config = _expanded_load_config
    try:
        model = vlm_utils.load_model(path, lazy=True, strict=False)
    finally:
        vlm_utils.load_config = orig_load_config

    lm = model.language_model
    apply_moe_gate_up_fusion(lm)
    apply_sdpa256_attention_patch()
    apply_qwen35_fa256_attention_patch()
    configure_qwen4_decode(model, wide_projections=wide_projections)
    apply_qwen35_gdn_prework_patch()
    apply_qwen35_gdn_prefill_patch()
    apply_qwen35_q4_mlp_patch()
    apply_qwen35_q4_prefill_linear_patch(model)
    from omlx.patches.qwen35_moe_router import apply_qwen35_moe_router_patch
    from omlx.patches.qwen35_moe_routed_decode import apply_qwen35_moe_routed_decode_patch
    from omlx.patches.qwen35_moe_weighted_sum import apply_qwen35_moe_weighted_sum_patch
    apply_qwen35_moe_router_patch()
    apply_qwen35_moe_routed_decode_patch()
    apply_qwen35_moe_weighted_sum_patch()

    # Materialize weights once (warm resident).
    mx.eval(lm.parameters())
    if _env_flag("QWEN4_FAST_DECODE", True):
        from mlx_vlm.models.qwen4_exp.fast_decode import apply_fast_decode_opts
        apply_fast_decode_opts(lm)
    tokenizer = load_tokenizer(path)
    config = orig_load_config(path)
    return lm, tokenizer, config


def prompt_ids(tokenizer, config: dict, messages: Sequence[dict]) -> list[int]:
    """Render chat messages with the exact mlx_vlm qwen4_exp formatter oMLX uses."""
    from mlx_vlm.prompt_utils import apply_chat_template as vlm_apply_chat_template

    prompt_str = vlm_apply_chat_template(tokenizer, config, list(messages), num_images=0)
    return [int(t) for t in tokenizer.encode(prompt_str, add_special_tokens=False)]


def token_pieces(tokenizer, token_ids: Sequence[int]) -> list[str]:
    """Decode each generated token individually to match oMLX logprobs token strings."""
    pieces: list[str] = []
    for tid in token_ids:
        pieces.append(tokenizer.decode([int(tid)]))
    return pieces


@dataclass
class Generation:
    prompt_tokens: int
    tokens: list[int]
    pieces: list[str]
    text: str
    ttft_s: float
    decode_s: float
    peak_memory_gb: float
    step_ms: list[float] = field(default_factory=list)
    mtp_depth: int = 0
    mtp_accept_rate: float | None = None

    @property
    def tpot_ms(self) -> float:
        n = len(self.tokens) - 1
        return 1000.0 * self.decode_s / n if n > 0 else float("nan")


def _extract_logits(output):
    return output.logits if hasattr(output, "logits") else output


def generate(
    lm,
    tokenizer,
    ids: Sequence[int],
    max_tokens: int,
    *,
    prefill_step: int = 8192,
    pipelined: bool | None = None,
) -> Generation:
    """Greedy generation, ``max_tokens`` tokens, EOS ignored; fresh cache per call.

    When ``pipelined=True`` (Inkling-2 K+P transfer), uses 1-token async lookahead
    via ``mx.async_eval`` on the next sampled token id so CPU Python/graph build
    overlaps with Metal GPU execution of the current token.
    """
    import mlx.core as mx

    if pipelined is None:
        pipelined = _env_flag("QWEN4_PIPELINED", True)

    cache = lm.make_cache()
    prompt = mx.array([list(ids)])
    mx.reset_peak_memory()
    start = time.perf_counter()

    # Prefill prompt[:-1] in chunks of prefill_step (=8192, matching oMLX _QWEN4_WIDE_PREFILL_STEP),
    # then wrap QSAKVCache -> BatchQSAKVCache.merge([c]) for exact oMLX BatchGenerator parity.
    from mlx_vlm.models.qwen4_exp.language import BatchQSAKVCache, QSAKVCache

    n_prompt = prompt.shape[1]
    pos = 0
    while (n_prompt - 1) - pos > 0:
        end = min(pos + prefill_step, n_prompt - 1)
        lm(prompt[:, pos:end], cache=cache, skip_logits=True)
        mx.eval([c.state for c in cache])
        mx.clear_cache()
        pos = end

    if _env_flag("QWEN4_BATCH_CACHE", True):
        cache = [
            BatchQSAKVCache.merge([c]) if isinstance(c, QSAKVCache) else c
            for c in cache
        ]

    logits = _extract_logits(lm(prompt[:, -1:], cache=cache))
    y = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32).astype(mx.int32)

    out: list[int] = []
    step_ms: list[float] = []
    first_at: float | None = None

    if not pipelined:
        mx.eval(y)
        tok = int(y.item())
        out.append(tok)
        first_at = time.perf_counter()
        while len(out) < max_tokens:
            t0 = time.perf_counter()
            logits = _extract_logits(lm(mx.array([[tok]]), cache=cache))
            y = mx.argmax(logits[:, -1, :], axis=-1).astype(mx.int32)
            mx.eval(y)
            tok = int(y.item())
            out.append(tok)
            step_ms.append(1000.0 * (time.perf_counter() - t0))
    else:
        # True 1-token async lookahead (Inkling-2 native-decode-true-lookahead transfer):
        # Submit next step lazily via mx.async_eval(next_y) BEFORE synchronizing current y.item().
        mx.async_eval(y)
        for step_idx in range(max_tokens):
            t0 = time.perf_counter()
            next_y = None
            if step_idx + 1 < max_tokens:
                next_logits = _extract_logits(lm(y.reshape(1, 1), cache=cache))
                next_y = mx.argmax(next_logits[:, -1, :], axis=-1).astype(mx.int32)
                mx.async_eval(next_y)
            tok = int(y.item())
            now = time.perf_counter()
            out.append(tok)
            if first_at is None:
                first_at = now
            else:
                step_ms.append(1000.0 * (now - t0))
            if next_y is not None:
                y = next_y

    end = time.perf_counter()
    pieces = token_pieces(tokenizer, out)
    return Generation(
        prompt_tokens=n_prompt,
        tokens=out,
        pieces=pieces,
        text=tokenizer.decode(out),
        ttft_s=(first_at or end) - start,
        decode_s=end - (first_at or end),
        peak_memory_gb=mx.get_peak_memory() / (1024**3),
        step_ms=step_ms,
    )


def suite_windows() -> list[dict[str, object]]:
    """Load the frozen capture windows (same text & token counts as external gate)."""
    from enginetailor.models.qwen4 import contracts

    capture = contracts.load_capture()
    return contracts.build_windows(capture)


def build_messages(prompt_text: str) -> list[dict[str, str]]:
    from enginetailor.models.qwen4 import contracts

    return [
        {"role": "system", "content": contracts.SYSTEM_MESSAGE},
        {"role": "user", "content": contracts.USER_INSTRUCTION + prompt_text},
    ]
