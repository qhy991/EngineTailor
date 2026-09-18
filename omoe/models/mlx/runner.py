"""Trusted MLX adapter shared by the Qwen3-0.6B Metal gate and benches.

The repository's PyTorch ``Qwen3.forward`` remains the reference oracle.  This
module is deliberately only an adapter around the public ``mlx-lm`` model and
cache APIs; it does not contain a second local model implementation.

MLX imports stay lazy so the repository-wide CPU smoke import sweep remains
portable to hosts where the optional Apple runtime is not installed.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib
import json
import math
import os
import platform
import statistics
import struct
import sys
import time
from collections import Counter
from dataclasses import asdict, dataclass
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any, Callable, Iterable, Sequence

DEFAULT_MODEL = "Qwen/Qwen3-0.6B"
DEFAULT_REVISION = "c1899de289a04d12100db370d81485cdf75e47ca"
DEFAULT_PROMPT_TOKENS = 512
DEFAULT_STEPS = 128
DEFAULT_MAX_CONTEXT = 2048
DEFAULT_WARMUP = 2
DEFAULT_REPEATS = 5
AGREE_THRESHOLD = 0.98
# The verified gemv candidate subsumes the memoized norm/RoPE seams and the
# gate/up projection fusion; the verified ``compile-seams`` candidate adds the
# order-preserving ``mx.compile`` of those two seams on top of it; the verified
# ``w8-scoped`` candidate adds weight-only W8 projections dispatched on M --
# quantized GEMV at M=1 decode, the same BF16 arithmetic at M>1 prefill.  Owner
# explicitly promotes the composition to the default MLX/Metal product path;
# ``public`` remains available as the comparison arm.
# It is carried by the *native* variant spec below, not by the external
# candidate staging protocol: the accepted default must never carry
# ``external_candidate_provenance``, or every product A/B fails closed on the
# harness's arm-A invariant.  ``gemv-projection`` (the first default's
# packaging), ``compile-seams`` and ``w8-scoped`` (each the packaging of a
# later default, and arm B of its own graduation A/B) stay registered as the
# equivalent external packagings for archived reproducibility.  The verified
# ``w8-lmhead`` candidate extends that scoped W8 lane with the tied
# embed_tokens/lm_head table -- the last large BF16 role -- and owner promotes
# the composition to the default MLX/Metal product path.  The verified
# ``metal-qk-norm-rope`` lane installs that accepted product verbatim and
# replaces only the eligible decode Q/K norm-to-RoPE seams with its fixed
# TG256 Metal call; it is the native default, while its environment kill switch
# restores the complete captured pre-candidate Attention path.
DEFAULT_MLX_VARIANT = "metal-qk-norm-rope"
SHORT_QKV_FUSE_MAX_CONTEXT = 128
ROPE_TABLE_ROW_GRANULARITY = 1024
SNAPSHOT_MANIFEST_ALGORITHM = "sha256-v1"
EXTERNAL_MLX_CANDIDATE_MODULES: dict[str, str] = {
    "gemv-projection": "omoe.models.mlx.candidate_gemv_projection",
    "fusion": "omoe.models.mlx.candidate_fusion",
    "attention-kv": "omoe.mlx_candidate_attention_kv",
    "compile-seams": "omoe.models.mlx.candidate_compile_seams",
    "w8-transformer": "omoe.models.mlx.candidate_w8_transformer",
    "w8-scoped": "omoe.models.mlx.candidate_w8_scoped",
    "w8-lmhead": "omoe.models.mlx.candidate_w8_lmhead",
}
EXTERNAL_MLX_CANDIDATE_PROTOCOL = "omoe.mlx_candidate.v1"

_SNAPSHOT_PATTERNS = (
    "*.json",
    "*.safetensors",
    "*.txt",
    "*.jinja",
)
_PROMPT_PREFIX = "<|im_start|>user\n"
_NO_THINK_ASSISTANT = (
    "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n"
)
_PROMPT_SUFFIX = (
    "\nBased on the context above, summarize the main engineering principles "
    "in three concise points. /no_think" + _NO_THINK_ASSISTANT
)
_CONTEXT_PARAGRAPHS = (
    "A useful inference benchmark fixes one model, one hardware target, and one "
    "workload before measuring. Batch size, prompt length, output length, "
    "precision, and the latency statistic are part of the claim rather than "
    "incidental settings.",
    "Correctness comes from a slow reference implementation whose semantics do "
    "not move when a faster backend is evaluated. Both implementations should "
    "receive the same reference-token trajectory so one rounding difference "
    "cannot turn into an unrelated cascade.",
    "Lazy execution requires an explicit evaluation trigger before a timer is "
    "trusted. Synchronization closes the measured interval, while compilation "
    "and cache warming belong in separately reported warm-up observations.",
    "Apple silicon uses unified memory, so allocator counters describe active, "
    "cached, and peak buffers but do not by themselves prove bandwidth, "
    "residency, or a kernel roofline. Those distinctions must remain visible in "
    "the report.",
    "A profile should name measured wall roles before proposing an optimization. "
    "Host graph construction, command scheduling, device execution, scalar "
    "control, and first-use compilation are different mechanisms even when a "
    "single synchronization call waits for several of them.",
    "Public backend APIs are preferred because their model support, cache "
    "semantics, and maintenance history are already exercised by a wider "
    "community. Custom kernels are justified only after evidence identifies a "
    "recoverable share that the public path cannot address.",
    "Raw samples, package versions, the immutable model revision, and hardware "
    "identity make a result reproducible. A median is useful for noisy latency "
    "data, but hiding individual samples would erase important calibration "
    "evidence.",
    "A negative control deliberately damages the candidate and must be rejected. "
    "It demonstrates that a green gate can distinguish a faithful backend from "
    "a corrupted one instead of merely printing success for every run.",
)


@dataclass(frozen=True)
class MlxWorkload:
    """The immutable workload named by ``.task-contract.json``."""

    model: str = DEFAULT_MODEL
    revision: str = DEFAULT_REVISION
    prompt_tokens: int = DEFAULT_PROMPT_TOKENS
    steps: int = DEFAULT_STEPS
    max_context: int = DEFAULT_MAX_CONTEXT

    def validate(self) -> "MlxWorkload":
        if not self.model:
            raise ValueError("model must not be empty")
        if not self.revision:
            raise ValueError("revision must not be empty")
        if self.prompt_tokens < 2:
            raise ValueError("prompt_tokens must be >= 2")
        if self.steps < 2:
            raise ValueError("steps must be >= 2")
        if self.max_context < self.prompt_tokens + self.steps:
            raise ValueError(
                "max_context must cover prompt_tokens + steps "
                f"({self.prompt_tokens} + {self.steps} > {self.max_context})"
            )
        return self

    @property
    def timed_decode_tokens(self) -> int:
        """Prefill emits output token 1; the remaining outputs are timed."""

        return self.steps - 1


@dataclass(frozen=True)
class Snapshot:
    repo: str
    requested_revision: str
    revision: str
    path: Path
    size_bytes: int
    manifest_sha256: str
    manifest_file_count: int
    identity_policy: str
    weight_dtypes: tuple[tuple[str, int, int], ...]

    @property
    def precision(self) -> str:
        """Validated storage precision for this BF16-only target."""

        return self.weight_dtypes[0][0]


@dataclass(frozen=True)
class Agreement:
    agree: int
    total: int
    threshold: float = AGREE_THRESHOLD

    @property
    def ratio(self) -> float:
        return self.agree / self.total if self.total else 0.0

    @property
    def passed(self) -> bool:
        return self.total > 0 and self.ratio >= self.threshold


@dataclass(frozen=True)
class SplitPrefillResult:
    """Full-prompt versus incrementally appended prefill equivalence.

    This does not claim cache cloning or one-prefix/many-branch cache reuse.
    Each case creates two independent sessions.
    """

    cases: int
    identical: int
    oracle_matches: int

    @property
    def passed(self) -> bool:
        return (
            self.cases > 0
            and self.identical == self.cases
            and self.oracle_matches == self.cases
        )


@dataclass(frozen=True)
class BenchmarkResult:
    samples_ms_per_token: tuple[float, ...]
    median_ms_per_token: float
    tokens_per_second: float
    peak_memory_bytes: int | None
    timed_decode_tokens: int
    warmup: int = DEFAULT_WARMUP

    def __post_init__(self) -> None:
        if len(self.samples_ms_per_token) != DEFAULT_REPEATS:
            raise ValueError(
                f"the task contract requires exactly {DEFAULT_REPEATS} samples"
            )
        if not all(math.isfinite(x) and x > 0 for x in self.samples_ms_per_token):
            raise ValueError("all timing samples must be finite and positive")
        expected_median = statistics.median(self.samples_ms_per_token)
        if not math.isclose(self.median_ms_per_token, expected_median, rel_tol=1e-12):
            raise ValueError("median_ms_per_token does not match the raw samples")
        if not math.isclose(
            self.tokens_per_second,
            1000.0 / self.median_ms_per_token,
            rel_tol=1e-12,
        ):
            raise ValueError("tokens_per_second does not match the median")
        if self.timed_decode_tokens < 1:
            raise ValueError("timed_decode_tokens must be positive")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class _VariantSpec:
    fuse_qkv: bool = False
    qkv_max_context: int | None = None
    fuse_gate_up: bool = False
    oracle_rmsnorm: bool = False
    oracle_rope: bool = False
    cache_rope_tables: bool = False
    cache_norm_weight: bool = False
    compile_seams: bool = False
    scoped_w8_projections: bool = False
    w8_lmhead_table: bool = False
    metal_qk_norm_rope: bool = False


def _variant_public() -> _VariantSpec:
    """VERDICT (MERGED): public mlx-lm Qwen3 with uniform oracle-ordered
    RMSNorm and RoPE seams.  The exact full gate held main at 126/128, repaired
    B4 62/64 -> 63/64 PASS, kept split-prefill 2/2 and Paris green, and the
    negative control convicted both paths.  Projections, attention, and cache
    semantics remain public and unchanged."""

    return _VariantSpec(oracle_rmsnorm=True, oracle_rope=True)


def _variant_public_baseline() -> _VariantSpec:
    """VERDICT (KEPT BASELINE): unmodified public mlx-lm Qwen3 scored main
    126/128 PASS but sequential B=4 62/64 = 96.875% FAIL.  It remains runnable
    as the frozen neutral comparison after the uniform seam remedy qualified."""

    return _VariantSpec()


def _variant_fused_qkv_all() -> _VariantSpec:
    """VERDICT (REJECTED): concatenate Q/K/V weights into the oracle-shaped
    BF16 GEMM at every context. Fixed-trajectory diagnostic moved batch 62/64
    -> 64/64 but main 126/128 -> 125/128 FAIL. Kept; no speed claim."""

    return _VariantSpec(fuse_qkv=True)


def _variant_fused_gate_up_all() -> _VariantSpec:
    """VERDICT (REJECTED): concatenate gate/up weights into one BF16 GEMM at
    every context. Fixed-trajectory diagnostic was unchanged from public:
    main 126/128 PASS, batch 62/64 FAIL. Kept; no speed claim."""

    return _VariantSpec(fuse_gate_up=True)


def _variant_fused_qkv_gate_up_all() -> _VariantSpec:
    """VERDICT (REJECTED): compose universal QKV and gate/up fusion. Fixed
    diagnostic matched QKV-only: main 125/128 FAIL, batch 64/64 PASS. Kept; no
    speed claim."""

    return _VariantSpec(fuse_qkv=True, fuse_gate_up=True)


def _variant_fused_qkv_short_context() -> _VariantSpec:
    """VERDICT (REJECTED): use oracle-shaped QKV BF16 projection only at total
    context <=128 after observing that public passed the long primary stage
    while universal QKV fusion passed the short batch stage. The composition
    passed main 126/128, sequential B=4 64/64, split-prefill 2/2, and Paris,
    but it is gate-tailored and therefore not a neutral trusted default. Kept
    runnable for a future pre-registered, held-out task; no speed claim."""

    return _VariantSpec(
        fuse_qkv=True,
        qkv_max_context=SHORT_QKV_FUSE_MAX_CONTEXT,
    )


def _variant_oracle_rmsnorm() -> _VariantSpec:
    """VERDICT (KEPT, NOT SELECTED): matching the oracle's RMSNorm cast
    boundary uniformly moved B4 62/64 -> 64/64 and held main at 126/128, but
    the held-out 512x16 slice moved 15/16 -> 14/16.  The norm+RoPE composition
    preserves that slice, so this standalone remedy remains default-OFF."""

    return _VariantSpec(oracle_rmsnorm=True)


def _variant_oracle_rope() -> _VariantSpec:
    """VERDICT (REJECTED): explicit oracle-ordered RoPE alone left main at
    126/128 and B4 at the failing 62/64, while boundary 128 moved 16/16 ->
    15/16.  Kept default-OFF; offset and cache update semantics were unchanged."""

    return _VariantSpec(oracle_rope=True)


def _variant_oracle_norm_rope() -> _VariantSpec:
    """VERDICT (KEPT ALIAS): explicit name for the operation-order composition
    selected by the public default.  Diagnostic e2e held main at 126/128,
    repaired B4 62/64 -> 63/64 PASS, and preserved every frozen public
    boundary-matrix count."""

    return _VariantSpec(oracle_rmsnorm=True, oracle_rope=True)


def _variant_cached_rope_tables() -> _VariantSpec:
    """VERDICT (KEPT, NOT GATED): memoize the public seams' RoPE cos/sin tables
    instead of rebuilding them on all 56 rope calls per model call.  Bit
    identical to ``_oracle_ordered_rope`` by the offset-sweep unit check, so it
    carries no numerical risk of its own.  Same-session relaxed A/B moved
    synchronized decode 16.428271 -> 15.489536 ms/token (-5.714%), i.e. nearly
    all of the ``cached-norm-rope`` composition's win.  It spent no gate of the
    task's two-positive budget; re-run the e2e before ever preferring it to the
    gated composition."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
    )


def _variant_cached_norm_weight() -> _VariantSpec:
    """VERDICT (KEPT, REJECTED AS A LEVER): memoize the public seams' RMSNorm
    FP32 weight cast.  Bit identical by unit check, but the cast is one cheap
    op against the norm's own FP32 reduction, so the same-session relaxed A/B
    moved decode only 16.428271 -> 16.386753 ms/token (-0.253%) against 0.100%
    measured session drift.  Kept runnable as the isolation that proves the
    RoPE table rebuild -- not the weight cast -- is the recoverable role."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_norm_weight=True,
    )


def _variant_cached_norm_rope() -> _VariantSpec:
    """VERDICT (KEPT, ARCHIVE-ONLY): compose both memoized public seams.  The
    unchanged gate reproduced every accepted ``public`` count -- teacher-forced
    126/128 = 98.438%, sequential B=4 63/64 = 98.438%, split-prefill 2/2,
    Paris -- and the negative control convicted it 0/128 and 0/64.  Its
    back-to-back gate timing moved 16.438178 -> 15.400977 ms/token (-6.310%);
    the separate bench A/B agreed at -5.996%.  This is a relaxed-host
    exploratory result on the synchronized ``MlxRunner`` path, NOT a product
    claim: the contract's stock ``generate_step`` denominator installs no
    variant and cannot be moved from this file.  Default stays ``public``."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
    )


def _variant_cached_norm_rope_gate_up() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``gemv-projection`` content -- both memoized public seams plus the fused
    gate/up MLP projection.  Identical computation, not a re-implementation:
    these flags drive ``_install_builtin_variant`` to install the runner's own
    ``_cached_weight_rmsnorm`` on the same norms (final + per-layer input/post/
    q/k), ``_cached_table_rope`` on the same per-layer RoPE instances, and
    ``_fused_gate_up_mlp`` on the same per-layer MLPs that
    ``omoe.mlx_candidate_gemv_projection.install`` patches.  None of the three
    calls invokes ``super()``, so stacking them over the oracle-ordered base
    (external arm) and installing them directly (this arm) compute the same
    values.  Exists so the accepted default is *native*: an external variant
    name carries ``external_candidate_provenance``, which
    ``omoe.models.mlx.bench_product_ab`` rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        fuse_gate_up=True,
    )


def _variant_cached_norm_rope_gate_up_compiled() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``compile-seams`` content -- the previous default's flags plus the
    order-preserving ``mx.compile`` of the two parity-mandated seams.

    Identical computation, not a re-implementation: ``compile_seams`` swaps the
    per-instance ``__call__`` from ``_cached_weight_rmsnorm`` /
    ``_cached_table_rope`` to ``_compiled_weight_rmsnorm`` /
    ``_compiled_table_rope``, which issue *the same ops on the same values in
    the same order* through ``mx.compile`` and delegate every memo fill (RoPE
    table growth, FP32 weight cast) back to those same runner calls.
    ``_assert_order_preserving`` proves the transcription bit-identical at
    install, at a decode and a prefill shape, for the 1024-wide and 128-wide
    norms and for RoPE -- so the oracle cast/order that repaired sequential B4
    62/64 -> 63/64 cannot silently drift.

    Measured on the archived candidate (branch ``task/mlx-compile-parity-seams``,
    ``59ad058``): 1748 -> 1071 non-view decode primitives/token (-677, -38.7%),
    median product block B/A 0.874252 = -12.575%, gate anchor unmoved, control
    convicted.  Disclosed accepted cost: peak MLX memory +~163 MiB from the
    compiled graph.  Exists so the accepted default is *native*: an external
    variant name carries ``external_candidate_provenance``, which
    ``omoe.models.mlx.bench_product_ab`` rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        fuse_gate_up=True,
        compile_seams=True,
    )


def _variant_cached_norm_rope_gate_up_compiled_w8_scoped() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``w8-scoped`` content -- the previous default's compiled seams plus
    weight-only W8 projections dispatched on M: the quantized GEMV at M=1
    decode, the previous default's own BF16 fused gate/up arithmetic at M>1
    prefill.

    Identical computation, not a re-implementation.  The seams are the same
    ``_compiled_weight_rmsnorm`` / ``_compiled_table_rope`` function objects the
    external module installs over its ``public`` base (neither calls
    ``super()``, so stacking them there and installing them directly here
    computes the same values), and every projection call, packing helper and
    install-time assertion is *imported from*
    ``omoe.mlx_candidate_w8_scoped`` by ``_install_scoped_w8_projections`` --
    same bits (8), same group size (64, affine), same quantized roles (q/k/v/o,
    the fused gate/up concat, down_proj) and the same ``M <= 1`` threshold.

    ``fuse_gate_up`` stays False on purpose: the scoped MLP call *is* the fused
    gate/up projection with its GEMM scoped by M, and it builds the same
    ``_omoe_gate_up_weight`` concat ``_fused_gate_up_mlp`` memoizes, so
    installing the unscoped call underneath would be shadowed dead code.

    Measured on the archived candidate (branch ``task/mlx-w8-scope-by-m``,
    ``a9f550b``): median product block B/A 0.812391 = -18.76% decode, TTFT back
    inside noise (+7.535 / +1.408 / -6.499 ms), gate anchor 126/128 and B4
    63/64 unmoved, control convicted.  Disclosed accepted cost: peak MLX memory
    +115.61 MB from holding both weight sets, which ``6890405`` converts from a
    STOP into an owner allowance.  Exists so the accepted default is *native*:
    an external variant name carries ``external_candidate_provenance`` and a
    static ``external_candidate`` manifest block, which ``omoe.models.mlx.bench_product``
    requires to be a dict and ``omoe.models.mlx.bench_product_ab`` requires to be
    absent on arm A -- a contradiction that blocked the product A/B for every
    MLX candidate while the default was carried by the staging protocol."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        compile_seams=True,
        scoped_w8_projections=True,
    )


def _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): the native packaging of the verified
    ``w8-lmhead`` content -- the previous default's scoped W8 projections plus
    the tied ``embed_tokens``/``lm_head`` table quantized to W8, the last large
    BF16 role on the scoped lane.

    Identical computation, not a re-implementation.  The scoped projections are
    the same native install as the previous default, and every value that
    decides the table quantization -- the bits (8), the affine group size (the
    scoped lane's), MLX's ``QuantizedEmbedding.from_embedding`` conversion and
    the install-time faithfulness assertions -- is *imported from*
    ``omoe.mlx_candidate_w8_lmhead`` by ``_install_w8_lmhead_table``.  The BF16
    table is released at install (one-way for the runner's lifetime), so the
    lane returns ~145.86 MB against the default it extends.

    The table is quantized at every M while the transformer roles stay scoped:
    on this target the tied projection is only ever evaluated at M=1 (both
    prefill paths take the final token through a one-token forward and MLX drops
    the un-evaluated M>1 ``as_linear`` graph), so the M>1 path is neither made
    slower nor less faithful.  TTFT is measured rather than argued.

    Measured on the archived candidate (branch ``task/mlx-w8-lmhead-land``,
    ``8b76bb8``): two independent paired A/B medians 0.891348 and 0.903283
    (5/5 negative blocks each), synchronized 11.934547 ms/token beating the
    wall-token anchor by -22.08%, gate 127/128 and sequential B4 64/64 --
    strictly better than the scoped lane it extends (126/128, 63/64).  Exists so
    the accepted default is *native*: an external variant name carries
    ``external_candidate_provenance``, which ``omoe.models.mlx.bench_product_ab``
    rejects on arm A by design."""

    return _VariantSpec(
        oracle_rmsnorm=True,
        oracle_rope=True,
        cache_rope_tables=True,
        cache_norm_weight=True,
        compile_seams=True,
        scoped_w8_projections=True,
        w8_lmhead_table=True,
    )


def _variant_metal_qk_norm_rope() -> _VariantSpec:
    """VERDICT (ACCEPTED DEFAULT): native packaging of the verified
    ``metal-qk-norm-rope`` lane.  Its installer composes the exact accepted
    W8/lm-head product and patches only the 28 Attention instances with the
    fixed TG256/head-dim-128 call.  The pre-graduation product draw measured
    9.198437 -> 7.960359 ms/token (B/A 0.865403), with all six paired blocks
    negative, 1.884% ratio CV, TTFT B/A 1.013112, request-e2e B/A 0.894029,
    gate 127/128 plus B4 64/64, and control 0/128 plus 0/64.  The exact trace
    cut 1046 -> 626 dispatches and preserved W8/SDPA/KV-copy counts.  The
    candidate module remains the single implementation; this native registry
    entry prevents accepted-default external-candidate provenance."""

    return _VariantSpec(metal_qk_norm_rope=True)


def _variant_external_public_base() -> _VariantSpec:
    """Neutral base for Owner-frozen external performance candidates.

    External candidates may deepen one performance role, but they start from
    the accepted public candidate's oracle-ordered RMSNorm and RoPE seams.
    """

    return _variant_public()


MLX_VARIANTS: dict[str, Callable[[], _VariantSpec]] = {
    "public": _variant_public,
    "public-baseline": _variant_public_baseline,
    "fused-qkv-all": _variant_fused_qkv_all,
    "fused-gate-up-all": _variant_fused_gate_up_all,
    "fused-qkv-gate-up-all": _variant_fused_qkv_gate_up_all,
    "fused-qkv-short-context": _variant_fused_qkv_short_context,
    "oracle-rmsnorm": _variant_oracle_rmsnorm,
    "oracle-rope": _variant_oracle_rope,
    "oracle-norm-rope": _variant_oracle_norm_rope,
    "cached-rope-tables": _variant_cached_rope_tables,
    "cached-norm-weight": _variant_cached_norm_weight,
    "cached-norm-rope": _variant_cached_norm_rope,
    "cached-norm-rope-gate-up": _variant_cached_norm_rope_gate_up,
    "cached-norm-rope-gate-up-compiled": (
        _variant_cached_norm_rope_gate_up_compiled
    ),
    "cached-norm-rope-gate-up-compiled-w8-scoped": (
        _variant_cached_norm_rope_gate_up_compiled_w8_scoped
    ),
    "cached-norm-rope-gate-up-compiled-w8-scoped-lmhead": (
        _variant_cached_norm_rope_gate_up_compiled_w8_scoped_lmhead
    ),
    "metal-qk-norm-rope": _variant_metal_qk_norm_rope,
    **{
        name: _variant_external_public_base
        for name in EXTERNAL_MLX_CANDIDATE_MODULES
    },
}


def add_workload_args(parser: argparse.ArgumentParser) -> argparse.ArgumentParser:
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--revision", default=DEFAULT_REVISION)
    parser.add_argument("--prompt-tokens", type=int, default=DEFAULT_PROMPT_TOKENS)
    parser.add_argument("--steps", type=int, default=DEFAULT_STEPS)
    parser.add_argument("--max-context", type=int, default=DEFAULT_MAX_CONTEXT)
    parser.add_argument(
        "--candidate-variant",
        "--mlx-variant",
        dest="mlx_variant",
        choices=tuple(MLX_VARIANTS),
        default=DEFAULT_MLX_VARIANT,
        help=(
            "candidate-only MLX implementation selected by a frozen task; "
            "does not alter reference prompts, trajectories, or thresholds "
            "(--mlx-variant is a compatibility alias)"
        ),
    )
    return parser


def workload_from_args(args: argparse.Namespace) -> MlxWorkload:
    return MlxWorkload(
        model=args.model,
        revision=args.revision,
        prompt_tokens=args.prompt_tokens,
        steps=args.steps,
        max_context=args.max_context,
    ).validate()


def _is_commit_revision(revision: str) -> bool:
    return len(revision) == 40 and all(c in "0123456789abcdef" for c in revision)


def _content_revision_digest(revision: str) -> str | None:
    prefix = "sha256:"
    if not revision.startswith(prefix):
        return None
    digest = revision[len(prefix) :]
    if len(digest) != 64 or any(c not in "0123456789abcdef" for c in digest):
        raise ValueError(
            "content-addressed revisions must be sha256:<64 lowercase hex digits>"
        )
    return digest


def _is_huggingface_cache_snapshot(path: Path, model: str) -> bool:
    expected_repo_dir = "models--" + model.replace("/", "--")
    return (
        path.parent.name == "snapshots"
        and path.parent.parent.name == expected_repo_dir
    )


def _snapshot_files(path: Path) -> tuple[Path, ...]:
    """Return exactly the top-level files a runtime snapshot may consume."""

    files = {
        item
        for pattern in _SNAPSHOT_PATTERNS
        for item in path.glob(pattern)
        if item.is_file()
    }
    return tuple(sorted(files, key=lambda item: item.name))


def _file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def snapshot_manifest(path: Path) -> tuple[str, tuple[tuple[str, int, str], ...]]:
    """Hash file names, sizes, and contents with a stable, documented policy."""

    root = path.resolve()
    rows = tuple(
        (item.name, item.stat().st_size, _file_sha256(item))
        for item in _snapshot_files(root)
    )
    digest = hashlib.sha256()
    digest.update(f"omoe-model-manifest:{SNAPSHOT_MANIFEST_ALGORITHM}\n".encode())
    for name, size, content_hash in rows:
        digest.update(
            json.dumps(
                [name, size, content_hash],
                ensure_ascii=True,
                separators=(",", ":"),
            ).encode()
        )
        digest.update(b"\n")
    return digest.hexdigest(), rows


def _safetensor_dtype_summary(
    paths: Sequence[Path],
) -> tuple[tuple[str, int, int], ...]:
    """Read safetensors headers without importing either model framework."""

    counts: Counter[str] = Counter()
    elements: Counter[str] = Counter()
    for path in paths:
        with path.open("rb") as stream:
            raw_length = stream.read(8)
            if len(raw_length) != 8:
                raise ValueError(f"invalid safetensors header in {path}")
            header_length = struct.unpack("<Q", raw_length)[0]
            if header_length > path.stat().st_size - 8:
                raise ValueError(f"invalid safetensors header length in {path}")
            try:
                header = json.loads(stream.read(header_length))
            except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                raise ValueError(f"invalid safetensors JSON header in {path}") from exc
        for name, tensor in header.items():
            if name == "__metadata__":
                continue
            dtype = str(tensor.get("dtype", "UNKNOWN"))
            shape = tensor.get("shape")
            if not isinstance(shape, list) or not all(
                isinstance(dimension, int) and dimension >= 0
                for dimension in shape
            ):
                raise ValueError(f"invalid tensor shape for {name!r} in {path}")
            counts[dtype] += 1
            elements[dtype] += math.prod(shape)
    return tuple(
        (dtype, counts[dtype], elements[dtype])
        for dtype in sorted(counts)
    )


def resolve_snapshot(model: str, revision: str = DEFAULT_REVISION) -> Snapshot:
    """Resolve and validate one immutable snapshot for both framework paths.

    Hugging Face/cache paths are accepted only when their 40-hex snapshot
    directory matches the requested commit. Arbitrary local directories must
    instead use ``sha256:<manifest>`` as the requested revision. This prevents
    a caller-provided revision string from being reported as if the directory
    had proved it.
    """

    source = os.environ.get("ANE_MODEL_DIR", "").strip() or model
    source_path = Path(source).expanduser()
    requested_content_digest = _content_revision_digest(revision)
    if source_path.is_dir():
        path = source_path.resolve()
    else:
        if source != model:
            raise ValueError(
                "ANE_MODEL_DIR names a different repository than --model: "
                f"{source!r} != {model!r}"
            )
        if not _is_commit_revision(revision):
            raise ValueError(
                "remote model resolution requires an immutable 40-hex commit "
                "revision"
            )
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                model,
                revision=revision,
                allow_patterns=list(_SNAPSHOT_PATTERNS),
            )
        ).resolve()

    required = ("config.json", "tokenizer.json")
    missing = [name for name in required if not (path / name).is_file()]
    weight_paths = tuple(sorted(path.glob("model*.safetensors")))
    if not weight_paths:
        missing.append("model*.safetensors")
    if missing:
        raise FileNotFoundError(f"incomplete model snapshot {path}: missing {missing}")

    manifest_sha256, manifest_rows = snapshot_manifest(path)
    if _is_commit_revision(revision):
        if (
            path.name != revision
            or not _is_huggingface_cache_snapshot(path, model)
        ):
            raise ValueError(
                "local/cache snapshot revision identity mismatch: requested "
                f"{revision}, path is {path}. A commit revision requires the "
                "matching Hugging Face cache layout; an arbitrary local "
                "directory must use --revision sha256:<manifest>. Computed "
                f"manifest is sha256:{manifest_sha256}"
            )
        resolved_revision = path.name
        identity_policy = "huggingface_commit_dirname+sha256-v1"
    elif requested_content_digest is not None:
        if manifest_sha256 != requested_content_digest:
            raise ValueError(
                "local snapshot manifest mismatch: requested "
                f"sha256:{requested_content_digest}, computed "
                f"sha256:{manifest_sha256}"
            )
        resolved_revision = revision
        identity_policy = "content_sha256-v1"
    else:
        raise ValueError(
            "revision must be an immutable 40-hex commit for a Hugging Face "
            "snapshot path or sha256:<manifest> for an arbitrary local directory"
        )

    weight_dtypes = _safetensor_dtype_summary(weight_paths)
    if not weight_dtypes:
        raise ValueError(f"snapshot contains no tensor entries: {path}")
    non_bf16 = [dtype for dtype, _count, _elements in weight_dtypes if dtype != "BF16"]
    if non_bf16:
        raise ValueError(
            "this trusted target requires BF16 safetensor weights; observed "
            f"dtypes={non_bf16} in {path}"
        )
    return Snapshot(
        repo=model,
        requested_revision=revision,
        revision=resolved_revision,
        path=path,
        size_bytes=sum(size for _name, size, _digest in manifest_rows),
        manifest_sha256=manifest_sha256,
        manifest_file_count=len(manifest_rows),
        identity_policy=identity_policy,
        weight_dtypes=weight_dtypes,
    )


def load_tokenizer(snapshot: Snapshot):
    """Load the exact raw tokenizer shared by oracle and candidate."""

    from tokenizers import Tokenizer

    return Tokenizer.from_file(str(snapshot.path / "tokenizer.json"))


def _encode(tokenizer: Any, text: str) -> list[int]:
    encoded = tokenizer.encode(text)
    ids = encoded.ids if hasattr(encoded, "ids") else encoded
    return [int(x) for x in ids]


def build_prompt_ids(tokenizer: Any, n_tokens: int, row: int = 0) -> list[int]:
    """Build an exact-length deterministic chat prompt ending in ``/no_think``.

    The prefix, filler, and suffix are tokenized separately so the final special
    token suffix is never truncated merely to hit the requested workload shape.
    Both runtimes consume this exact integer list, so tokenizer behavior cannot
    differ across frameworks.
    """

    prefix = _encode(tokenizer, _PROMPT_PREFIX)
    suffix = _encode(tokenizer, _PROMPT_SUFFIX)
    room = n_tokens - len(prefix) - len(suffix)
    if room < 1:
        raise ValueError(
            f"n_tokens={n_tokens} is too small for the Qwen chat/no_think envelope"
        )
    pivot = row % len(_CONTEXT_PARAGRAPHS)
    ordered = _CONTEXT_PARAGRAPHS[pivot:] + _CONTEXT_PARAGRAPHS[:pivot]
    pattern = _encode(tokenizer, "\n\n".join(ordered) + "\n\n")
    if not pattern:
        raise ValueError("tokenizer produced an empty filler")
    filler: list[int] = []
    offset = row % len(pattern)
    while len(filler) < room:
        rotated = pattern[offset:] + pattern[:offset]
        filler.extend(rotated)
        offset = (offset + 1) % len(pattern)
    ids = prefix + filler[:room] + suffix
    if len(ids) != n_tokens:
        raise AssertionError(f"prompt builder made {len(ids)} tokens, expected {n_tokens}")
    return ids


def build_no_think_chat_ids(tokenizer: Any, user_text: str) -> list[int]:
    """Official Qwen3 ``enable_thinking=False`` chat-template token sequence."""

    return _encode(
        tokenizer,
        f"{_PROMPT_PREFIX}{user_text} /no_think{_NO_THINK_ASSISTANT}",
    )


def build_split_prefill_cases(tokenizer: Any) -> tuple[list[int], list[list[int]]]:
    """Two full-vs-incremental prefill cases with a common token segment.

    The cases exercise chunk-boundary equivalence in independent sessions.
    They do not clone a populated cache or reuse it across suffix branches.
    """

    common = _encode(
        tokenizer,
        "<|im_start|>system\nYou are a concise factual assistant.<|im_end|>\n"
        "<|im_start|>user\nUse the shared context carefully: ",
    )
    suffixes = [
        _encode(
            tokenizer,
            "What is the capital of France? /no_think" + _NO_THINK_ASSISTANT,
        ),
        _encode(
            tokenizer,
            "What is two plus two? /no_think" + _NO_THINK_ASSISTANT,
        ),
    ]
    return common, suffixes


def package_versions() -> dict[str, str]:
    out: dict[str, str] = {}
    for name in (
        "torch",
        "mlx",
        "mlx-lm",
        "transformers",
        "tokenizers",
        "safetensors",
        "huggingface-hub",
    ):
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = "missing"
    return out


def _external_candidate_source_provenance(
    variant: str,
) -> dict[str, Any] | None:
    """Describe one pre-registered module without importing it.

    Candidate files are intentionally allowed to be absent on ``main``.  The
    selected worker adds exactly its pre-registered module; unselected modules
    must never become import-time dependencies of the trusted runner.
    """

    module_path = EXTERNAL_MLX_CANDIDATE_MODULES.get(variant)
    if module_path is None:
        return None
    module_name = module_path.rsplit(".", 1)[-1]
    source_path = Path(__file__).resolve().with_name(f"{module_name}.py")
    source_exists = source_path.is_file()
    return {
        "protocol": EXTERNAL_MLX_CANDIDATE_PROTOCOL,
        "module": module_path,
        "source_path": str(source_path),
        "source_exists": source_exists,
        "source_sha256": _file_sha256(source_path) if source_exists else None,
        "candidate_variant_attribute": "CANDIDATE_VARIANT",
        "candidate_variant_expected": variant,
        "install_entrypoint": "install(runner)",
        "install_return": "cleanup callable or None",
        # The base every external candidate is installed over is
        # ``_variant_external_public_base``, i.e. ``public`` -- NOT whichever
        # variant is currently the default.  Reading ``DEFAULT_MLX_VARIANT``
        # here silently mislabelled the block (and broke the frozen assertion in
        # tests/test_gate_mlx.py) the moment the default moved off ``public``.
        "base_variant": "public",
        "base_spec": {
            "oracle_rmsnorm": True,
            "oracle_rope": True,
        },
        "global_class_patch_allowed": False,
        "lazy_import": "only MlxRunner selected with this external variant imports it",
    }


def environment_manifest(
    snapshot: Snapshot | None = None,
    *,
    mlx_variant: str = DEFAULT_MLX_VARIANT,
    runtime_weight_dtypes: dict[str, int] | None = None,
) -> dict[str, Any]:
    """Reproducibility block used verbatim by gate, bench, profile, and RESULT."""

    manifest: dict[str, Any] = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "packages": package_versions(),
        "mlx_variant": mlx_variant,
        "short_qkv_fuse_max_context": SHORT_QKV_FUSE_MAX_CONTEXT,
    }
    try:
        import mlx.core as mx

        manifest["mlx_device"] = dict(mx.device_info())
    except Exception as exc:  # pragma: no cover - diagnostic on non-MLX hosts
        manifest["mlx_device_error"] = f"{type(exc).__name__}: {exc}"
    if snapshot is not None:
        manifest["model"] = {
            "repo": snapshot.repo,
            "requested_revision": snapshot.requested_revision,
            "revision": snapshot.revision,
            "path": str(snapshot.path),
            "snapshot_size_bytes": snapshot.size_bytes,
            "manifest_algorithm": SNAPSHOT_MANIFEST_ALGORITHM,
            "manifest_sha256": snapshot.manifest_sha256,
            "manifest_file_count": snapshot.manifest_file_count,
            "identity_policy": snapshot.identity_policy,
            "safetensors_weight_dtypes": {
                dtype: {"tensor_count": count, "element_count": elements}
                for dtype, count, elements in snapshot.weight_dtypes
            },
        }
    if runtime_weight_dtypes is not None:
        manifest["runtime_weight_dtypes"] = dict(
            sorted(runtime_weight_dtypes.items())
        )
    external_candidate = _external_candidate_source_provenance(mlx_variant)
    if external_candidate is not None:
        manifest["external_candidate"] = external_candidate
    return manifest


def _fused_qkv_attention(self, x, mask=None, cache=None):
    """Oracle-shaped projection using only public MLX/``mlx-lm`` operations."""

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    B, L, _ = x.shape
    head_dim = int(self.q_norm.weight.shape[0])
    q_size = self.n_heads * head_dim
    kv_size = self.n_kv_heads * head_dim
    qkv_weight = getattr(self, "_omoe_qkv_weight", None)
    if qkv_weight is None:
        qkv_weight = mx.concatenate(
            [self.q_proj.weight, self.k_proj.weight, self.v_proj.weight],
            axis=0,
        )
        self._omoe_qkv_weight = qkv_weight
    qkv = x @ qkv_weight.T
    queries, keys, values = mx.split(
        qkv, [q_size, q_size + kv_size], axis=-1
    )
    queries = self.q_norm(
        queries.reshape(B, L, self.n_heads, -1)
    ).transpose(0, 2, 1, 3)
    keys = self.k_norm(
        keys.reshape(B, L, self.n_kv_heads, -1)
    ).transpose(0, 2, 1, 3)
    values = values.reshape(B, L, self.n_kv_heads, -1).transpose(0, 2, 1, 3)
    if cache is not None:
        queries = self.rope(queries, offset=cache.offset)
        keys = self.rope(keys, offset=cache.offset)
        keys, values = cache.update_and_fetch(keys, values)
    else:
        queries = self.rope(queries)
        keys = self.rope(keys)
    output = qwen3_module.scaled_dot_product_attention(
        queries,
        keys,
        values,
        cache=cache,
        scale=self.scale,
        mask=mask,
    )
    output = output.transpose(0, 2, 1, 3).reshape(B, L, -1)
    return self.o_proj(output)


def _fused_gate_up_mlp(self, x):
    """Oracle-shaped gate/up projection using public MLX array operations.

    VERDICT (ENABLE, default-ON): the memo releases the redundant BF16 halves.

    This call memoizes ``concat(gate_proj.weight, up_proj.weight)`` and the two
    halves used to stay resident behind it -- 352.32 MB of pure duplicate BF16
    on Qwen3-0.6B, the side-finding ``runs/mlx-w8-scope-by-m/`` measured (M4M).
    They are now dropped once the memo is materialized.

    MEASURED (this task, ``evidence/``, isolated one-variant-per-process peaks
    on an instrument that reproduces the archived anchor byte-for-byte):

    - process peak 2491766484 -> 2139444948 bytes, a delta of **exactly
      352321536** -- the ``gate_up_halves`` census figure to the byte, 14.14%
      of peak -- independently corroborated by the gate's own counter
      (``peak_memory_bytes=2139443060``);
    - resident weights 1559.36 -> 1207.04 MB, halves 352.32 -> 0.00 MB;
    - bit-exact: the gate reproduced the anchor EXACTLY -- 126/128, sequential
      B4 63/64, split-prefill 2/2, Paris -- control convicted 0/128 + 0/64.

    The wall does not move: measured before/after in one build, back-to-back,
    decode -0.29% and request e2e -0.45%, both inside the +/-1% guardrail.  Nor
    is there a mechanism for it to -- every statement below runs inside the
    one-time memo fill, which each instrument here places in warm-up, ahead of
    its timed region; the steady-state path is the ``mx.split`` line, unchanged.

    Recorded caveat: the contract's *paired* product A/B read median block B/A
    1.022185 against a 0.010 bar, on a run whose block CV was 2.6453% versus a
    calibrated clean 0.3976%.  That A/B is a NULL for this change -- it lives in
    the seam BOTH arms call, so it cancels in the ratio and cannot attribute the
    number to it.  See ``RESULT.md`` §5.
    """

    import mlx.core as mx
    import mlx_lm.models.qwen3 as qwen3_module

    gate_up_weight = getattr(self, "_omoe_gate_up_weight", None)
    if gate_up_weight is None:
        gate_up_weight = mx.concatenate(
            [self.gate_proj.weight, self.up_proj.weight], axis=0
        )
        self._omoe_gate_up_weight = gate_up_weight
        # Materialize the memo on this one memo-filling call so the
        # concatenation stops holding its inputs, then drop the two references
        # so the bytes are returned instead of merely unread.  Without the eval
        # the halves are released only as the lazy graph drains, and MLX's
        # deferred free lags far enough behind that ~8.9 layers stay
        # co-resident and pin the peak 111.59 MB above the freed steady state
        # (measured: -240.73 MB instead of -352.32 MB).  This is
        # materialization, not arithmetic: the fused buffer's contents,
        # construction, and op order are untouched, and it is the order
        # ``mlx_candidate_w8_transformer`` already uses before its own del of
        # these two weights.  The memo is dropped only by a candidate
        # ``cleanup``, and ``MlxRunner.close`` discards the model on the next
        # line -- the same lifetime that candidate already relies on.
        mx.eval(gate_up_weight)
        del self.gate_proj.weight
        del self.up_proj.weight
    gate, up = mx.split(x @ gate_up_weight.T, 2, axis=-1)
    return self.down_proj(qwen3_module.swiglu(gate, up))


def _oracle_ordered_rmsnorm(self, x):
    """RMSNorm with the frozen oracle's FP32 weight-multiply boundary."""

    import mlx.core as mx

    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * self.weight.astype(mx.float32)).astype(x.dtype)


def _oracle_ordered_rope(self, x, offset=0):
    """NeoX RoPE with the frozen oracle's explicit BF16 operation order."""

    import mlx.core as mx

    dims = int(self.dims)
    positions = mx.arange(
        offset, offset + x.shape[-2], dtype=mx.float32
    ) * float(self.scale)
    inv_freq = 1.0 / (
        float(self.base)
        ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
    )
    freqs = positions[:, None] * inv_freq[None, :]
    emb = mx.concatenate((freqs, freqs), axis=-1)
    cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
    sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _cached_weight_rmsnorm(self, x):
    """``_oracle_ordered_rmsnorm`` with the FP32 weight cast hoisted per norm.

    Algebraically identical: the same FP32 reduction and the same multiply
    order on the same values.  Only ``weight.astype(float32)`` moves out of the
    decode step, where it was rebuilt on all 113 norm calls per model call.
    """

    import mlx.core as mx

    weight_fp32 = getattr(self, "_omoe_norm_weight_fp32", None)
    if weight_fp32 is None:
        weight_fp32 = self.weight.astype(mx.float32)
        mx.eval(weight_fp32)
        self._omoe_norm_weight_fp32 = weight_fp32
    x_fp32 = x.astype(mx.float32)
    variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
    normed = x_fp32 * mx.rsqrt(variance + self.eps)
    return (normed * weight_fp32).astype(x.dtype)


def _cached_table_rope(self, x, offset=0):
    """``_oracle_ordered_rope`` with the cos/sin tables memoized per instance.

    Algebraically identical: row ``p`` of the cached table is built by the same
    FP32 ``p * scale`` and inverse-frequency arithmetic the per-call version
    applies to ``arange(offset, offset + L)``, so slicing ``[offset:offset+L]``
    reproduces it value for value.  The tables are grown to a row granularity
    so a decode run rebuilds them at most once per context bucket instead of on
    every one of its 56 rope calls per model call.
    """

    import mlx.core as mx

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_omoe_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        rows = -(-end // ROPE_TABLE_ROW_GRANULARITY) * ROPE_TABLE_ROW_GRANULARITY
        positions = mx.arange(0, rows, dtype=mx.float32) * float(self.scale)
        inv_freq = 1.0 / (
            float(self.base)
            ** (mx.arange(0, dims, 2, dtype=mx.float32) / dims)
        )
        freqs = positions[:, None] * inv_freq[None, :]
        emb = mx.concatenate((freqs, freqs), axis=-1)
        cos = mx.cos(emb).astype(x.dtype)[None, None, :, :]
        sin = mx.sin(emb).astype(x.dtype)[None, None, :, :]
        mx.eval(cos, sin)
        tables = (x.dtype, rows, cos, sin)
        self._omoe_rope_tables = tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    x_rot = x[..., :dims]
    half = dims // 2
    rotate_half = mx.concatenate(
        (-x_rot[..., half:], x_rot[..., :half]), axis=-1
    )
    rotated = x_rot * cos + rotate_half * sin
    if x.shape[-1] == dims:
        return rotated
    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


# One compiled trace per distinct seam constant, shared by every instance that
# carries it (Qwen3 uses a single ``rms_norm_eps`` and a single RoPE ``dims``),
# so the whole model costs two traced functions rather than 169.
_COMPILED_RMSNORM: dict[float, Callable[..., Any]] = {}
_COMPILED_ROPE: dict[int, Callable[..., Any]] = {}


def _compiled_rmsnorm_body(eps: float) -> Callable[..., Any]:
    """``mx.compile`` of the arithmetic of ``_cached_weight_rmsnorm``.

    Same ops in the same order on the same values: the FP32 cast, the FP32
    ``square``/``mean`` reduction, ``rsqrt(variance + eps)``, the FP32 weight
    multiply, and the final cast back to ``x.dtype``.
    """

    compiled = _COMPILED_RMSNORM.get(eps)
    if compiled is None:
        import mlx.core as mx

        def body(x, weight_fp32):
            x_fp32 = x.astype(mx.float32)
            variance = mx.mean(mx.square(x_fp32), axis=-1, keepdims=True)
            normed = x_fp32 * mx.rsqrt(variance + eps)
            return (normed * weight_fp32).astype(x.dtype)

        compiled = mx.compile(body)
        _COMPILED_RMSNORM[eps] = compiled
    return compiled


def _compiled_rope_body(dims: int) -> Callable[..., Any]:
    """``mx.compile`` of the rotation of ``_cached_table_rope``.

    The table build, the offset slice, and the ``dims`` tail concatenate stay
    outside: they are host bookkeeping or offset-dependent, and baking a moving
    offset into the trace would retrace every decode step.
    """

    compiled = _COMPILED_ROPE.get(dims)
    if compiled is None:
        import mlx.core as mx

        half = dims // 2

        def body(x, cos, sin):
            x_rot = x[..., :dims]
            rotate_half = mx.concatenate(
                (-x_rot[..., half:], x_rot[..., :half]), axis=-1
            )
            return x_rot * cos + rotate_half * sin

        compiled = mx.compile(body)
        _COMPILED_ROPE[dims] = compiled
    return compiled


def _compiled_weight_rmsnorm(self, x):
    """``_cached_weight_rmsnorm`` with its arithmetic issued as one fused op.

    The memo fill is delegated to ``_cached_weight_rmsnorm`` itself and its
    (never evaluated) result discarded; the populated memo is the point, so no
    host-side seam logic is re-implemented here.
    """

    state = getattr(self, "_omoe_compiled_norm", None)
    if state is None:
        if getattr(self, "_omoe_norm_weight_fp32", None) is None:
            _cached_weight_rmsnorm(self, x)
        state = (
            self._omoe_norm_weight_fp32,
            _compiled_rmsnorm_body(float(self.eps)),
        )
        self._omoe_compiled_norm = state
    weight_fp32, compiled = state
    return compiled(x, weight_fp32)


def _compiled_table_rope(self, x, offset=0):
    """``_cached_table_rope`` with its rotation issued as one fused op.

    Same delegation as the norm: ``_cached_table_rope`` owns the table growth
    policy, and only the per-call rotation is issued through the compiled body.
    """

    dims = int(self.dims)
    end = offset + int(x.shape[-2])
    tables = getattr(self, "_omoe_rope_tables", None)
    if tables is None or tables[0] != x.dtype or tables[1] < end:
        _cached_table_rope(self, x, offset)
        tables = self._omoe_rope_tables
    cos = tables[2][:, :, offset:end, :]
    sin = tables[3][:, :, offset:end, :]
    rotated = _compiled_rope_body(dims)(x, cos, sin)
    if x.shape[-1] == dims:
        return rotated

    import mlx.core as mx

    return mx.concatenate((rotated, x[..., dims:]), axis=-1)


def _seam_norm_instances(model: Any) -> list[Any]:
    """The RMSNorm instances the oracle-seam variants patch."""

    norms = [model.model.norm]
    for layer in model.layers:
        norms.extend(
            (
                layer.input_layernorm,
                layer.post_attention_layernorm,
                layer.self_attn.q_norm,
                layer.self_attn.k_norm,
            )
        )
    return norms


def _seam_rope_instances(model: Any) -> list[Any]:
    """The per-layer RoPE instances the oracle-seam variants patch."""

    return [layer.self_attn.rope for layer in model.layers]


def _assert_bits_equal(mx, reference, candidate, label: str) -> None:
    if reference.dtype != candidate.dtype or reference.shape != candidate.shape:
        raise RuntimeError(
            f"compile-seams {label}: compiled seam returned "
            f"{candidate.shape}/{candidate.dtype}, runner returned "
            f"{reference.shape}/{reference.dtype}"
        )
    if reference.dtype != mx.bfloat16:
        raise RuntimeError(
            f"compile-seams {label}: expected an official BF16 activation, "
            f"got {reference.dtype}"
        )
    identical = bool(
        mx.all(
            mx.view(reference, mx.uint16) == mx.view(candidate, mx.uint16)
        ).item()
    )
    if not identical:
        raise RuntimeError(
            f"compile-seams {label} is NOT bit-identical to the runner's own "
            "seam; the compiled fusion reordered a cast and would forfeit the "
            "B4 63/64 parity fix"
        )


def _assert_order_preserving(norms: list[Any], ropes: list[Any]) -> None:
    """Prove the compiled seams reproduce the runner's calls bit for bit.

    Runs once at install on the real 1024-wide and 128-wide norm weights and on
    a real RoPE instance, at a decode and a prefill sequence length, against
    ``_cached_weight_rmsnorm`` / ``_cached_table_rope``.  A drift raises instead
    of quietly costing the gate.
    """

    import mlx.core as mx

    def probe(shape: tuple[int, ...]):
        size = 1
        for dim in shape:
            size *= dim
        ramp = mx.arange(size, dtype=mx.float32) / float(size) - 0.5
        return ramp.reshape(shape).astype(mx.bfloat16)

    for norm in (norms[0], norms[-1]):
        width = int(norm.weight.shape[-1])
        for shape in ((1, 1, width), (1, 512, width)):
            x = probe(shape)
            _assert_bits_equal(
                mx,
                _cached_weight_rmsnorm(norm, x),
                _compiled_weight_rmsnorm(norm, x),
                f"rmsnorm{shape}",
            )

    rope = ropes[0]
    dims = int(rope.dims)
    for shape, offset in (((1, 4, 1, dims), 7), ((1, 4, 512, dims), 0)):
        x = probe(shape)
        _assert_bits_equal(
            mx,
            _cached_table_rope(rope, x, offset),
            _compiled_table_rope(rope, x, offset),
            f"rope{shape}@{offset}",
        )


def _install_scoped_w8_projections(runner: "MlxRunner") -> dict[str, Any]:
    """Install the M-scoped W8 projections of the accepted default.

    Every value that decides what is computed -- the bit width, the affine
    group size, the packing call, the ``M`` threshold, both dispatch bodies and
    the two install-time assertions -- is *imported from*
    ``omoe.mlx_candidate_w8_scoped`` (which in turn imports the quantization
    constants from the merged ``w8-transformer`` lane), exactly as
    ``omoe.mlx_candidate_gemv_projection`` reuses this module's own seam calls.
    Only the per-layer install walk is restated here, so the native default and
    the external packaging cannot drift numerically.

    The seams this lane sits on are already installed by
    ``_install_builtin_variant``; the external module installs them itself only
    because ``_variant_external_public_base`` starts it from the bare ``public``
    spec.  Returns the quantization provenance block.
    """

    import mlx.core as mx

    from omoe.models.mlx import candidate_w8_scoped as w8

    model = runner.model
    if not getattr(model, "layers", None):
        raise ValueError("scoped W8 projections require a Qwen3 model with layers")

    group_size = w8.quant_group_size()
    bits = w8.QUANT_BITS
    linear_call = w8._make_scoped_linear_call(group_size, bits)
    mlp_call = w8._make_scoped_gate_up_mlp(group_size, bits)

    packed_bytes = 0
    bf16_fused_bytes = 0
    for layer in model.layers:
        attention = layer.self_attn
        for name in w8.ATTENTION_PROJECTIONS:
            projection = getattr(attention, name)
            packed_bytes += w8._attach_packed(projection, group_size, bits)
            runner.install_private_call(projection, linear_call, f"w8s_{name}")
        mlp = layer.mlp
        packed_bytes += w8._attach_packed(mlp.down_proj, group_size, bits)
        runner.install_private_call(mlp.down_proj, linear_call, "w8s_down_proj")
        fused, gate_up_packed = w8._attach_fused_gate_up(mlp, group_size, bits)
        bf16_fused_bytes += fused
        packed_bytes += gate_up_packed
        runner.install_private_call(mlp, mlp_call, "w8s_gate_up_mlp")

    probe = model.layers[0].self_attn.q_proj
    w8._assert_quantized_matmul_consistent(
        w8._PackedProbe(probe._omoe_w8_packed), group_size, bits
    )
    w8._assert_scoped_dispatch(probe, group_size, bits)
    # Return the concatenation transients to the system, as the external
    # packaging does, so the residency claim stays measurable.
    mx.clear_cache()

    return {
        "lane": "cached-norm-rope-gate-up-compiled-w8-scoped",
        "bits": bits,
        "group_size": group_size,
        "mode": w8.QUANT_MODE,
        "quantized_roles": list(w8.ATTENTION_PROJECTIONS)
        + ["gate_up_fused", "down_proj"],
        "bf16_roles": ["embed_tokens (tied lm_head)", "rmsnorm weights"],
        "scope": {
            "quantized_when": (
                f"tokens_per_forward <= {w8.W8_MAX_TOKENS_PER_FORWARD}"
            ),
            "bf16_when": (
                f"tokens_per_forward > {w8.W8_MAX_TOKENS_PER_FORWARD}"
            ),
        },
        "resident_packed_bytes": packed_bytes,
        "resident_bf16_fused_gate_up_bytes": bf16_fused_bytes,
        "layers": len(model.layers),
        "shared_source": w8.__name__,
    }


def _install_w8_lmhead_table(runner: "MlxRunner") -> dict[str, Any]:
    """Install the tied ``embed_tokens``/``lm_head`` W8 table of the accepted
    default.

    Every value that decides what is computed -- the bit width, the affine
    group size, MLX's ``QuantizedEmbedding.from_embedding`` conversion and the
    install-time faithfulness assertions -- is *imported from*
    ``omoe.mlx_candidate_w8_lmhead`` (which itself imports :data:`QUANT_BITS`
    and :data:`QUANT_MODE` from the merged ``w8-transformer`` lane and
    :func:`table_group_size` from the scoped lane), exactly as
    :func:`_install_scoped_w8_projections` reuses ``omoe.mlx_candidate_w8_scoped``.
    Only the runner-state bookkeeping is restated here, so the native default
    and the external packaging cannot drift numerically.

    The scoped projections this lane sits on are already installed by
    :meth:`_install_builtin_variant` (``scoped_w8_projections=True``); this hook
    adds only the tied table, which the scoped lane deliberately leaves BF16.
    The rebind is one-way for the runner's lifetime, matching the candidate's
    own contract -- ``MlxRunner.close`` discards the model.  Returns the merged
    quantization provenance block.
    """

    import mlx.core as mx

    from omoe.models.mlx import candidate_w8_lmhead as lmh

    bits = lmh.QUANT_BITS
    group_size = lmh.table_group_size()
    table = lmh._quantize_tied_table(runner.model, group_size, bits)
    # Return the released BF16 table and the probe transients to the system so
    # the residency claim is measurable rather than merely argued.
    mx.clear_cache()

    quantization = dict(getattr(runner, "w8_quantization", None) or {})
    quantization["lane"] = "cached-norm-rope-gate-up-compiled-w8-scoped-lmhead"
    quantization["quantized_roles"] = list(
        quantization.get("quantized_roles", ())
    ) + ["embed_tokens (tied lm_head)"]
    quantization["bf16_roles"] = ["rmsnorm weights"]
    quantization["tied_table"] = {
        "group_size": group_size,
        "bits": bits,
        "mode": lmh.QUANT_MODE,
        "module": "mlx.nn.QuantizedEmbedding",
        "scoped_by_m": False,
        "consumers": ["embed_tokens gather", "tied lm_head as_linear"],
        **table,
    }
    return quantization


def mlx_parameter_dtype_summary(model: Any) -> dict[str, int]:
    """Return loaded MLX parameter dtype counts for provenance checks."""

    from mlx.utils import tree_flatten

    counts: Counter[str] = Counter()
    for _name, value in tree_flatten(model.parameters()):
        dtype = getattr(value, "dtype", None)
        if dtype is not None:
            counts[str(dtype).rsplit(".", 1)[-1].lower()] += 1
    if not counts:
        raise ValueError("MLX model exposed no typed parameters")
    return dict(sorted(counts.items()))


class MlxRunner:
    """Public-API MLX/``mlx-lm`` backend for one pinned snapshot."""

    def __init__(
        self,
        snapshot: Snapshot,
        *,
        variant: str = DEFAULT_MLX_VARIANT,
    ):
        import mlx.core as mx
        from mlx_lm import load as mlx_lm_load
        from mlx_lm.models.cache import make_prompt_cache

        self.mx = mx
        self.snapshot = snapshot
        if variant not in MLX_VARIANTS:
            raise ValueError(
                f"unknown MLX variant {variant!r}; choose from {tuple(MLX_VARIANTS)}"
            )
        self.variant = variant
        self._variant_spec = MLX_VARIANTS[variant]()
        self._instance_class_restores: list[tuple[Any, type]] = []
        self._external_candidate_cleanup: Callable[[], Any] | None = None
        self.external_candidate_provenance: dict[str, Any] | None = None
        self._make_prompt_cache = make_prompt_cache
        before = self.memory_stats()
        t0 = time.perf_counter()
        model, _tokenizer, config = mlx_lm_load(
            str(snapshot.path),
            lazy=False,
            return_config=True,
        )
        mx.eval(model.parameters())
        mx.synchronize()
        self.load_seconds = time.perf_counter() - t0
        self.model = model
        self.config = config
        self.weight_dtypes = mlx_parameter_dtype_summary(self.model)
        if set(self.weight_dtypes) != {"bfloat16"}:
            raise ValueError(
                "this trusted target requires MLX-loaded BF16 parameters; "
                f"observed {self.weight_dtypes}"
            )
        try:
            self._install_variant()
        except BaseException:
            # _install_variant restores every per-instance class before
            # propagating. Release the otherwise unreachable loaded model too.
            self.model = None
            mx.synchronize()
            mx.clear_cache()
            raise
        self.memory_before_load = before
        self.memory_after_load = self.memory_stats()

    def _install_variant(self) -> None:
        """Install the neutral base, then one optional external candidate."""

        try:
            self._install_builtin_variant()
            self._install_external_candidate()
        except BaseException:
            try:
                self._cleanup_external_candidate()
            finally:
                self._restore_variant_classes()
            raise

    def _install_builtin_variant(self) -> None:
        """Install candidate calls on per-instance dynamic subclasses.

        Mutating the public mlx-lm class would make two runners in one process
        affect each other and make close order observable. Each model component
        instead receives a private subclass which is restored on close.
        """

        spec = self._variant_spec
        if not (
            spec.fuse_qkv
            or spec.fuse_gate_up
            or spec.oracle_rmsnorm
            or spec.oracle_rope
            or spec.scoped_w8_projections
            or spec.w8_lmhead_table
            or spec.metal_qk_norm_rope
        ):
            return
        if not getattr(self.model, "layers", None):
            raise ValueError("MLX variant requires a Qwen3 model with layers")

        if spec.compile_seams:
            # The compiled bodies transcribe the memoized seams' arithmetic and
            # delegate their memo fills, so both memoized seams must be active.
            if not (
                spec.oracle_rmsnorm
                and spec.cache_norm_weight
                and spec.oracle_rope
                and spec.cache_rope_tables
            ):
                raise ValueError(
                    "compile_seams requires the memoized oracle RMSNorm and "
                    "RoPE seams it compiles"
                )
            # Prove the transcription bit-identical before any instance is
            # patched; a drift raises here instead of costing the B4 parity fix.
            _assert_order_preserving(
                _seam_norm_instances(self.model),
                _seam_rope_instances(self.model),
            )

        if spec.oracle_rmsnorm:
            norms = _seam_norm_instances(self.model)
            for norm in norms:
                norm_class = type(norm)
                private_class = type(
                    f"OmoeOracleRmsNorm_{norm_class.__name__}_{id(norm):x}",
                    (norm_class,),
                    {
                        "__call__": (
                            _compiled_weight_rmsnorm
                            if spec.compile_seams
                            else _cached_weight_rmsnorm
                            if spec.cache_norm_weight
                            else _oracle_ordered_rmsnorm
                        ),
                        "__module__": norm_class.__module__,
                    },
                )
                self._instance_class_restores.append((norm, norm_class))
                norm.__class__ = private_class

        if spec.oracle_rope:
            for layer in self.model.layers:
                rope = layer.self_attn.rope
                rope_class = type(rope)
                private_class = type(
                    f"OmoeOracleRope_{rope_class.__name__}_{id(rope):x}",
                    (rope_class,),
                    {
                        "__call__": (
                            _compiled_table_rope
                            if spec.compile_seams
                            else _cached_table_rope
                            if spec.cache_rope_tables
                            else _oracle_ordered_rope
                        ),
                        "__module__": rope_class.__module__,
                    },
                )
                self._instance_class_restores.append((rope, rope_class))
                rope.__class__ = private_class

        if spec.fuse_qkv:
            for layer in self.model.layers:
                attention = layer.self_attn
                attention_class = type(attention)
                original_attention = attention_class.__call__

                def attention_dispatch(
                    instance,
                    x,
                    mask=None,
                    cache=None,
                    *,
                    _original=original_attention,
                ):
                    total_context = int(x.shape[1])
                    if cache is not None:
                        total_context += int(cache.offset)
                    if (
                        spec.qkv_max_context is None
                        or total_context <= spec.qkv_max_context
                    ):
                        return _fused_qkv_attention(instance, x, mask, cache)
                    return _original(instance, x, mask, cache)

                attention_dispatch.__name__ = "omoe_qkv_variant_dispatch"
                private_class = type(
                    f"OmoeQkvVariant_{attention_class.__name__}_{id(attention):x}",
                    (attention_class,),
                    {
                        "__call__": attention_dispatch,
                        "__module__": attention_class.__module__,
                    },
                )
                self._instance_class_restores.append(
                    (attention, attention_class)
                )
                attention.__class__ = private_class

        if spec.fuse_gate_up:
            for layer in self.model.layers:
                mlp = layer.mlp
                mlp_class = type(mlp)
                private_class = type(
                    f"OmoeGateUpVariant_{mlp_class.__name__}_{id(mlp):x}",
                    (mlp_class,),
                    {
                        "__call__": _fused_gate_up_mlp,
                        "__module__": mlp_class.__module__,
                    },
                )
                self._instance_class_restores.append((mlp, mlp_class))
                mlp.__class__ = private_class

        if spec.scoped_w8_projections:
            # Last, so the scoped projection calls sit outermost on the MLP and
            # on the five quantized Linears, exactly as in the external
            # packaging.  ``install_private_call`` registers each restore.
            self.w8_quantization = _install_scoped_w8_projections(self)

        if spec.w8_lmhead_table:
            # After the scoped projections: quantize the tied embed_tokens /
            # lm_head table -- the one large BF16 role the scoped lane leaves in
            # place -- importing every deciding value from the candidate module
            # so the native default and the external packaging cannot drift.
            self.w8_quantization = _install_w8_lmhead_table(self)

        if spec.metal_qk_norm_rope:
            # The promoted default reuses the exact candidate module that won
            # the product draw.  Its cleanup shares the runner's existing
            # variant-lifecycle slot, but no external-candidate provenance is
            # attached: this is now a native MLX_VARIANTS entry.
            from omoe.models.mlx import candidate_metal_qk_norm_rope as metal_qk

            cleanup = metal_qk.install(self)
            if cleanup is not None and not callable(cleanup):
                raise TypeError(
                    "metal-qk-norm-rope install(runner) must return a cleanup "
                    "callable or None"
                )
            self._external_candidate_cleanup = cleanup

    def install_private_call(
        self,
        instance: Any,
        call: Callable[..., Any],
        label: str,
    ) -> None:
        """Install ``call`` on one object without mutating its public class.

        External candidate modules must use this helper instead of assigning
        ``type(instance).__call__``. Repeated installation on one instance is
        supported: every prior class is retained and restored in strict reverse
        order.
        """

        if not callable(call):
            raise TypeError("private candidate call must be callable")
        if (
            not isinstance(label, str)
            or not label
            or len(label) > 64
            or any(
                not (character.isalnum() or character in "_-")
                for character in label
            )
        ):
            raise ValueError(
                "private candidate label must be 1-64 alphanumeric, "
                "'_' or '-' characters"
            )
        original_class = type(instance)
        safe_label = label.replace("-", "_")
        private_class = type(
            f"OmoeCandidate_{safe_label}_{original_class.__name__}_{id(instance):x}",
            (original_class,),
            {
                "__call__": call,
                "__module__": original_class.__module__,
            },
        )
        restore = (instance, original_class)
        self._instance_class_restores.append(restore)
        try:
            instance.__class__ = private_class
        except BaseException:
            registered_instance, registered_class = (
                self._instance_class_restores.pop()
            )
            if (
                registered_instance is not instance
                or registered_class is not original_class
            ):
                raise RuntimeError(
                    "private class restore stack changed during installation"
                )
            if type(instance) is not original_class:
                instance.__class__ = original_class
            raise

    def _install_external_candidate(self) -> None:
        variant = getattr(self, "variant", None)
        module_path = EXTERNAL_MLX_CANDIDATE_MODULES.get(variant)
        if module_path is None:
            return

        module = importlib.import_module(module_path)
        declared_variant = getattr(module, "CANDIDATE_VARIANT", None)
        if declared_variant != variant:
            raise RuntimeError(
                f"external candidate {module_path} declares "
                f"CANDIDATE_VARIANT={declared_variant!r}, expected {variant!r}"
            )
        install = getattr(module, "install", None)
        if not callable(install):
            raise RuntimeError(
                f"external candidate {module_path} must define callable install(runner)"
            )

        cleanup = install(self)
        if cleanup is not None and not callable(cleanup):
            raise TypeError(
                f"external candidate {module_path} install(runner) must return "
                "a cleanup callable or None"
            )
        self._external_candidate_cleanup = cleanup
        static_provenance = _external_candidate_source_provenance(variant)
        self.external_candidate_provenance = {
            **(static_provenance or {}),
            "candidate_variant_declared": declared_variant,
            "install_callable": (
                f"{getattr(install, '__module__', module_path)}."
                f"{getattr(install, '__qualname__', 'install')}"
            ),
            "cleanup_registered": cleanup is not None,
            "protocol_validated": True,
        }

    def _cleanup_external_candidate(self) -> None:
        cleanup = getattr(self, "_external_candidate_cleanup", None)
        self._external_candidate_cleanup = None
        if cleanup is not None:
            cleanup()

    def new_session(self) -> "MlxSession":
        return MlxSession(self)

    def memory_stats(self) -> dict[str, int | None]:
        mx = self.mx

        def read(name: str) -> int | None:
            fn = getattr(mx, name, None)
            if fn is None:
                return None
            try:
                return int(fn())
            except Exception:
                return None

        return {
            "active_bytes": read("get_active_memory"),
            "cache_bytes": read("get_cache_memory"),
            "peak_bytes": read("get_peak_memory"),
        }

    def reset_peak_memory(self) -> None:
        fn = getattr(self.mx, "reset_peak_memory", None)
        if fn is not None:
            fn()

    def _restore_variant_classes(self) -> None:
        for instance, original_class in reversed(self._instance_class_restores):
            instance.__class__ = original_class
        self._instance_class_restores.clear()

    def close(self) -> None:
        try:
            self._cleanup_external_candidate()
        finally:
            try:
                self._restore_variant_classes()
            finally:
                self.model = None
                self.mx.synchronize()
                self.mx.clear_cache()


class MlxSession:
    """One independent B=1 cache with raw-logit and synchronized top-1 APIs."""

    def __init__(self, runner: MlxRunner):
        self.runner = runner
        self.mx = runner.mx
        self.cache = runner._make_prompt_cache(runner.model)
        self.tokens_seen = 0

    def _cache_state(self) -> list[Any]:
        return [entry.state for entry in self.cache]

    def _call(self, token_ids: Sequence[int]):
        if not token_ids:
            raise ValueError("token_ids must not be empty")
        x = self.mx.array([[int(x) for x in token_ids]], dtype=self.mx.uint32)
        logits = self.runner.model(x, cache=self.cache)
        self.tokens_seen += len(token_ids)
        return logits[0, -1, :]

    def append_logits(self, token_ids: Sequence[int], chunk_size: int = 512):
        """Append tokens and return lazy raw logits for the final token.

        All preceding tokens are evaluated cache-only in chunks, matching the
        public ``mlx-lm.generate_step`` low-memory prefill pattern.  The caller
        chooses whether to evaluate the returned raw logits or only its top-1.
        """

        ids = [int(x) for x in token_ids]
        if not ids:
            raise ValueError("token_ids must not be empty")
        pos = 0
        while len(ids) - pos > 1:
            n = min(chunk_size, len(ids) - pos - 1)
            self._call(ids[pos : pos + n])
            self.mx.eval(self._cache_state())
            self.mx.synchronize()
            self.mx.clear_cache()
            pos += n
        return self._call(ids[pos:])

    def prefill_logits(self, token_ids: Sequence[int], chunk_size: int = 512):
        if self.tokens_seen:
            raise RuntimeError("prefill_logits requires a fresh session")
        return self.append_logits(token_ids, chunk_size=chunk_size)

    def decode_logits(self, token_id: int):
        if not self.tokens_seen:
            raise RuntimeError("decode_logits requires prefill first")
        return self._call([int(token_id)])

    def materialize_logits(self, logits: Any):
        self.mx.eval(logits, self._cache_state())
        self.mx.synchronize()
        return logits

    def top1(self, logits: Any, *, corrupt: bool = False) -> int:
        pred = self.mx.argmax(logits, axis=-1)
        if corrupt:
            pred = (pred + 1) % int(logits.shape[-1])
        # mx.synchronize alone does not force a lazy graph.  mx.eval triggers
        # both logits and mutated cache state; the explicit synchronize makes
        # the timing contract visible rather than relying on .item() implicitly.
        self.mx.eval(pred, self._cache_state())
        self.mx.synchronize()
        return int(pred.item())

    def prefill_top1(self, token_ids: Sequence[int], *, corrupt: bool = False) -> int:
        return self.top1(self.prefill_logits(token_ids), corrupt=corrupt)

    def append_top1(self, token_ids: Sequence[int], *, corrupt: bool = False) -> int:
        return self.top1(self.append_logits(token_ids), corrupt=corrupt)

    def decode_top1(self, token_id: int, *, corrupt: bool = False) -> int:
        return self.top1(self.decode_logits(token_id), corrupt=corrupt)

    def profile_decode_top1(self, token_id: int) -> tuple[int, dict[str, float]]:
        """Barriered diagnostic decomposition; not the production benchmark."""

        t0 = time.perf_counter()
        logits = self.decode_logits(token_id)
        t1 = time.perf_counter()
        pred = self.mx.argmax(logits, axis=-1)
        t2 = time.perf_counter()
        self.mx.async_eval(pred, self._cache_state())
        t3 = time.perf_counter()
        self.mx.synchronize()
        t4 = time.perf_counter()
        value = int(pred.item())
        t5 = time.perf_counter()
        return value, {
            "lazy_graph_build_ms": (t1 - t0) * 1e3,
            "argmax_graph_build_ms": (t2 - t1) * 1e3,
            "async_schedule_ms": (t3 - t2) * 1e3,
            "sync_wait_ms": (t4 - t3) * 1e3,
            "scalar_control_ms": (t5 - t4) * 1e3,
            "total_ms": (t5 - t0) * 1e3,
        }


def teacher_forced_predictions(
    session_factory: Callable[[], Any],
    prompt_ids: Sequence[int],
    reference_tokens: Sequence[int],
    *,
    corrupt: bool = False,
) -> list[int]:
    """Predict on one immutable reference trajectory, never candidate outputs."""

    refs = [int(x) for x in reference_tokens]
    if not refs:
        raise ValueError("reference_tokens must not be empty")
    session = session_factory()
    predictions = [session.prefill_top1(prompt_ids, corrupt=corrupt)]
    for previous_reference_token in refs[:-1]:
        predictions.append(
            session.decode_top1(previous_reference_token, corrupt=corrupt)
        )
    return predictions


def agreement(predictions: Sequence[int], reference_tokens: Sequence[int]) -> Agreement:
    refs = [int(x) for x in reference_tokens]
    preds = [int(x) for x in predictions]
    if len(preds) != len(refs):
        raise ValueError(f"prediction/reference length mismatch: {len(preds)} != {len(refs)}")
    return Agreement(sum(p == r for p, r in zip(preds, refs)), len(refs))


def sequential_batch_agreement(
    session_factory: Callable[[], Any],
    prompts: Sequence[Sequence[int]],
    references: Sequence[Sequence[int]],
    *,
    corrupt: bool = False,
) -> Agreement:
    if len(prompts) != len(references):
        raise ValueError("prompts/references row mismatch")
    agree_count = 0
    total = 0
    for prompt, refs in zip(prompts, references):
        result = agreement(
            teacher_forced_predictions(
                session_factory, prompt, refs, corrupt=corrupt
            ),
            refs,
        )
        agree_count += result.agree
        total += result.total
    return Agreement(agree_count, total)


def split_prefill_regression(
    session_factory: Callable[[], Any],
    prefix: Sequence[int],
    suffixes: Sequence[Sequence[int]],
    oracle_top1: Sequence[int] | None = None,
) -> SplitPrefillResult:
    """Compare full prompt prefill with independent prefix-then-suffix append."""

    if oracle_top1 is not None and len(oracle_top1) != len(suffixes):
        raise ValueError("oracle_top1/suffix row mismatch")
    identical = 0
    oracle_matches = 0
    for idx, suffix in enumerate(suffixes):
        full_session = session_factory()
        full = full_session.prefill_top1([*prefix, *suffix])
        split_session = session_factory()
        split_session.prefill_top1(prefix)
        split = split_session.append_top1(suffix)
        identical += int(full == split)
        expected = full if oracle_top1 is None else int(oracle_top1[idx])
        oracle_matches += int(full == expected and split == expected)
    return SplitPrefillResult(len(suffixes), identical, oracle_matches)


def greedy_tokens(
    session_factory: Callable[[], Any],
    prompt_ids: Sequence[int],
    steps: int,
    eos_ids: Iterable[int] = (),
) -> list[int]:
    if steps < 1:
        raise ValueError("steps must be >= 1")
    eos = {int(x) for x in eos_ids}
    session = session_factory()
    token = session.prefill_top1(prompt_ids)
    out = [token]
    for _ in range(steps - 1):
        if token in eos:
            break
        token = session.decode_top1(token)
        out.append(token)
    return out


def negative_control_convicted(
    main_result: Agreement,
    batch_result: Agreement,
) -> bool:
    """The control passes only when both deliberately corrupted paths fail."""

    return (
        main_result.total > 0
        and batch_result.total > 0
        and not main_result.passed
        and not batch_result.passed
    )


def _decode_sample(
    runner: MlxRunner,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
) -> float:
    session = runner.new_session()
    token = session.prefill_top1(prompt_ids)
    runner.mx.synchronize()
    t0 = time.perf_counter()
    for _ in range(workload.timed_decode_tokens):
        token = session.decode_top1(token)
    runner.mx.synchronize()
    elapsed = time.perf_counter() - t0
    return elapsed * 1e3 / workload.timed_decode_tokens


def benchmark_decode(
    runner: MlxRunner,
    prompt_ids: Sequence[int],
    workload: MlxWorkload,
    *,
    warmup: int = DEFAULT_WARMUP,
    repeats: int = DEFAULT_REPEATS,
) -> BenchmarkResult:
    """Synchronized fresh-cache samples; prefill stays outside the interval."""

    workload.validate()
    if len(prompt_ids) != workload.prompt_tokens:
        raise ValueError(
            f"prompt has {len(prompt_ids)} tokens, expected {workload.prompt_tokens}"
        )
    if warmup != DEFAULT_WARMUP:
        raise ValueError(f"the task contract requires warmup={DEFAULT_WARMUP}")
    if repeats != DEFAULT_REPEATS:
        raise ValueError(f"the task contract requires repeats={DEFAULT_REPEATS}")
    runner.reset_peak_memory()
    for _ in range(warmup):
        _decode_sample(runner, prompt_ids, workload)
    samples = tuple(
        _decode_sample(runner, prompt_ids, workload) for _ in range(repeats)
    )
    median = statistics.median(samples)
    peak = runner.memory_stats().get("peak_bytes")
    return BenchmarkResult(
        samples_ms_per_token=samples,
        median_ms_per_token=median,
        tokens_per_second=1000.0 / median,
        peak_memory_bytes=int(peak) if peak is not None else None,
        timed_decode_tokens=workload.timed_decode_tokens,
        warmup=warmup,
    )
