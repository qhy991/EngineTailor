"""Owner-reviewed acceptance-gate capabilities and argument validation."""

from __future__ import annotations

import re
from dataclasses import dataclass


@dataclass(frozen=True)
class ControlInvocation:
    argv_suffix: tuple[str, ...] = ("--negative-control",)
    expected_marker: str = "CONTROL PASS"

    def resolve(self, faithful_argv: list[str]) -> list[str]:
        return [*faithful_argv, *self.argv_suffix]


@dataclass(frozen=True)
class GateCapability:
    precisions: frozenset[str]
    allowed_flags: frozenset[str]
    value_flags: tuple[tuple[str, frozenset[str]], ...] = ()
    faithful_marker: str = "GATE PASS"
    control: ControlInvocation = ControlInvocation()
    precision_policy: str = "standard"
    max_shape_positionals: int = 1
    smoke_module: str = "enginetailor.smoke"
    # Owner-reviewed gates may be newer than an immutable existing-target seed.
    # Execute their registered module bytes from the trusted control checkout;
    # the candidate worktree remains the runtime source under test.
    trusted_entry: bool = False
    semantic_module: str | None = None
    required_flags: frozenset[str] = frozenset()
    default_timeout_seconds: int = 3600

    def __post_init__(self) -> None:
        if type(self.default_timeout_seconds) is not int or self.default_timeout_seconds <= 0:
            raise ValueError("gate timeout must be a positive integer number of seconds")
        if not self.required_flags <= self.allowed_flags:
            raise ValueError("required gate flags must be allowed")
        if self.precision_policy not in {"standard", "same_quant"}:
            raise ValueError("unsupported gate precision_policy")
        if self.semantic_module is not None and not re.fullmatch(
                r"enginetailor\.models\.[A-Za-z_][A-Za-z0-9_]*\.gate_[A-Za-z_][A-Za-z0-9_]*",
                self.semantic_module):
            raise ValueError("semantic_module must be an explicitly registered model gate adapter")
        if self.max_shape_positionals not in {0, 1}:
            raise ValueError("gate max_shape_positionals must be 0 or 1")
        value_names = [name for name, _ in self.value_flags]
        if len(value_names) != len(set(value_names)) or any(
            name not in self.allowed_flags or not values for name, values in self.value_flags
        ):
            raise ValueError("value_flags must name distinct allowed flags with values")
        if self.precision_policy == "same_quant":
            if len(self.precisions) != 1 or self.precisions & {"bf16", "fp8"}:
                raise ValueError(
                    "precision_policy=same_quant requires one explicit quant format"
                )
            if "--fp8-baseline-attr" in self.allowed_flags:
                raise ValueError(
                    "same-quant gates cannot accept --fp8-baseline-attr"
                )
        # A gate lives either directly under ``enginetailor`` (substrate-level) or inside
        # exactly one model lane (``enginetailor.models.<lane>.<module>``). Deeper paths
        # stay rejected so a gate cannot hide behind an arbitrary import chain.
        if not re.fullmatch(
            r"enginetailor\.(?:models\.[A-Za-z_][A-Za-z0-9_]*\.)?[A-Za-z_][A-Za-z0-9_]*",
            self.smoke_module,
        ):
            raise ValueError("smoke_module must be an enginetailor or enginetailor.models.<lane> module")


# Registration is intentionally explicit.  Bootstrap and ablation gates are
# not optimization acceptance authorities and must never become eligible just
# because their filenames happen to start with ``gate_``.
GATES = {
    # Clef-Flash 9B affine Q4 on Apple M1 Pro (frontier A04) and Apple M4 (m4a012): the full 542-request
    # final gate (90 min) and the request-capped exploration and reassessment screens (30 min).
    "enginetailor.models.clef_flash.reassess_gate": GateCapability(
        precisions=frozenset({"mlx_affine_q4_g64"}), allowed_flags=frozenset(), precision_policy="same_quant",
        max_shape_positionals=0, smoke_module="enginetailor.models.clef_flash.smoke", default_timeout_seconds=1800,
    ),
    "enginetailor.models.clef_flash.explore_gate": GateCapability(
        precisions=frozenset({"mlx_affine_q4_g64"}),
        allowed_flags=frozenset(), precision_policy="same_quant",
        max_shape_positionals=0, smoke_module="enginetailor.models.clef_flash.smoke",
        default_timeout_seconds=1800,
    ),
    "enginetailor.models.clef_flash.gate": GateCapability(
        precisions=frozenset({"mlx_affine_q4_g64"}),
        allowed_flags=frozenset(),
        precision_policy="same_quant",
        max_shape_positionals=0,
        smoke_module="enginetailor.models.clef_flash.smoke",
        default_timeout_seconds=5400,
    ),
    "enginetailor.models.qwen3_asr.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--variant"}),
        value_flags=(("--variant", frozenset({"public", "candidate"})),),
        control=ControlInvocation(argv_suffix=("--control",)),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen3_asr.smoke",
    ),
    # d3-lite decision model on the Apple GPU (M1 Pro lane): 48 fixed real prompts, the FP32 MLX oracle and stock
    # as the anchor (R1 decisions, R2 2x-stock drift, R3 repeat bytes); the control reverses the candidate's
    # probabilities and must be rejected by the unchanged rule.
    "enginetailor.models.d3lite.gate_final": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        control=ControlInvocation(argv_suffix=("--control",)),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.d3lite.smoke",
    ),
    "enginetailor.models.jev.gate_final": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        control=ControlInvocation(argv_suffix=("--control",)),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.jev.smoke",
    ),
    # Qwen3.5-4B + DLite on the M4: teacher-forced FP32-oracle agreement through the 8-row verify
    # path plus speculative self-consistency; complete-answer semantics are reviewed separately.
    "enginetailor.models.qwen35_dlite.gate_final": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen35_dlite.smoke",
    ),
    "enginetailor.models.qwen_image21.gate": GateCapability(
        precisions=frozenset({"mlx_affine_q4_mixed_bf16"}),
        allowed_flags=frozenset({"--mode"}),
        value_flags=(("--mode", frozenset({"gain", "qualify", "calibrate"})),),
        required_flags=frozenset({"--mode"}), max_shape_positionals=0,
        trusted_entry=True, precision_policy="same_quant",
        semantic_module="enginetailor.models.qwen_image21.gate_semantic",
        default_timeout_seconds=10800,
    ),
    "enginetailor.models.mlx.gate_agent_text": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--mode"}),
        value_flags=(("--mode", frozenset({"gain", "qualify", "calibrate"})),),
        required_flags=frozenset({"--mode"}), max_shape_positionals=0,
        trusted_entry=True,
        semantic_module="enginetailor.models.mlx.gate_semantic_agent_text",
        default_timeout_seconds=7200,
    ),
    # Separately identified Qwen3 M4 real-answer workload. Trusted controller
    # bytes measure immutable candidate runtime; gain and qualification are
    # distinct prospective modes, never worker-controlled thresholds.
    "enginetailor.models.mlx.gate_realqa": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--mode"}),
        value_flags=(("--mode", frozenset({"gain", "qualify", "calibrate"})),),
        max_shape_positionals=0,
        trusted_entry=True,
        semantic_module="enginetailor.models.mlx.gate_semantic_realqa",
    ),
    # Final/public qualification also covers actual untapped no-draft Engine
    # on this experiment's frozen corpus. Historical tapped T1/block stays intact.
    "enginetailor.models.minicpm.gate_dspark_final": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.minicpm.smoke",
        trusted_entry=True,
        semantic_module="enginetailor.models.minicpm.gate_semantic_dspark",
    ),
    # Separate experiment, unchanged >=98% scorer, own frozen independent
    # oracle, actual official BF16 proposal/verification and state edges.
    "enginetailor.models.minicpm.gate_dspark": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.minicpm.smoke",
        trusted_entry=True,
        semantic_module="enginetailor.models.minicpm.gate_semantic_dspark",
    ),
    # MiniCPM5-2B on Apple M4: experiment-owned bilingual agent inputs,
    # independent HF/MPS reference trajectories, and corrupt-output control.
    # Owner amendment 2026-11-03: the registered module is the stability layer
    # and correctness is its own registered layer. Both hold a veto. Teacher
    # forcing is why one module could not do both -- it feeds the reference
    # token at every step, so semantic drift has no trajectory to grow along
    # (runs/minicpm5-wf-probe-4/INT8-DECISION.md, runs/minicpm5-wf-probe-7/).
    "enginetailor.models.minicpm.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--candidate-variant"}),
        value_flags=(("--candidate-variant", frozenset({"public", "candidate"})),),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.minicpm.smoke",
        semantic_module="enginetailor.models.minicpm.gate_semantic_agent",
    ),
    "enginetailor.models.qwen3.gate": GateCapability(
        precisions=frozenset({"bf16", "fp8"}),
        allowed_flags=frozenset({"--strict", "--fp8-baseline-attr"}),
    ),
    "enginetailor.models.llama.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    "enginetailor.models.qwen35.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    # Native Qwen3.5-122B-A10B block-FP8 correctness authority.  Its only
    # accepted argument binds the checkpoint-native FP8 baseline declaration;
    # workload shapes and the internal negative control are module-frozen.
    "enginetailor.models.qwen35.gate_moe": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(argv_suffix=(), expected_marker="GATE PASS"),
    ),
    # Provider-owned Qwen3.5-122B TP2 authority. The module hard-binds the
    # SGLang/model/provider identities, native semantic oracle, and protected
    # FlashInfer parity arm; the campaign may select only its declared FP8 cell.
    "enginetailor.models.qwen35.gate_sglang_tp2": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
    ),
    # Kimi-K3 SiTU operator authority.  The gate hard-binds the owner-pinned
    # SGLang source, K3 target geometry, one physical B200 lease, the plain
    # BF16/FP32 SiTU ABI, and the routed-expert MXFP8 group-128 post-quant ABI.
    # MXFP4 weight blocks remain group-32; the two group sizes are deliberately
    # distinct and gate-owned.  This is operator evidence, never a full-model
    # quality or throughput authority.
    "enginetailor.models.kimi.gate_k3_situ": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
    ),
    # GLM-5.2-FP8 whole-model correctness authority (campaign cell 20, M1.6).
    # The module hard-binds the checkpoint identity, the eager oracle it judges
    # against, its workload shapes, and the mandatory sparse stage above
    # index_topk=2048 — below that budget the DSA selection is the causal
    # prefix by construction, so a 1 K-only gate is blind to every indexer
    # defect. Its one accepted argument binds the checkpoint-native FP8
    # residency declaration; there is no second FP8 path to A/B against, so it
    # is a declaration and not a toggle. The control is the flag form, and the
    # gate prints its marker only when every measured stage rejected a
    # deliberately broken incremental decode.
    "enginetailor.gate_glm52": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(
            argv_suffix=("--negative-control",), expected_marker="CONTROL PASS"
        ),
        max_shape_positionals=0,
    ),
    # Apple MLX/Metal Qwen3-0.6B gate. The trusted module pins the workload
    # defaults. M2's unchanged public path passed 127/128, while the M1-derived
    # default reached only 123/128 on that device. Admit the exact public
    # baseline and two pre-registered, default-off parity-seam candidates for
    # bounded successor trials; the gate still judges each against PyTorch/MPS.
    "enginetailor.models.mlx.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--candidate-variant"}),
        value_flags=(("--candidate-variant", frozenset({"public", "fusion", "compile-seams"})),),
        max_shape_positionals=0,
    ),
    # Owner-reviewed real-question authority: fixed bilingual fixture and
    # PyTorch/MPS teacher trajectories; engineering prompt is timing only.
    "enginetailor.models.mlx.gate_questions": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--candidate-variant"}),
        value_flags=(("--candidate-variant", frozenset({"public", "fusion", "compile-seams"})),),
        max_shape_positionals=0,
    ),
    # Standalone M4 packaging lane: identical bilingual oracle protocol,
    # selected standalone runtime and the required public comparison only.
    "enginetailor.models.mlx.gate_m4": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--candidate-variant"}),
        value_flags=(("--candidate-variant", frozenset({"public", "fusion"})),),
        max_shape_positionals=0,
    ),
    # Pi05 VLA family gate (flow-matching action head; relerr bar in module).
    "enginetailor.models.pi05.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    # Wall-OSS VLA family gate (continuous normalized-action agreement).
    "enginetailor.models.walloss.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    # Oasis-500M world-model family gate (continuous latent-frame agreement).
    # No flags: the faithful command is the bare module, and the frame count is
    # the one allowed positional. enginetailor.models.oasis.gate_ref is the bootstrap
    # cross-check against open-oasis and is deliberately NOT registered.
    "enginetailor.models.oasis.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    # OMDepth / BridgeDepth stereo (external ENGINETAILOR_OMDEPTH_ROOT engine).
    # Amp path is fp16; contract precision class is fp16 (non-LLM).
    "enginetailor.models.omdepth.gate": GateCapability(
        precisions=frozenset({"fp16", "bf16"}),
        allowed_flags=frozenset(),
    ),
    # FLUX.1 AutoencoderKL decoder (continuous RGB-tensor agreement).
    # The faithful acceptance command is bare; --negative-control is a
    # sensitivity probe and therefore intentionally excluded here.
    "enginetailor.models.flux.gate_vae": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
    ),
    # Pinned GGUF execution through an external llama.cpp/Metal checkout. The
    # same quantized values are evaluated through candidate and native
    # kill-switch fallback paths in one binary.
    "enginetailor.models.llamacpp.gate_metal": GateCapability(
        precisions=frozenset({"q4_k_m"}),
        allowed_flags=frozenset(),
        precision_policy="same_quant",
        max_shape_positionals=0,
        smoke_module="enginetailor.models.llamacpp.smoke_metal",
    ),
    # Inkling-2-Mini through the external oMLX runtime on the Apple M5 Ultra.
    # The module binds the two pinned checkpoint revisions by content address,
    # the served model ids, the frozen prompt suite cut from this repository's
    # own documentation, and an independent oracle produced outside oMLX.  The
    # oracle pin is set (contracts.ORACLE_SHA256) and the gate still fails closed
    # on it.  No flags: the workload,
    # the arm and the corruption fraction are module-frozen, and the control is
    # the flag form that must convict half the positions.  The declared
    # precision is the closest registered name for a mixed NVFP4/MXFP8/BF16
    # checkpoint, not an exact description of the layout -- flagged in
    # targets/inkling2-mini-m5ultra-v1/ecosystem/review.md.
    "enginetailor.models.inkling2.gate": GateCapability(
        precisions=frozenset({"mlx_affine_q4_mixed_bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.inkling2.smoke",
    ),
    # Inkling-2-Mini through EngineTailor's in-tree native engine (campaign
    # inkling2-native-m5ultra). Acceptance is the pinned native judge's own
    # full-tier ADMITTED receipt for the exact commit: the module hash-pins the
    # judge config, recomputes the trusted evaluator digest from the runtime
    # worktree, re-derives the verdict from judge-written numbers, and fails on
    # any measured full-tier trial of the commit that is not ADMITTED. It runs
    # no model; the control convicts perturbed copies of the real evidence.
    # Registered by the campaign manager under owner delegation
    # (campaigns/inkling2-native-m5ultra/OWNER-NOTE-20261124T0716-manager-decides.md).
    # Trusted entry: the module bytes run from the control checkout, so task
    # bases that predate it are judged by the same reviewed code.
    # MiniMax-H3 through the vendored h3.c engine (task minimax-h3-native-engine). The gate
    # builds the checkout, runs the frozen cells and compares every frame sha256 plus the
    # decoded-PCM sha256 against the owner-frozen capture (Layer E). Negative control: seed 43.
    "enginetailor.models.minimax_h3.gate": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.minimax_h3.smoke",
        default_timeout_seconds=1800,
    ),
    # Campaign minimax-h3-native-m5ultra: acceptance is the pinned judge's own full-tier
    # ADMITTED receipt for the exact commit (orchestrate/minimax_h3_judge.py), re-derived from
    # the judge-written numbers. It runs no model; the control convicts perturbed evidence.
    # Stage 3 (owner 2026-12-03): ``--mode=optin`` accepts an opt-in trial only with the owner's
    # signed ADMITTED_OPTIN review; omitting --mode keeps the exact (default) admission gate.
    "enginetailor.models.minimax_h3.gate_judge": GateCapability(
        precisions=frozenset({"bf16"}),
        allowed_flags=frozenset({"--mode"}),
        value_flags=(("--mode", frozenset({"default", "optin"})),),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.minimax_h3.smoke",
        trusted_entry=True,
        default_timeout_seconds=600,
    ),
    "enginetailor.models.inkling2.gate_native_judge": GateCapability(
        precisions=frozenset({"mlx_affine_q4_mixed_bf16"}),
        allowed_flags=frozenset(),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.inkling2.smoke",
        trusted_entry=True,
        default_timeout_seconds=600,
    ),
    # Qwen4-35B-A3B-FP8 through the external oMLX runtime on the Apple M5 Ultra.
    # External lane: no model.py and no MODEL_SPECS entry; the model runs inside
    # oMLX and the gate judges what the server produces against a frozen capture
    # from oMLX's own unmodified path, because the bf16 reference graph (113.65 GB)
    # cannot be materialized on this 96 GiB box. The checkpoint is served at its
    # stored block-FP8 width, so the precision is fp8 and the one accepted argument
    # binds the checkpoint-native FP8 baseline declaration; there is no second FP8
    # path to A/B against, so it is a declaration. The control is the flag form that
    # must convict half the positions.
    "enginetailor.models.qwen4.gate_apxinf": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(
            argv_suffix=("--negative-control",), expected_marker="CONTROL PASS"
        ),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen4.native_smoke",
        default_timeout_seconds=1800,
    ),
    "enginetailor.models.qwen4.gate_native": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(
            argv_suffix=("--negative-control",), expected_marker="CONTROL PASS"
        ),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen4.native_smoke",
        default_timeout_seconds=1800,
    ),
    "enginetailor.models.qwen4.native_gate": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(
            argv_suffix=("--negative-control",), expected_marker="CONTROL PASS"
        ),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen4.native_smoke",
        default_timeout_seconds=1800,
    ),
    "enginetailor.models.qwen4.gate": GateCapability(
        precisions=frozenset({"fp8"}),
        allowed_flags=frozenset({"--fp8-baseline-attr"}),
        control=ControlInvocation(
            argv_suffix=("--negative-control",), expected_marker="CONTROL PASS"
        ),
        max_shape_positionals=0,
        smoke_module="enginetailor.models.qwen4.smoke",
        default_timeout_seconds=5400,
    ),
}

_POSITIVE_INT_RE = re.compile(r"[1-9][0-9]*\Z")


def capability(module: str) -> GateCapability:
    try:
        return GATES[module]
    except KeyError as exc:
        raise ValueError(
            f"unregistered acceptance gate {module!r}; owner review is required"
        ) from exc


def validate_invocation(
    module: str,
    argv: list[str],
    *,
    precision: str,
    fp8_baseline_attr: str,
) -> GateCapability:
    """Validate the complete faithful argv against a gate's capability."""
    registered = capability(module)
    if precision not in registered.precisions:
        raise ValueError(
            f"{module} does not support precision={precision!r} as an "
            "acceptance authority"
        )
    if len(argv) < 3 or argv[0] not in ("python", "python3"):
        raise ValueError("gate_command must start with 'python -m' or 'python3 -m'")
    if argv[1:3] != ["-m", module]:
        raise ValueError(
            f"gate_command must directly invoke declared gate_module {module!r}"
        )

    positionals: list[str] = []
    seen_flags: set[str] = set()
    fp8_values: list[str] = []
    value_flags = dict(registered.value_flags)
    for argument in argv[3:]:
        if argument == "--negative-control" or argument.startswith(
            "--negative-control="
        ):
            raise ValueError(
                "gate_command must describe the faithful gate, not "
                "--negative-control"
            )
        if argument.startswith("--"):
            name, separator, value = argument.partition("=")
            if name not in registered.allowed_flags:
                raise ValueError(f"{module} does not register gate flag {name!r}")
            if name == "--fp8-baseline-attr":
                if not separator or not value:
                    raise ValueError("--fp8-baseline-attr requires '=NAME'")
                fp8_values.append(value)
            elif name in value_flags:
                if not separator or value not in value_flags[name]:
                    raise ValueError(
                        f"{name} requires one of {sorted(value_flags[name])} as '=VALUE'"
                    )
            elif separator:
                raise ValueError(f"{name} does not accept a value")
            if name in seen_flags:
                raise ValueError(f"duplicate gate flag {name}")
            seen_flags.add(name)
            continue
        positionals.append(argument)

    if not registered.required_flags <= seen_flags:
        raise ValueError("gate_command lacks required explicit selection flag")
    if len(positionals) > registered.max_shape_positionals:
        if registered.max_shape_positionals == 0:
            raise ValueError(f"{module} does not register positional gate arguments")
        raise ValueError("gate shape must be at most one positive integer")
    if positionals and not _POSITIVE_INT_RE.fullmatch(positionals[0]):
        raise ValueError("gate shape must be at most one positive integer")

    if precision == "fp8":
        if fp8_values != [fp8_baseline_attr]:
            raise ValueError(
                "fp8 gate_command must contain exactly one matching "
                f"--fp8-baseline-attr={fp8_baseline_attr}"
            )
    elif fp8_values:
        raise ValueError("bf16 gate_command must not set --fp8-baseline-attr")
    return registered
