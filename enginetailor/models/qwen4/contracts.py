"""Pinned contract for Qwen4-35B-A3B-FP8 on the external oMLX runtime.

This lane is an **external runtime integration**: the model executes inside
oMLX 0.8.2 and EngineTailor never reimplements its kernels.  The lane therefore
ships no ``model*.py`` and no ``MODEL_SPECS`` entry, exactly like the
``inkling2``, ``mlx`` and ``llamacpp`` lanes.

Every number here is a measured or published identity, not a tuning knob.
Changing one is an owner decision, because the diff is the review.

Sources for the constants:

* checkpoint identities -- the Hugging Face LFS object id of every shard and of
  each small pinned file, read from the pinned snapshot;
* architecture assertions -- ``config.json`` of revision
  ``7e689cc8aa1658cac9c3186dacd502852f312385``;
* the frozen capture -- produced by this lane's own runner from the unmodified
  oMLX path (``python -m enginetailor.models.qwen4.gate --write-capture``).
  There is no independent oracle: the bf16 reference graph is 113.65 GB on a
  96 GiB box, so the anchor is oMLX's own unmodified path plus teacher-forced
  top-1.

The lane needs nothing but the standard library: it speaks HTTP to the server.
There is no import of ``mlx``, ``mlx_lm`` or ``mlx_vlm`` anywhere in the lane,
so importing the package can never load a multi-gigabyte runtime.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping

# --------------------------------------------------------------------------
# Environment
# --------------------------------------------------------------------------

DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 8124
DEFAULT_MODEL_ROOT = "~/qwen4-modeldir"
REQUEST_TIMEOUT_SECONDS = 3600.0

# The serving command is part of the contract.  ``--no-cache`` is load-bearing:
# the gate and the bench run the same windows repeatedly, and with prefix reuse
# enabled every run after the first would prefila a cached prefix and report a
# different window than the first.  The ``cached_tokens == 0`` check in the gate
# and the bench enforces it.
SERVER_BINARY = "/Applications/oMLX.app/Contents/MacOS/omlx-cli"
SERVER_HEADLESS = True
SERVER_DISABLE_CACHE = True

# oMLX resolves every mutable startup input -- ``settings.json``,
# ``model_settings.json``, logs, cache, usage -- under one **base path**, default
# ``~/.omlx``, and the server rewrites ``settings.json`` there at every startup.
# A lane that lets the server pick the default base path measures whatever the
# last writer left in that file.  The frozen capture was authored under a
# ``balanced (guard on)`` settings.json, and a later run resolved the same window
# differently under an ``aggressive (guard off)`` file, so the served result
# tracked a file the lane did not own.
#
# The lane therefore ships its own base path: a versioned ``settings.json`` and
# ``model_settings.json``, installed into a lane-owned directory and selected
# with the supported ``--base-path`` flag.  The user's ``~/.omlx`` is never read
# and never written by this lane.
OMLX_PIN_DIRNAME = "omlx-pin"
OMLX_SETTINGS_PIN_FILENAME = "settings.json"
OMLX_MODEL_SETTINGS_PIN_FILENAME = "model_settings.json"
OMLX_SETTINGS_PIN_SHA256 = (
    "4800fa9a5268fab8e9dab6d06decad831539240d61d3c9f6dafbaf1f3d3978d1"
)
OMLX_MODEL_SETTINGS_PIN_SHA256 = (
    "4f8fa1304522c66003b5ae68347224020cca5b89aef8dda1fff00edd87e521c0"
)
# The runtime behaviour the pin fixes.  ``--no-cache`` is a flag; the memory
# guard is a ``settings.json`` field.  The guard's throttle is the one prefill
# branch that reacts to the machine's live memory state, so the pin turns the
# guard off: the prefill path stays the fixed wide step no matter what other
# apps are doing.
OMLX_PINNED_GUARD_ENABLED = False
OMLX_PINNED_GUARD_TIER = "aggressive"
OMLX_PINNED_CHUNKED_PREFILL = False
OMLX_BASE_PATH_ENV = "ENGINETAILOR_QWEN4_OMLX_BASE"

# The FP8 checkpoint declares ``model_type: qwen4_moe``.  oMLX 0.8.2's Qwen4
# path keys on ``qwen4_exp`` and its ``MODEL_REMAPPING`` carries no alias, so
# the served directory is a symlink farm whose only divergence from the pinned
# snapshot is a ``config.json`` copy with ``model_type`` flipped to
# ``qwen4_exp``.  No weight byte differs.  The pristine ``qwen4_moe`` snapshot
# stays the content-addressed authority this module verifies.
CONFIG_MODEL_TYPE = "qwen4_moe"
SERVED_MODEL_TYPE = "qwen4_exp"

REPOSITORY = "Qwen/Qwen4-35B-A3B-FP8"
REVISION = "7e689cc8aa1658cac9c3186dacd502852f312385"

# oMLX discovers models by subdirectory name; that name is the served id.
SERVED_DIRNAME = "Qwen4-35B-A3B-FP8"


def server_argv(
    runtime: "Runtime",
    *,
    binary: str = SERVER_BINARY,
    model_dir: Path | None = None,
    headless: bool = SERVER_HEADLESS,
    api_key: str = "",
    base_path: Path | None = None,
    install_pin: bool = True,
) -> list[str]:
    """The pinned launch command for the oMLX server this lane measures.

    The command selects the lane's own oMLX base path, so the server reads the
    versioned settings pin instead of the user's ``~/.omlx/settings.json``.  The
    pin is reinstalled here, so a caller that builds this command cannot start a
    server on an unpinned configuration by accident.
    """
    base = Path(base_path) if base_path is not None else omlx_base_path()
    if install_pin:
        install_settings_pin(base)
    argv = [
        binary,
        "serve",
        "--model-dir",
        str(model_dir if model_dir is not None else runtime.model_root),
        "--host",
        runtime.host,
        "--port",
        str(runtime.port),
        "--base-path",
        str(base),
    ]
    if headless:
        argv.append("--headless")
    if SERVER_DISABLE_CACHE:
        argv.append("--no-cache")
    if api_key:
        argv.extend(["--api-key", api_key])
    return argv


def omlx_pin_dir() -> Path:
    """The versioned oMLX settings pin shipped with the lane."""
    return Path(__file__).resolve().with_name(OMLX_PIN_DIRNAME)


def omlx_base_path(environ: Mapping[str, str] | None = None) -> Path:
    """The lane-owned oMLX base path; the user's ``~/.omlx`` is never used."""
    env = os.environ if environ is None else environ
    raw = env.get(OMLX_BASE_PATH_ENV, "")
    if raw:
        return Path(raw).expanduser().resolve()
    return (Path.home() / "Library/Caches/enginetailor/qwen4-omlx-base").resolve()


def install_settings_pin(base_path: Path | None = None) -> dict[str, object]:
    """Install the versioned settings pin into the lane's oMLX base path.

    Idempotent: the pinned ``settings.json`` and ``model_settings.json`` are
    copied in on every call, so a server started by this lane always reads the
    same configuration.  Each source file is content-addressed; a drifted pin
    fails here rather than measuring.
    """
    base = Path(base_path) if base_path is not None else omlx_base_path()
    pin_dir = omlx_pin_dir()
    installed: dict[str, str] = {}
    for name, digest in (
        (OMLX_SETTINGS_PIN_FILENAME, OMLX_SETTINGS_PIN_SHA256),
        (OMLX_MODEL_SETTINGS_PIN_FILENAME, OMLX_MODEL_SETTINGS_PIN_SHA256),
    ):
        source = pin_dir / name
        if not source.is_file():
            raise RuntimeError(f"the oMLX settings pin is missing: {source}")
        actual = sha256_file(source)
        if actual != digest:
            raise RuntimeError(f"oMLX pin {name} SHA-256 mismatch: {actual} != {digest}")
        base.mkdir(parents=True, exist_ok=True)
        (base / name).write_bytes(source.read_bytes())
        installed[name] = digest
    return {"base_path": str(base), "files": installed}


# The one line the oMLX server logs at startup naming the effective guard.
_TIER_LOG_PREFIX = "Memory guard tier: "


def expected_tier_line() -> str:
    state = "guard on" if OMLX_PINNED_GUARD_ENABLED else "guard off"
    return f"{OMLX_PINNED_GUARD_TIER} ({state})"


def verify_settings_pin(base_path: Path | None = None) -> dict[str, object]:
    """Confirm the served runtime matches the pin, and fail closed when it does not.

    Reads the base path the server rewrites at startup -- ``settings.json`` (the
    memory and scheduler fields) and ``logs/server.log`` (the guard tier the
    engine logged).  A server started without the lane's ``--base-path`` leaves a
    different or absent file, and this check refuses to measure.
    """
    base = Path(base_path) if base_path is not None else omlx_base_path()
    settings_file = base / "settings.json"
    if not settings_file.is_file():
        raise RuntimeError(
            "the oMLX server was not started with the lane's base path: "
            f"{settings_file} is absent. Start it from contracts.server_argv()."
        )
    settings = json.loads(settings_file.read_text(encoding="utf-8"))
    memory = settings.get("memory") or {}
    scheduler = settings.get("scheduler") or {}
    failures: list[str] = []
    if bool(memory.get("prefill_memory_guard")) != OMLX_PINNED_GUARD_ENABLED:
        failures.append(f"memory.prefill_memory_guard={memory.get('prefill_memory_guard')!r}")
    if memory.get("memory_guard_tier") != OMLX_PINNED_GUARD_TIER:
        failures.append(f"memory.memory_guard_tier={memory.get('memory_guard_tier')!r}")
    if bool(scheduler.get("chunked_prefill")) != OMLX_PINNED_CHUNKED_PREFILL:
        failures.append(f"scheduler.chunked_prefill={scheduler.get('chunked_prefill')!r}")
    log_file = base / "logs/server.log"
    logged_tier = ""
    if log_file.is_file():
        for line in log_file.read_text(errors="replace").splitlines():
            if _TIER_LOG_PREFIX in line:
                logged_tier = line.split(_TIER_LOG_PREFIX, 1)[1].strip()
    if logged_tier != expected_tier_line():
        failures.append(f"logged tier {logged_tier!r}")
    if failures:
        raise RuntimeError(
            "the served oMLX runtime does not match the lane's settings pin ("
            + "; ".join(failures)
            + f"); expected {expected_tier_line()!r} from {base}"
        )
    return {
        "base_path": str(base),
        "expected_tier": expected_tier_line(),
        "logged_tier": logged_tier,
        "settings_pin_sha256": OMLX_SETTINGS_PIN_SHA256,
        "model_settings_pin_sha256": OMLX_MODEL_SETTINGS_PIN_SHA256,
    }


# --------------------------------------------------------------------------
# Arms
# --------------------------------------------------------------------------

# Two runtime configurations of ONE checkpoint.  There is no per-configuration
# artifact: both arms read the pinned directory above.
MTP_OFF_ARM = "mtp_off"
MTP_ON_ARM = "mtp_on"
ARMS = (MTP_OFF_ARM, MTP_ON_ARM)

# The precision token the contract vocabulary carries for a block-FP8
# checkpoint served at its stored width.  ``--fp8-baseline-attr`` binds the
# declaration; it is a declaration, not a second path to A/B against, because
# this checkpoint has exactly one fp8 execution path in oMLX.
PRECISION = "fp8"
FP8_BASELINE_ATTR = "omlx_qwen4_checkpoint_native_blockwise_fp8"

# oMLX names the speculative-decode switches this way (model_settings.py).  The
# anchor arm is MTP off, which is also oMLX's default for this model type.
MTP_DRAFT_KEYS = ("mtp_enabled", "dflash_enabled", "vlm_mtp_enabled")


# --------------------------------------------------------------------------
# The pinned checkpoint
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Checkpoint:
    """One pinned serving directory, identified by content, not by path."""

    directory: str
    repository: str
    revision: str
    config_sha256: str
    index_sha256: str
    tokenizer_config_sha256: str
    tokenization_sha256: str
    tiktoken_sha256: str
    generation_config_sha256: str
    shards: tuple[tuple[str, int, str], ...]

    @property
    def model_id(self) -> str:
        return self.directory


CHECKPOINT = Checkpoint(
    directory=SERVED_DIRNAME,
    repository=REPOSITORY,
    revision=REVISION,
    config_sha256="fd8c8182b75563f52bec557fabaa54b451dbb2a34ae80e2d641cf1c3ea51e70f",
    index_sha256="2b2c439ee21216b63d9fb49fe214c37f527077f4b40454a34c6e87ced12c0d28",
    tokenizer_config_sha256="905ca410d792e6ac350c8b3047f49ea51ab5e9a2e83f054226a68cf458112d15",
    tokenization_sha256="ce4252e2cbc736892abbb28b20270c3aa72246c42699367d926de1128e6eaa18",
    tiktoken_sha256="8dde380a6405e935f5de16a99eb61c824f3f814dd1ed298784c72babb7a03cdd",
    generation_config_sha256="fd7aeda4b1c5c23c80381ab32a06bde66a1da9a0266a3ae75eff7395c83a09fc",
    shards=(
        ("model-00001-of-00033.safetensors", 1920045114, "590b39795890b183ec2611a98426cb940769ab4ed0ec99d37c1483dc93250554"),
        ("model-00002-of-00033.safetensors", 1920044992, "1b259768572b67f4d552398fd02d9392c6b97541473bcac720cdfd80357d8a0d"),
        ("model-00003-of-00033.safetensors", 1920044992, "7232efe5ad1b509f5395b4161fb53de238432e35c72b0e97ff441ccac0840053"),
        ("model-00004-of-00033.safetensors", 1920044992, "4edb8b804706f1c2c079846688cdeb317cbd71517e5f66626a48f4e31899f3ca"),
        ("model-00005-of-00033.safetensors", 1920044992, "2f7cf2fbc45bb3a070e7a1fe06d351485a2ce24078a211986a6af3b68989aa1b"),
        ("model-00006-of-00033.safetensors", 1920044992, "65b02d642526b9c88498b226e6fe268ad28013e8885ed325847d1e49e758376d"),
        ("model-00007-of-00033.safetensors", 1920044992, "14c77631d60cf2bbcf18de77ed508943194b52a5653a3f1777d02fce7002f95f"),
        ("model-00008-of-00033.safetensors", 1920044992, "0c1f67f91b7427f3302d025fb83e82e06664c39dec09d894b2ac0014b78611a3"),
        ("model-00009-of-00033.safetensors", 1920045000, "f4e6292823969e6255073f9d4512ee1b9730ccf5514c1bbafc4beab2f39dbba6"),
        ("model-00010-of-00033.safetensors", 1920045000, "25bca5d4e2298594af8968bea60b4ca6031c2d7f97aafb47b41636114c349d8d"),
        ("model-00011-of-00033.safetensors", 1841239424, "dcf8a4a0de7b8ec037346419730efa457c6c9af816e0e1b7793c3e2f3612e3f8"),
        ("model-00012-of-00033.safetensors", 1880020064, "0fe1c383327a46b88fb6d5b575b625a9bf25de4186c2944186655846d6c4eef0"),
        ("model-00013-of-00033.safetensors", 1611445048, "1ccd75d58b0acbbcd293bf880ff22cd9410a2af8ae8cd0c3d7e506f57b085d8c"),
        ("model-00014-of-00033.safetensors", 1611445048, "7fedd361d91743099116970af1618aed011337eab391bc9ea4910cb3a485fee5"),
        ("model-00015-of-00033.safetensors", 1611445048, "1f701e139138ea97f8d78224f15a4238906cc8bdff7a636cf98e41159eabe6cb"),
        ("model-00016-of-00033.safetensors", 1611446584, "994f5895c63e83e04094fe0d1de00d1952c5d9fcf1ed6a0aa8e2456e54868027"),
        ("model-00017-of-00033.safetensors", 1611513792, "e18e5f4039ec4a64fa876679544cddde10a9391a229a42c3f49b73f7e825d5cf"),
        ("model-00018-of-00033.safetensors", 1611448120, "c8064280afc7f6f5db62a0b440fab295143bbb733206c70c0fdcc9ba03f34d25"),
        ("model-00019-of-00033.safetensors", 1628225560, "2638b74dec33c509cc40747582221690321afc7a137ad73e23e6b603033745da"),
        ("model-00020-of-00033.safetensors", 1613611120, "a7a852d73d7f667ec5dc8134e905aefc481bcaf37c59be99cc637cd76f5a1274"),
        ("model-00021-of-00033.safetensors", 1615642608, "b274bbd769a5336ae1d0349429d559f5d3856359be3bded0ae24b6801f055fb2"),
        ("model-00022-of-00033.safetensors", 1611448120, "4688193b50b7c161d9eec8c54517f7daa780efce5e55b6d91b2943bc430de7f4"),
        ("model-00023-of-00033.safetensors", 1611464648, "c0b41f8fdcea2908d02fb919d16251b13c7a8cb8e9ed0b474a5ec5dcf855f596"),
        ("model-00024-of-00033.safetensors", 1611448120, "0f751896eeb14d9a1d2b1d5e06d5bcff6286ac2dd9c42c6f19a53184c0d1b1ab"),
        ("model-00025-of-00033.safetensors", 1612496832, "1fcc83952a05816836530bce4eb7157a4205b88bb6f98a115b2b92c5ace8c9b9"),
        ("model-00026-of-00033.safetensors", 1611448120, "eea002917b42fc5943672758014f188b0367834ae89e05c25703580045292891"),
        ("model-00027-of-00033.safetensors", 1682752024, "99c8abd88da7007b948b3f247c7376b1fb57caf6cb2c6a47ccb68589f5820180"),
        ("model-00028-of-00033.safetensors", 1613545432, "90df3470c7652c5e9afd5a9b31df9dc249fd0d5e08314d50fde5f8bda69f81f5"),
        ("model-00029-of-00033.safetensors", 1611513808, "fb4b395a1b844972323c5d23963643b5a014373f0ed5ebe0f958e6bfdd0900f5"),
        ("model-00030-of-00033.safetensors", 1611464648, "056888b2ef57e7e69a7ca0af343189f766272c7984835fb486ba40edae4ffe92"),
        ("model-00031-of-00033.safetensors", 2380878184, "6385e3652e9c88b27815a6691cbae6fec1050d811df4241acfd972b3f8a62b13"),
        ("model-00032-of-00033.safetensors", 3983573400, "7ad456cde15e2595153a58985c5fc7adc7173f0d848b1b80d83d8cb65d4c82b7"),
        ("model-00033-of-00033.safetensors", 1775814456, "bce1b59b7063c104c42f02f646120f041233cf26f05ecaf59ad9e7207a96cc4c"),
    ),
)

CHECKPOINTS = {MTP_OFF_ARM: CHECKPOINT, MTP_ON_ARM: CHECKPOINT}


def checkpoint_for(arm: str) -> Checkpoint:
    """Resolve an arm name to the one checkpoint both arms share."""
    if arm not in ARMS:
        raise ValueError(f"unknown arm {arm!r}; expected one of {list(ARMS)}")
    return CHECKPOINT


# --------------------------------------------------------------------------
# Architecture assertions
# --------------------------------------------------------------------------

# Dotted paths into the pristine ``config.json``.  The pin cannot be served
# unless it satisfies every one of them.
ARCHITECTURE_ASSERTIONS: tuple[tuple[str, object], ...] = (
    ("architectures", ["Qwen4MoeForConditionalGeneration"]),
    ("model_type", CONFIG_MODEL_TYPE),
    ("tie_word_embeddings", False),
    ("quantization_config.quant_method", "fp8"),
    ("quantization_config.weight_block_size", [128, 128]),
    ("text_config.model_type", "qwen4_moe_text"),
    ("text_config.num_hidden_layers", 40),
    ("text_config.hidden_size", 2048),
    ("text_config.num_attention_heads", 16),
    ("text_config.num_key_value_heads", 2),
    ("text_config.head_dim", 256),
    ("text_config.vocab_size", 248320),
    ("text_config.num_experts", 256),
    ("text_config.num_experts_per_tok", 8),
    ("text_config.shared_expert_intermediate_size", 512),
    ("text_config.moe_intermediate_size", 512),
    ("text_config.full_attention_interval", 4),
    ("text_config.indexer_budget", 2048),
    ("text_config.indexer_compress_ratio", 4),
    ("text_config.hc_count", 4),
    ("text_config.ple_layer_ids", [2]),
    ("text_config.max_position_embeddings", 1048576),
    ("text_config.rms_norm_eps", 1e-06),
    ("text_config.mtp_num_hidden_layers", 1),
    ("text_config.ngram_size", 3),
    ("text_config.mtp.num_hidden_layers", 1),
    ("vision_config.model_type", "qwen4_moe_vision"),
)


def full_attention_layers(layer_types: object) -> tuple[int, ...]:
    """Layer indices whose attention is full (not linear) from ``layer_types``."""
    if not isinstance(layer_types, (list, tuple)):
        raise RuntimeError("text_config.layer_types is not a list")
    return tuple(
        index for index, kind in enumerate(layer_types) if kind == "full_attention"
    )


# --------------------------------------------------------------------------
# Frozen workload
# --------------------------------------------------------------------------

# The three frozen windows, cut from this repository's own EXPERIENCE.md at the
# same lengths the inkling2 lane froze so the same bench and capture tooling
# applies unchanged.  The windows are frozen in the capture artifact rather than
# sliced live: a live slice has no end, and EXPERIENCE.md is rewritten after
# every verified win, so pinning it would make the gate fail on unrelated
# commits.
CAPTURE_FILENAME = "qwen4-capture.json"
CAPTURE_SCHEMA = "enginetailor.qwen4-capture.v1"
CAPTURE_SOURCE_FILE = "EXPERIENCE.md"
# Filled in by the authoring run.  While it is a placeholder the lane fails
# closed: a capture nobody pinned is a capture nobody reviewed.
CAPTURE_SHA256 = "354ee9bbb63b5811983cb7ac44916a9b0b813eb754917d4d64a56fbb2136c8a4"

WINDOW_IDS = ("e1k", "e4k", "e16k")
WINDOW_TOKENS = (1024, 4096, 16384)

MAX_TOKENS = 128
TEMPERATURE = 0.0
TOP_P = 1.0
SEED = 1234
# The model's own stop token does not end generation: every arm must produce
# exactly MAX_TOKENS tokens or the decode comparison is measuring less work in
# one arm than in another.
IGNORE_EOS = True
# Qwen4 has no reasoning channel; the field is sent for parity with the shared
# runner and pinned at zero so a channel split can never move between arms.
THINKING_BUDGET = 0
LOGPROBS = True

# Fixed envelope.  The server applies the checkpoint's own chat template.
SYSTEM_MESSAGE = (
    "You are a careful technical writer. Continue the user's material in the "
    "same register and do not summarise it."
)
USER_INSTRUCTION = "Continue the following passage. Do not add commentary.\n\n"

# Acceptance thresholds.  Top-1 agreement is measured per generated position.
# This anchor is oMLX's own unmodified path, which is weaker than an independent
# oracle; the floor and the control ceiling match the flask the lane inherits.
TOP1_FLOOR = 98.0
CONTROL_CEILING = 50.0
CONTROL_CORRUPTION_FRACTION = 0.5


# --------------------------------------------------------------------------
# Environment resolution
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Runtime:
    model_root: Path
    host: str
    port: int
    timeout: float

    @property
    def base_url(self) -> str:
        return f"http://{self.host}:{self.port}"

    @property
    def served_dir(self) -> Path:
        return self.model_root / SERVED_DIRNAME


def snapshot_dir() -> Path:
    """The pinned Hugging Face snapshot, by the cache layout, not by an env var."""
    hub = Path(os.environ.get("HF_HUB_CACHE", "~/.cache/huggingface/hub")).expanduser()
    return hub / f"models--{REPOSITORY.replace('/', '--')}" / "snapshots" / REVISION


def runtime_from_env(environ: Mapping[str, str] | None = None) -> Runtime:
    env = os.environ if environ is None else environ
    raw_root = env.get("ENGINETAILOR_QWEN4_MODEL_ROOT", DEFAULT_MODEL_ROOT)
    if not raw_root:
        raise ValueError("ENGINETAILOR_QWEN4_MODEL_ROOT must not be empty")
    model_root = Path(raw_root).expanduser()
    if not model_root.is_absolute():
        raise ValueError("ENGINETAILOR_QWEN4_MODEL_ROOT must be an absolute path")
    raw_port = env.get("ENGINETAILOR_QWEN4_PORT", str(DEFAULT_PORT))
    try:
        port = int(raw_port)
    except ValueError as exc:
        raise ValueError("ENGINETAILOR_QWEN4_PORT must be an integer") from exc
    if not 1 <= port <= 65535:
        raise ValueError("ENGINETAILOR_QWEN4_PORT must be in [1, 65535]")
    return Runtime(
        model_root=model_root.resolve(),
        host=env.get("ENGINETAILOR_QWEN4_HOST", DEFAULT_HOST),
        port=port,
        timeout=float(env.get("ENGINETAILOR_QWEN4_TIMEOUT", str(REQUEST_TIMEOUT_SECONDS))),
    )


# --------------------------------------------------------------------------
# Verification
# --------------------------------------------------------------------------


def sha256_file(path: Path, *, chunk: int = 1 << 22) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(chunk), b""):
            digest.update(block)
    return digest.hexdigest()


def _large_file(
    path: Path, size: int, digest: str, label: str, *, content: bool
) -> str | None:
    """Verify a multi-gigabyte tensor file; return the digest actually measured.

    ``content=False`` degrades to a size check and returns ``None``, which is how
    the evidence says so.  That mode is weaker: an interrupted parallel download
    leaves a fully allocated file of exactly the right length.
    """
    if not path.is_file():
        raise RuntimeError(f"missing pinned {label}: {path}")
    actual_size = path.stat().st_size
    if actual_size != size:
        raise RuntimeError(f"{label} size mismatch: {actual_size} != {size}")
    if not content:
        return None
    actual = sha256_file(path)
    if actual != digest:
        raise RuntimeError(
            f"{label} SHA-256 mismatch: {actual} != {digest} "
            "(a truncated parallel download has the right length and the wrong content)"
        )
    return actual


def _small_file(path: Path, digest: str, label: str) -> str:
    if not path.is_file():
        raise RuntimeError(f"missing pinned {label}: {path}")
    actual = sha256_file(path)
    if actual != digest:
        raise RuntimeError(f"{label} SHA-256 mismatch: {actual} != {digest}")
    return actual


def _dotted(config: Mapping[str, object], path: str) -> object:
    node: object = config
    for part in path.split("."):
        if not isinstance(node, Mapping) or part not in node:
            return _MISSING
        node = node[part]
    return node


class _Missing:
    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return "<missing>"


_MISSING = _Missing()


def assert_architecture(config: Mapping[str, object]) -> dict[str, object]:
    """Check the frozen architecture assertions and return measured facts."""
    failures = []
    for path, expected in ARCHITECTURE_ASSERTIONS:
        actual = _dotted(config, path)
        if actual is _MISSING:
            failures.append(f"{path} is absent")
        elif actual != expected:
            failures.append(f"{path} = {actual!r}, expected {expected!r}")
    text = config.get("text_config")
    if not isinstance(text, Mapping):
        raise RuntimeError("config.json has no text_config object")
    full = full_attention_layers(text.get("layer_types"))
    expected_full = tuple(range(3, int(text["num_hidden_layers"]), 4))
    if full != expected_full:
        failures.append(
            f"full_attention layers {full!r} != every-4th {expected_full!r}"
        )
    if failures:
        raise RuntimeError("architecture assertions failed: " + "; ".join(failures))
    return {
        "hidden_layers": int(text["num_hidden_layers"]),
        "full_attention_layers": len(full),
        "linear_attention_layers": int(text["num_hidden_layers"]) - len(full),
    }


def verify_checkpoint(*, content: bool = True) -> dict[str, object]:
    """Verify the pinned snapshot byte for byte and return the digests measured."""
    checkpoint = CHECKPOINT
    directory = snapshot_dir()
    if not directory.is_dir():
        raise RuntimeError(f"pinned snapshot is missing: {directory}")
    files = [
        {
            "name": name,
            "sha256": _small_file(directory / name, digest, name),
        }
        for name, digest in (
            ("config.json", checkpoint.config_sha256),
            ("model.safetensors.index.json", checkpoint.index_sha256),
            ("tokenizer_config.json", checkpoint.tokenizer_config_sha256),
            ("tokenization_qwen4.py", checkpoint.tokenization_sha256),
            ("tiktoken.model", checkpoint.tiktoken_sha256),
            ("generation_config.json", checkpoint.generation_config_sha256),
        )
    ]
    for name, size, digest in checkpoint.shards:
        files.append(
            {
                "name": name,
                "bytes": size,
                "sha256": _large_file(directory / name, size, digest, name, content=content),
            }
        )
    config = json.loads((directory / "config.json").read_text())
    facts = assert_architecture(config)
    index = json.loads((directory / "model.safetensors.index.json").read_text())
    tensors = sorted(set(index["weight_map"].values()))
    expected_shards = sorted(name for name, _, _ in checkpoint.shards)
    if tensors != expected_shards:
        raise RuntimeError(f"index names {tensors}, contract pins {expected_shards}")
    return {
        "model_id": checkpoint.model_id,
        "repository": checkpoint.repository,
        "revision": checkpoint.revision,
        "directory": str(directory),
        "content_verified": content,
        "files": files,
        "shards": len(checkpoint.shards),
        "tensor_bytes": sum(size for _, size, _ in checkpoint.shards),
        **facts,
    }


# --------------------------------------------------------------------------
# Frozen capture
# --------------------------------------------------------------------------


def capture_path() -> Path:
    return Path(__file__).resolve().with_name(CAPTURE_FILENAME)


def build_windows(capture: Mapping[str, object]) -> list[dict[str, object]]:
    """Return the capture's windows as raw text windows, in contract order."""
    windows = capture.get("windows")
    if not isinstance(windows, Mapping):
        raise RuntimeError("capture has no windows object")
    out = []
    for window_id in WINDOW_IDS:
        window = windows.get(window_id)
        if not isinstance(window, Mapping):
            raise RuntimeError(f"capture is missing window {window_id!r}")
        out.append(
            {
                "id": window_id,
                "tokens": int(window["declared_tokens"]),
                "text": str(window["text"]),
                "start_character": int(window["start_character"]),
                "end_character": int(window["end_character"]),
                "reference": list(window["reference"]),
            }
        )
    return out


def load_capture() -> dict:
    """Load and verify the frozen capture (the lane's only anchor)."""
    pin = CAPTURE_SHA256
    if not pin or pin == "PENDING_SUBSTRATE":
        raise RuntimeError(
            "the frozen capture is unpinned (CAPTURE_SHA256 in "
            "enginetailor/models/qwen4/contracts.py); author it from the "
            "unmodified oMLX path and record its content address before the "
            "gate may pass"
        )
    path = capture_path()
    if not path.is_file():
        raise RuntimeError(f"frozen capture is missing: {path}")
    actual = sha256_file(path)
    if actual != pin:
        raise RuntimeError(f"frozen capture SHA-256 mismatch: {actual} != {pin}")
    payload = json.loads(path.read_text(encoding="utf-8"))
    if payload.get("schema") != CAPTURE_SCHEMA:
        raise RuntimeError(
            f"frozen capture schema {payload.get('schema')!r} != {CAPTURE_SCHEMA!r}"
        )
    target = payload.get("target") or {}
    if target.get("revision") != REVISION:
        raise RuntimeError(
            f"frozen capture was produced from revision {target.get('revision')!r}, "
            f"not the pinned {REVISION!r}"
        )
    if target.get("model_id") != SERVED_DIRNAME:
        raise RuntimeError(f"frozen capture model_id {target.get('model_id')!r} != {SERVED_DIRNAME!r}")
    windows = payload.get("windows")
    if not isinstance(windows, Mapping) or set(windows) != set(WINDOW_IDS):
        raise RuntimeError(f"frozen capture must hold exactly {list(WINDOW_IDS)}")
    for window_id in WINDOW_IDS:
        entry = windows[window_id]
        reference = entry.get("reference") if isinstance(entry, Mapping) else None
        if not isinstance(reference, list) or len(reference) != MAX_TOKENS:
            raise RuntimeError(
                f"frozen capture window {window_id} must hold exactly {MAX_TOKENS} "
                "reference tokens"
            )
        if not all(isinstance(token, str) for token in reference):
            raise RuntimeError(f"frozen capture window {window_id} has non-string tokens")
    return payload
