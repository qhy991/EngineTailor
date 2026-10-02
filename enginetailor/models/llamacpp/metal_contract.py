"""Pinned external-runtime contract for Qwen3.5-2B GGUF on llama.cpp/Metal."""

from __future__ import annotations

import hashlib
import json
import os
import platform
import re
import struct
import subprocess
from dataclasses import dataclass
from pathlib import Path
from typing import Mapping, Sequence


MODEL_NAME = "Qwen_Qwen3.5-2B-Q4_K_M.gguf"
MODEL_SIZE = 1_396_198_496
MODEL_SHA256 = "57a1085840f497d764a7fc5d346922dbde961efb54cc792ea81d694fd846a1d8"
BASE_COMMIT = "030ebb558"
CANDIDATE_COMMIT = "dafeb464e"
PROFILES = frozenset({"fallback", "q4", "swiglu", "combined"})
Q4_SWITCH = "GGML_METAL_QWEN35_Q4_K_DISABLE"
SWIGLU_SWITCH = "GGML_METAL_SWIGLU_F32_4_DISABLE"


@dataclass(frozen=True)
class Runtime:
    llama_dir: Path
    build_dir: Path
    model_path: Path
    profile: str

    @property
    def perplexity(self) -> Path:
        return self.build_dir / "bin" / "llama-perplexity"

    @property
    def completion(self) -> Path:
        return self.build_dir / "bin" / "llama-completion"

    @property
    def bench(self) -> Path:
        return self.build_dir / "bin" / "llama-bench"

    @property
    def ops(self) -> Path:
        return self.build_dir / "bin" / "test-backend-ops"


def runtime_from_env(environ: Mapping[str, str] | None = None) -> Runtime:
    env = os.environ if environ is None else environ
    llama_raw = env.get("ENGINETAILOR_LLAMA_DIR", "")
    model_raw = env.get("ENGINETAILOR_MODEL_DIR", "")
    if not llama_raw or not Path(llama_raw).is_absolute():
        raise ValueError("ENGINETAILOR_LLAMA_DIR must be an absolute pinned checkout")
    if not model_raw or not Path(model_raw).is_absolute():
        raise ValueError("ENGINETAILOR_MODEL_DIR must be an absolute pinned GGUF path")
    llama_dir = Path(llama_raw).resolve()
    model_path = Path(model_raw).resolve()
    build_raw = env.get("ENGINETAILOR_LLAMA_BUILD_DIR", "")
    build_dir = (
        Path(build_raw).resolve()
        if build_raw
        else (llama_dir / "build-m2-opt").resolve()
    )
    profile = env.get("ENGINETAILOR_LLAMACPP_PROFILE", "combined").strip().lower()
    if profile not in PROFILES:
        raise ValueError(f"ENGINETAILOR_LLAMACPP_PROFILE must be one of {sorted(PROFILES)}")
    return Runtime(llama_dir, build_dir, model_path, profile)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _git(runtime: Runtime, *args: str) -> str:
    result = subprocess.run(
        ["git", "-C", str(runtime.llama_dir), *args],
        check=True,
        capture_output=True,
        text=True,
    )
    return result.stdout.strip()


def verify_runtime(runtime: Runtime) -> dict[str, object]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("llama.cpp/Metal authority requires Darwin arm64")
    if not runtime.model_path.is_file() or runtime.model_path.name != MODEL_NAME:
        raise RuntimeError(f"missing pinned model: {runtime.model_path}")
    if runtime.model_path.stat().st_size != MODEL_SIZE:
        raise RuntimeError("model size mismatch")
    actual_model_sha = sha256(runtime.model_path)
    if actual_model_sha != MODEL_SHA256:
        raise RuntimeError("model SHA-256 mismatch")
    head = _git(runtime, "rev-parse", "HEAD")
    expected_head = _git(runtime, "rev-parse", CANDIDATE_COMMIT)
    if head != expected_head:
        raise RuntimeError(f"llama.cpp HEAD {head} is not pinned candidate {expected_head}")
    subprocess.run(
        ["git", "-C", str(runtime.llama_dir), "merge-base", "--is-ancestor", BASE_COMMIT, head],
        check=True,
        capture_output=True,
        text=True,
    )
    dirty = _git(runtime, "status", "--porcelain")
    if dirty:
        raise RuntimeError("llama.cpp checkout is dirty")
    binaries = (runtime.perplexity, runtime.completion, runtime.bench, runtime.ops)
    missing = [str(path) for path in binaries if not path.is_file()]
    if missing:
        raise RuntimeError("missing required llama.cpp binaries: " + ", ".join(missing))
    for binary in (runtime.perplexity, runtime.completion):
        version = subprocess.run(
            [str(binary), "--version"],
            check=True,
            capture_output=True,
            text=True,
        )
        if CANDIDATE_COMMIT not in version.stdout + version.stderr:
            raise RuntimeError(f"binary build identity mismatch: {binary}")
    return {
        "hardware": platform.platform(),
        "llama_head": head,
        "llama_base": _git(runtime, "rev-parse", BASE_COMMIT),
        "model_path": str(runtime.model_path),
        "model_size": MODEL_SIZE,
        "model_sha256": actual_model_sha,
        "build_dir": str(runtime.build_dir),
        "profile": runtime.profile,
    }


def profile_environment(profile: str, environ: Mapping[str, str] | None = None) -> dict[str, str]:
    if profile not in PROFILES:
        raise ValueError(f"unknown profile {profile!r}")
    child = dict(os.environ if environ is None else environ)
    for key in list(child):
        if key.startswith(("GGML_", "LLAMA_ARG_", "DYLD_")):
            child.pop(key, None)
    if profile in {"fallback", "swiglu"}:
        child[Q4_SWITCH] = "1"
    if profile in {"fallback", "q4"}:
        child[SWIGLU_SWITCH] = "1"
    return child


def run(
    argv: Sequence[str | Path],
    *,
    profile: str,
    timeout: float = 900.0,
) -> subprocess.CompletedProcess[str]:
    result = subprocess.run(
        [str(item) for item in argv],
        env=profile_environment(profile),
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    if result.returncode != 0:
        detail = (result.stdout + "\n" + result.stderr)[-4000:]
        raise RuntimeError(f"command failed ({result.returncode}): {detail}")
    return result


def perplexity_argv(runtime: Runtime, fixture: Path) -> list[str]:
    return [
        str(runtime.perplexity), "-m", str(runtime.model_path), "-f", str(fixture),
        "-c", "128", "-b", "128", "-ub", "128", "--chunks", "1",
        "-ngl", "99", "-fa", "off", "--no-warmup", "--log-colors", "off",
    ]


_TOP_RE = re.compile(r"(?P<top>[0-9]+(?:\.[0-9]+)?)\s+±\s+[0-9]+(?:\.[0-9]+)?\s+%\s*$")


def parse_same_top(output: str) -> float:
    values = []
    for line in output.splitlines():
        match = _TOP_RE.search(line)
        if match:
            values.append(float(match.group("top")))
    if not values:
        raise RuntimeError("llama-perplexity output lacks Same top p")
    return values[-1]


def corrupt_candidate_observations(source: Path, destination: Path) -> int:
    data = bytearray(source.read_bytes())
    if data[:8] != b"_logits_" or len(data) < 20:
        raise RuntimeError("candidate log-probability file has an invalid header")
    n_ctx, n_vocab, n_chunk = struct.unpack_from("=iii", data, 8)
    if n_ctx < 4 or n_vocab < 2 or n_chunk < 1:
        raise RuntimeError("candidate log-probability dimensions are invalid")
    token_bytes = n_ctx * n_chunk * 4
    offset = 20 + token_bytes
    rows_per_chunk = n_ctx - 1 - n_ctx // 2
    words_per_row = 2 * ((n_vocab + 1) // 2) + 4
    row_bytes = words_per_row * 2
    expected = offset + n_chunk * rows_per_chunk * row_bytes
    if len(data) != expected:
        raise RuntimeError("candidate log-probability payload length mismatch")
    for row in range(n_chunk * rows_per_chunk):
        start = offset + row * row_bytes + 8
        data[start : start + n_vocab * 2] = b"\x00" * (n_vocab * 2)
        wrong = row % n_vocab
        struct.pack_into("=H", data, start + wrong * 2, 65535)
    destination.write_bytes(data)
    return n_chunk * rows_per_chunk


def parse_bench_json(stdout: str) -> dict[str, object]:
    payload = json.loads(stdout)
    if not isinstance(payload, list) or len(payload) != 1:
        raise RuntimeError("llama-bench must emit exactly one JSON row")
    row = payload[0]
    if not isinstance(row, dict) or not isinstance(row.get("avg_ts"), (int, float)):
        raise RuntimeError("llama-bench JSON row lacks avg_ts")
    return row
