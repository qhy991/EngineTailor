"""Structural smoke for the pinned external llama.cpp/Metal adapter."""

from __future__ import annotations

from enginetailor.models.llamacpp.gate_metal import FIXTURE
from enginetailor.models.llamacpp.metal_contract import runtime_from_env, verify_runtime


def main() -> int:
    try:
        runtime = runtime_from_env()
        provenance = verify_runtime(runtime)
        if not FIXTURE.is_file() or len(FIXTURE.read_text()) < 2048:
            raise RuntimeError("teacher-forced fixture is missing or too small")
        print(
            "SMOKE PASS: pinned llama.cpp/Metal adapter "
            f"profile={runtime.profile} head={provenance['llama_head']}"
        )
        return 0
    except (OSError, RuntimeError, ValueError) as exc:
        print(f"SMOKE FAIL: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
