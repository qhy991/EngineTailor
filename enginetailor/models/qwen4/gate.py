"""Trusted acceptance gate for the pinned Qwen4-35B-A3B-FP8 / oMLX lane.

What this gate is, and what it is not
-------------------------------------

This is a **correctness gate for an external runtime**: the model runs in oMLX
and this module judges what the server produces.  It prints exactly one line
matching ``^(GATE|CONTROL) (PASS|FAIL)(?::|\\s|$)`` and nothing else that could
be mistaken for a verdict.

The gate has **no independent oracle**.  The bf16 reference graph is 113.65 GB
on a 96 GiB box, so the anchor is oMLX's own unmodified path: the frozen capture
in ``qwen4-capture.json``, produced by this same lane from the pinned checkpoint
at its stored width, and pinned by content address in
:mod:`enginetailor.models.qwen4.contracts`.  While that pin is a placeholder the
gate fails closed, because a capture nobody pinned is a capture nobody reviewed.
This is a weaker anchor than an independent implementation, and the follow-on
win bar has to say so.

Every prerequisite is checked in the order that makes a failure cheap:
the capture pin, then the live server, then the checkpoint identity, then the
comparison itself.  The verdict is positional top-1 agreement against the
capture; the negative control corrupts the candidate's own tokens and must fall
below the ceiling.
"""

from __future__ import annotations

import argparse
import json
import platform
import time
from pathlib import Path
from typing import Sequence

from enginetailor.models.qwen4 import contracts
from enginetailor.models.qwen4.runner import (
    ChatResult,
    Message,
    Server,
    ServerError,
    ServerUnavailable,
    agreement,
    managed_server,
)


def _dump(payload: object) -> None:
    """Emit evidence as exactly one line.

    One line, not pretty-printed: the acceptance runner counts lines that look
    like a verdict, and a multi-line dump of generated tokens is one more place
    for a token to be mistaken for one.
    """
    print(json.dumps(payload, sort_keys=True, default=str))


def _host_facts() -> dict[str, object]:
    if platform.system() != "Darwin" or platform.machine() != "arm64":
        raise RuntimeError("the Qwen4 / oMLX lane requires Darwin arm64")
    return {
        "platform": platform.platform(),
        "machine": platform.machine(),
        "python": platform.python_version(),
    }


def build_messages(prompt_text: str) -> list[Message]:
    return [
        Message(role="system", content=contracts.SYSTEM_MESSAGE),
        Message(role="user", content=contracts.USER_INSTRUCTION + prompt_text),
    ]


def run_suite(
    server: Server, model_id: str, windows: Sequence[dict[str, object]]
) -> list[dict[str, object]]:
    """Generate the frozen suite once and return the per-window records."""
    records = []
    for window in windows:
        messages = build_messages(str(window["text"]))
        prompt_tokens = server.tokenize_chat(model_id, messages)
        if len(prompt_tokens) != int(window["tokens"]):
            raise RuntimeError(
                f"window {window['id']} tokenized to {len(prompt_tokens)}, but the "
                f"frozen workload declares {window['tokens']}; the served "
                "tokenizer does not match the reviewed suite"
            )
        result = server.chat(
            model_id,
            messages,
            max_tokens=contracts.MAX_TOKENS,
            temperature=contracts.TEMPERATURE,
            top_p=contracts.TOP_P,
            seed=contracts.SEED,
            ignore_eos=contracts.IGNORE_EOS,
            thinking_budget=contracts.THINKING_BUDGET,
            logprobs=contracts.LOGPROBS,
        )
        records.append(_record(window, result))
    return records


def _record(window: dict[str, object], result: ChatResult) -> dict[str, object]:
    if result.completion_tokens != contracts.MAX_TOKENS:
        raise RuntimeError(
            f"window {window['id']} generated {result.completion_tokens} tokens, "
            f"not the frozen {contracts.MAX_TOKENS}; EOS stopped a run that must not stop"
        )
    if len(result.tokens) != contracts.MAX_TOKENS:
        raise RuntimeError(
            f"window {window['id']} returned {len(result.tokens)} log-probability "
            f"entries for {contracts.MAX_TOKENS} generated tokens; the per-position "
            "comparison needs one entry per token"
        )
    if result.cached_tokens:
        raise RuntimeError(
            f"window {window['id']} reused {result.cached_tokens} cached prompt "
            "tokens; the workload requires a fresh cache per request"
        )
    if contracts.THINKING_BUDGET == 0 and result.reasoning_tokens:
        raise RuntimeError(
            f"window {window['id']} produced {result.reasoning_tokens} reasoning "
            "tokens under a zero thinking budget; the request control that closes "
            "the channel has changed"
        )
    if not result.text and not result.tokens:
        raise RuntimeError(f"window {window['id']} produced no output")
    return {
        "id": window["id"],
        "declared_tokens": window["tokens"],
        "prompt_tokens": result.prompt_tokens,
        "completion_tokens": result.completion_tokens,
        "reasoning_tokens": result.reasoning_tokens,
        "cached_tokens": result.cached_tokens,
        "finish_reason": result.finish_reason,
        "tokens": list(result.tokens),
        "logprobs": list(result.logprobs),
        "content_prefix": result.text[:200],
        "wall_seconds": result.wall_seconds,
        "server_ttft_seconds": result.server_ttft_seconds,
        "server_generation_seconds": result.server_generation_seconds,
    }


def _agreement_over_suite(
    capture: dict, records: Sequence[dict[str, object]]
) -> dict[str, object]:
    total = 0
    matches = 0
    per_window = []
    for record in records:
        reference = capture["windows"][str(record["id"])]["reference"]
        measured = agreement(reference, list(record["tokens"]))
        per_window.append({"id": record["id"], **measured})
        total += int(measured["positions"])
        matches += int(measured["matches"])
    if not total:
        raise RuntimeError("the suite produced no comparable positions")
    return {
        "positions": total,
        "matches": matches,
        "top1_percent": 100.0 * matches / total,
        "per_window": per_window,
    }


def _corrupt(tokens: Sequence[str], fraction: float) -> list[str]:
    """Replace every other token with a value no real tokenizer emits."""
    if not 0.0 < fraction < 1.0:
        raise ValueError("corruption fraction must be strictly between 0 and 1")
    period = max(2, round(1.0 / fraction))
    return [
        "<CORRUPTED>" if index % period == 0 else token
        for index, token in enumerate(tokens)
    ]


def _draft_settings(server: Server, model_id: str) -> dict[str, object]:
    """Read the server's own speculative-decode settings, best effort.

    The admin surface requires an API key the round-1 server was not started
    with, so an auth refusal is recorded as unavailable rather than raised; the
    anchor arm (MTP off) is oMLX's default for this model type.  If the settings
    are readable, the anchor must report every draft switch off.
    """
    try:
        settings = server.model_settings(model_id)
    except (ServerError, ServerUnavailable) as exc:
        return {"available": False, "reason": str(exc)[:200]}
    reported = {key: settings[key] for key in contracts.MTP_DRAFT_KEYS if key in settings}
    enabled = sorted(key for key, value in reported.items() if value)
    return {"available": True, "reported": reported, "enabled": enabled}


# --------------------------------------------------------------------------
# Frozen capture authoring
# --------------------------------------------------------------------------

# EXPERIENCE.md is the orchestrator's own log, so a window cut from it is only
# as stable as the file.  The capture freezes the text, the span it was cut from
# and the 128-token reference the unmodified oMLX path produced, so the gate
# compares against a content-addressed artifact rather than a live slice.
EXPERIENCE_PATH = Path(__file__).resolve().parents[3] / contracts.CAPTURE_SOURCE_FILE
# A window is cut disjoint from the one before it: no prompt is a prefix of
# another, so a server-side prefix cache cannot make one of them cheaper.
WINDOW_GAP_CHARACTERS = 64
# The window is at most this many characters per declared token, which bounds
# the binary search before the served tokenizer is asked a single question.
CHARS_PER_TOKEN_BOUND = 8


def _prompt_token_count(server: Server, model_id: str, text: str) -> int:
    return len(server.tokenize_chat(model_id, build_messages(text)))


def _fit_window(
    server: Server, model_id: str, text: str, start: int, target: int
) -> tuple[int, int]:
    """Cut ``text[start:end]`` whose chat prompt is exactly ``target`` tokens.

    The token count is non-decreasing in the end offset, so a binary search
    finds the crossing; when a multi-character token makes the count jump over
    the target, the start shifts by one character and the search repeats.
    """
    for shift in range(256):
        base = start + shift
        if base >= len(text):
            break
        hi = min(len(text), base + CHARS_PER_TOKEN_BOUND * target)
        while (
            hi < len(text)
            and _prompt_token_count(server, model_id, text[base:hi]) < target
        ):
            hi = min(len(text), base + 2 * (hi - base))
        if _prompt_token_count(server, model_id, text[base:hi]) < target:
            break
        lo = base
        while lo < hi:
            mid = (lo + hi) // 2
            if _prompt_token_count(server, model_id, text[base:mid]) >= target:
                hi = mid
            else:
                lo = mid + 1
        end = lo
        if _prompt_token_count(server, model_id, text[base:end]) == target:
            return base, end
    raise RuntimeError(
        f"could not cut a {target}-token window from EXPERIENCE.md offset {start}"
    )


def write_capture(server: Server, model_id: str, out_path: Path) -> dict[str, object]:
    """Author the Frozen Golden Capture from the unmodified oMLX path."""
    text = EXPERIENCE_PATH.read_text(encoding="utf-8")
    windows: dict[str, object] = {}
    cursor = 0
    for window_id, target in zip(contracts.WINDOW_IDS, contracts.WINDOW_TOKENS):
        start, end = _fit_window(server, model_id, text, cursor, target)
        window_text = text[start:end]
        result = server.chat(
            model_id,
            build_messages(window_text),
            max_tokens=contracts.MAX_TOKENS,
            temperature=contracts.TEMPERATURE,
            top_p=contracts.TOP_P,
            seed=contracts.SEED,
            ignore_eos=contracts.IGNORE_EOS,
            thinking_budget=contracts.THINKING_BUDGET,
            logprobs=True,
        )
        if result.completion_tokens != contracts.MAX_TOKENS:
            raise RuntimeError(
                f"window {window_id} generated {result.completion_tokens} tokens, "
                f"not the frozen {contracts.MAX_TOKENS}"
            )
        if len(result.tokens) != contracts.MAX_TOKENS:
            raise RuntimeError(
                f"window {window_id} returned {len(result.tokens)} log-probability "
                "entries; the capture needs one reference token per position"
            )
        windows[window_id] = {
            "declared_tokens": target,
            "characters": end - start,
            "start_character": start,
            "end_character": end,
            "text": window_text,
            "reference": list(result.tokens),
        }
        cursor = end + WINDOW_GAP_CHARACTERS

    payload = {
        "schema": contracts.CAPTURE_SCHEMA,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "target": {
            "model_id": model_id,
            "repository": contracts.REPOSITORY,
            "revision": contracts.REVISION,
        },
        "source": {
            "file": contracts.CAPTURE_SOURCE_FILE,
            "sha256": contracts.sha256_file(EXPERIENCE_PATH),
            "characters": len(text),
        },
        "windows": windows,
    }
    out_path.write_text(
        json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return payload


def execute(negative_control: bool = False, cases: Sequence[str] | None = None) -> int:
    started = time.monotonic()
    # The anchor is checked first: an unpinned capture is the cheapest thing to
    # fail on, and hashing sixty gigabytes of weights before reporting it would
    # be wasted work.
    capture = contracts.load_capture()
    runtime = contracts.runtime_from_env()
    host = _host_facts()
    model_id = contracts.CHECKPOINT.model_id
    provenance = contracts.verify_checkpoint(content=True)
    windows = contracts.build_windows(capture)
    if cases is not None:
        unknown = set(cases) - set(contracts.WINDOW_IDS)
        if unknown:
            raise ValueError(f"unknown cases {sorted(unknown)}")
        windows = [window for window in windows if window["id"] in cases]

    with managed_server(runtime) as server:
        # The pinned settings are checked after the server is up (managed_server
        # installs the settings pin via contracts.server_argv() when launching).
        pinned = contracts.verify_settings_pin()
        served = server.served_model_ids()
        if model_id not in served:
            raise RuntimeError(
                f"the server does not serve {model_id!r}; it serves {sorted(served)}. "
                "Start it with --model-dir pointing at the directory that holds the "
                "pinned checkpoint."
            )
        draft = _draft_settings(server, model_id)
        if draft["available"] and draft["enabled"]:
            raise RuntimeError(
                f"model {model_id!r} reports draft switches {draft['enabled']} enabled; "
                "the anchor arm is MTP off"
            )
        records = run_suite(server, model_id, windows)
    faithful = _agreement_over_suite(capture, records)

    shared = {
        "model_id": model_id,
        "base_url": runtime.base_url,
        "host": host,
        "precision": contracts.PRECISION,
        "fp8_baseline_attr": contracts.FP8_BASELINE_ATTR,
        "provenance": provenance,
        "capture": {"path": str(contracts.capture_path()), "sha256": contracts.CAPTURE_SHA256},
        "draft": draft,
        "pinned_runtime": pinned,
        "scoring": "positional top-1 agreement against the frozen capture",
        "windows": {
            window["id"]: {"declared_tokens": window["tokens"]}
            for window in windows
        },
    }

    if negative_control:
        # The corrupted candidate keeps the window's own id: the reference the
        # comparison needs is the capture entry for that window, so renaming the
        # record would look up a key the capture does not have.
        corrupted_records = []
        for record in records:
            corrupted_records.append(
                {**record, "tokens": _corrupt(
                    list(record["tokens"]), contracts.CONTROL_CORRUPTION_FRACTION)}
            )
        control = _agreement_over_suite(capture, corrupted_records)
        _dump(
            {
                **shared,
                "mode": "negative-control",
                "faithful": faithful,
                "corrupted": control,
                "control_ceiling_percent": contracts.CONTROL_CEILING,
            }
        )
        if faithful["top1_percent"] < contracts.TOP1_FLOOR:
            print(
                "CONTROL FAIL: the faithful run agreed only "
                f"{faithful['top1_percent']:.3f}%, so the comparison has no power "
                "to convict anything"
            )
            return 1
        if control["top1_percent"] > contracts.CONTROL_CEILING:
            print(
                f"CONTROL FAIL: corrupted outputs retained "
                f"{control['top1_percent']:.3f}% top-1 agreement, above the "
                f"{contracts.CONTROL_CEILING}% ceiling"
            )
            return 1
        print(
            f"CONTROL PASS: corrupted outputs convicted at "
            f"{control['top1_percent']:.3f}% top-1 (ceiling "
            f"{contracts.CONTROL_CEILING}%), faithful run at "
            f"{faithful['top1_percent']:.3f}%"
        )
        return 0

    _dump(
        {
            **shared,
            "mode": "faithful",
            "agreement": faithful,
            "floor_percent": contracts.TOP1_FLOOR,
            "records": records,
            "elapsed_seconds": time.monotonic() - started,
        }
    )
    if faithful["top1_percent"] < contracts.TOP1_FLOOR:
        print(
            f"GATE FAIL: top1={faithful['top1_percent']:.3f}% over "
            f"{faithful['positions']} positions, floor {contracts.TOP1_FLOOR}%"
        )
        return 1
    print(
        f"GATE PASS: top1={faithful['top1_percent']:.3f}% over "
        f"{faithful['positions']} positions, floor {contracts.TOP1_FLOOR}%, "
        f"capture=VERIFIED checkpoint=VERIFIED"
    )
    return 0


def write_capture_main(out_path: Path | None) -> int:
    """Author the Frozen Golden Capture from the served path and report its address."""
    runtime = contracts.runtime_from_env()
    server = Server(runtime)
    model_id = contracts.CHECKPOINT.model_id
    # The capture is re-cut under the same pin the gate checks, so the artifact
    # and the served runtime it anchors are the same configuration.
    pinned = contracts.verify_settings_pin()
    served = server.served_model_ids()
    if model_id not in served:
        raise RuntimeError(
            f"the server does not serve {model_id!r}; it serves {sorted(served)}"
        )
    path = out_path or contracts.capture_path()
    payload = write_capture(server, model_id, path)
    digest = contracts.sha256_file(path)
    _dump(
        {
            "mode": "write-capture",
            "capture_path": str(path),
            "capture_sha256": digest,
            "pinned_runtime": pinned,
            "source_file": payload["source"]["file"],
            "source_sha256": payload["source"]["sha256"],
            "windows": {
                window_id: {
                    "declared_tokens": entry["declared_tokens"],
                    "characters": entry["characters"],
                    "start_character": entry["start_character"],
                    "end_character": entry["end_character"],
                }
                for window_id, entry in payload["windows"].items()
            },
        }
    )
    print(f"CAPTURE WROTE: {path} sha256={digest}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Qwen4-35B-A3B-FP8 acceptance gate against the frozen capture"
    )
    parser.add_argument("--negative-control", action="store_true")
    parser.add_argument(
        "--fp8-baseline-attr",
        default=contracts.FP8_BASELINE_ATTR,
        help="the checkpoint-native FP8 baseline declaration the contract binds",
    )
    parser.add_argument(
        "--cases",
        default=None,
        help="comma-separated subset of " + ",".join(contracts.WINDOW_IDS),
    )
    parser.add_argument(
        "--write-capture",
        action="store_true",
        help="author the Frozen Golden Capture from the served path and exit",
    )
    parser.add_argument("--capture-out", type=Path, default=None)
    args = parser.parse_args(argv)
    if args.fp8_baseline_attr != contracts.FP8_BASELINE_ATTR:
        print(
            f"GATE FAIL: --fp8-baseline-attr {args.fp8_baseline_attr!r} is not the "
            f"contract's {contracts.FP8_BASELINE_ATTR!r}"
        )
        return 1
    cases = None
    if args.cases:
        cases = tuple(part.strip() for part in args.cases.split(",") if part.strip())
    try:
        if args.write_capture:
            return write_capture_main(args.capture_out)
        return execute(args.negative_control, cases)
    except (OSError, RuntimeError, ValueError, ServerError, ServerUnavailable) as exc:
        marker = "CONTROL FAIL" if args.negative_control else "GATE FAIL"
        print(f"{marker}: {exc}")
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
