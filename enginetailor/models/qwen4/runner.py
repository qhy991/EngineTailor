"""HTTP driver for the external oMLX runtime.

The lane does not link a runtime: it speaks to a running oMLX server over its
HTTP API, exactly as the ``llamacpp`` lane speaks to a subprocess.  Everything
here is standard library, so importing this module never loads MLX, MLX-LM or
MLX-VLM -- there is nothing heavy to import lazily, which is a stronger
guarantee than a deferred import.

The two endpoints that matter:

* ``POST /v1/chat/completions`` -- non-streaming generation with per-token log
  probabilities, which is what the capture comparison needs.  The server's own
  ``Usage`` extension carries server-side timing; the lane records both that and
  its own wall clock so a client-side stall cannot masquerade as the model's
  decode rate.
* ``GET /v1/models`` and ``GET /admin/api/models`` -- the served model list and
  each model's own settings, which is how an arm's configuration is *verified*
  instead of asserted.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from typing import Mapping, Sequence

from enginetailor.models.qwen4.contracts import Runtime


# The Mac runs a system HTTP proxy on 127.0.0.1 and macOS publishes it through
# ``scutil``, which ``urllib`` reads without honouring the system's own bypass
# list.  A localhost request would therefore be sent to the proxy and answered
# with a 503 that has nothing to do with oMLX.  The lane only ever talks to the
# pinned local server, so it opts out of proxies entirely.
_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class ServerUnavailable(RuntimeError):
    """The server is not reachable, or answered with a transport error."""


class ServerError(RuntimeError):
    """The server rejected a request, or answered with an unusable payload."""


@dataclass(frozen=True)
class ChatResult:
    """One non-streaming generation, with everything a measurement needs."""

    model_id: str
    text: str
    tokens: tuple[str, ...]
    logprobs: tuple[float | None, ...]
    prompt_tokens: int
    completion_tokens: int
    reasoning_tokens: int
    finish_reason: str
    wall_seconds: float
    server_ttft_seconds: float | None
    server_generation_seconds: float | None
    server_generation_tps: float | None
    cached_tokens: int
    raw_usage: Mapping[str, object] = field(default_factory=dict)

    @property
    def tpot_seconds(self) -> float:
        """Seconds per generated token after the first.

        Preferred source is the server's own generation duration, which excludes
        HTTP framing; the client wall clock is the fallback and is reported
        separately so the two can be compared.
        """
        if self.completion_tokens < 2:
            raise ValueError("TPOT needs at least two generated tokens")
        if self.server_generation_seconds is not None:
            return self.server_generation_seconds / (self.completion_tokens - 1)
        return self.wall_seconds / (self.completion_tokens - 1)


@dataclass(frozen=True)
class Message:
    role: str
    content: str

    def to_dict(self) -> dict[str, str]:
        return {"role": self.role, "content": self.content}


class Server:
    """A thin, strict client for one oMLX server."""

    def __init__(self, runtime: Runtime, *, api_key: str = "") -> None:
        self._runtime = runtime
        self._api_key = api_key

    @property
    def base_url(self) -> str:
        return self._runtime.base_url

    # -- transport ---------------------------------------------------------

    def _request(
        self,
        method: str,
        path: str,
        payload: object | None = None,
        *,
        timeout: float | None = None,
    ) -> object:
        url = self.base_url + path
        data = None
        headers = {"Accept": "application/json"}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        request = urllib.request.Request(url, data=data, headers=headers, method=method)
        try:
            with _OPENER.open(request, timeout=timeout or self._runtime.timeout) as response:
                body = response.read()
        except urllib.error.HTTPError as exc:
            detail = exc.read()[:2000].decode("utf-8", "replace")
            raise ServerError(f"{method} {path} -> HTTP {exc.code}: {detail}") from exc
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
            raise ServerUnavailable(f"{method} {path} -> {exc}") from exc
        if not body:
            return None
        try:
            return json.loads(body)
        except json.JSONDecodeError as exc:
            raise ServerError(
                f"{method} {path} returned a non-JSON body of {len(body)} bytes"
            ) from exc

    # -- discovery ---------------------------------------------------------

    def served_model_ids(self) -> list[str]:
        payload = self._request("GET", "/v1/models")
        entries = payload.get("data") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            entries = payload.get("models") if isinstance(payload, dict) else None
        if not isinstance(entries, list):
            raise ServerError("/v1/models did not return a model list")
        ids = []
        for entry in entries:
            if isinstance(entry, dict) and isinstance(entry.get("id"), str):
                ids.append(entry["id"])
        if not ids:
            raise ServerError("/v1/models returned no identifiable model")
        return ids

    def model_rows(self) -> list[dict]:
        """Per-model rows from the admin API, including current settings."""
        payload = self._request("GET", "/admin/api/models")
        if isinstance(payload, dict):
            for key in ("models", "data"):
                if isinstance(payload.get(key), list):
                    payload = payload[key]
                    break
        if not isinstance(payload, list):
            raise ServerError("/admin/api/models did not return a model list")
        return [row for row in payload if isinstance(row, dict)]

    def model_settings(self, model_id: str) -> dict:
        """Return one model's effective settings, as the server reports them."""
        for row in self.model_rows():
            if row.get("id") == model_id or row.get("model_id") == model_id:
                settings = row.get("model_settings") or row.get("settings")
                if isinstance(settings, dict):
                    return settings
        raise ServerError(f"server does not report settings for model {model_id!r}")

    # -- generation --------------------------------------------------------

    def chat(
        self,
        model_id: str,
        messages: Sequence[Message],
        *,
        max_tokens: int,
        temperature: float,
        top_p: float,
        seed: int,
        ignore_eos: bool,
        thinking_budget: int,
        logprobs: bool = True,
    ) -> ChatResult:
        payload = {
            "model": model_id,
            "messages": [message.to_dict() for message in messages],
            "max_tokens": max_tokens,
            "temperature": temperature,
            "top_p": top_p,
            "seed": seed,
            "ignore_eos": ignore_eos,
            "thinking_budget": thinking_budget,
            "logprobs": logprobs,
            "stream": False,
        }
        started = time.monotonic()
        body = self._request("POST", "/v1/chat/completions", payload)
        wall = time.monotonic() - started
        if not isinstance(body, dict):
            raise ServerError("chat completion returned a non-object body")
        choices = body.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ServerError("chat completion returned no choices")
        choice = choices[0]
        if not isinstance(choice, dict):
            raise ServerError("chat completion choice is not an object")
        message = choice.get("message") or {}
        content = message.get("content")
        text = content if isinstance(content, str) else ""
        usage = body.get("usage") or {}
        if not isinstance(usage, dict):
            raise ServerError("chat completion usage is not an object")
        tokens, probabilities = _logprob_columns(choice.get("logprobs"))
        details = usage.get("prompt_tokens_details") or {}
        cached = details.get("cached_tokens") if isinstance(details, dict) else None
        completion_details = usage.get("completion_tokens_details") or {}
        reasoning_tokens = (
            completion_details.get("reasoning_tokens")
            if isinstance(completion_details, dict)
            else None
        )
        return ChatResult(
            model_id=str(body.get("model", model_id)),
            text=text,
            tokens=tokens,
            logprobs=probabilities,
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
            reasoning_tokens=int(reasoning_tokens or 0),
            finish_reason=str(choice.get("finish_reason") or ""),
            wall_seconds=wall,
            server_ttft_seconds=_float_or_none(usage.get("time_to_first_token")),
            server_generation_seconds=_float_or_none(usage.get("generation_duration")),
            server_generation_tps=_float_or_none(
                usage.get("generation_tokens_per_second")
            ),
            cached_tokens=int(cached or 0),
            raw_usage=usage,
        )

    # -- tokenization ------------------------------------------------------

    def tokenize_text(self, model_id: str, text: str) -> list[int]:
        body = self._request(
            "POST",
            "/v1/tokenize",
            {"model": model_id, "prompt": text, "add_special_tokens": False},
        )
        return _token_list(body)

    def tokenize_chat(self, model_id: str, messages: Sequence[Message]) -> list[int]:
        body = self._request(
            "POST",
            "/v1/tokenize",
            {"model": model_id, "messages": [m.to_dict() for m in messages]},
        )
        return _token_list(body)


def _float_or_none(value: object) -> float | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        return None
    return float(value)


def _token_list(body: object) -> list[int]:
    if not isinstance(body, dict):
        raise ServerError("/v1/tokenize returned a non-object body")
    tokens = body.get("tokens")
    if not isinstance(tokens, list) or not all(isinstance(t, int) for t in tokens):
        raise ServerError("/v1/tokenize returned no integer token list")
    return list(tokens)


def _logprob_columns(payload: object) -> tuple[tuple[str, ...], tuple[float | None, ...]]:
    """Extract the per-position chosen token and its log probability."""
    if not isinstance(payload, dict):
        return (), ()
    content = payload.get("content")
    if not isinstance(content, list):
        return (), ()
    tokens: list[str] = []
    values: list[float | None] = []
    for entry in content:
        if not isinstance(entry, dict):
            return (), ()
        token = entry.get("token")
        if not isinstance(token, str):
            return (), ()
        tokens.append(token)
        values.append(_float_or_none(entry.get("logprob")))
    return tuple(tokens), tuple(values)


def agreement(reference: Sequence[str], candidate: Sequence[str]) -> dict[str, object]:
    """Positional top-1 agreement between two token sequences."""
    if len(reference) != len(candidate):
        raise ValueError(
            f"token sequences differ in length: {len(reference)} != {len(candidate)}"
        )
    if not reference:
        raise ValueError("cannot compare empty token sequences")
    matches = sum(1 for left, right in zip(reference, candidate) if left == right)
    return {
        "positions": len(reference),
        "matches": matches,
        "top1_percent": 100.0 * matches / len(reference),
    }


import contextlib
import os
import signal
import subprocess
import tempfile


@contextlib.contextmanager
def managed_server(
    runtime: Runtime,
    *,
    api_key: str = "",
    ready_timeout_s: float = 180.0,
    poll_interval_s: float = 0.5,
):
    """Yield a ready Server, starting ``contracts.server_argv()`` only if needed.

    Caller (e.g. ``verify.sh``) owns any accelerator flock; this helper NEVER
    acquires ``ENGINETAILOR_ACCELERATOR_LOCK`` so it cannot deadlock under
    ``verify.sh``. If a server is already responding on ``runtime.base_url``,
    it is reused without restarting or stopping it.
    """
    from enginetailor.models.qwen4 import contracts

    server = Server(runtime, api_key=api_key)
    try:
        server.served_model_ids()
        yield server
        return
    except ServerUnavailable:
        pass

    argv = contracts.server_argv(runtime, api_key=api_key)
    env = dict(os.environ)
    env.setdefault("NO_PROXY", "127.0.0.1,localhost")
    env.setdefault("no_proxy", "127.0.0.1,localhost")
    log_file = tempfile.NamedTemporaryFile(
        mode="w+", prefix="qwen4-omlx-gate-", suffix=".log", delete=False
    )
    log_path = log_file.name
    proc = subprocess.Popen(
        argv,
        stdout=log_file,
        stderr=subprocess.STDOUT,
        env=env,
        start_new_session=True,
    )
    try:
        deadline = time.monotonic() + ready_timeout_s
        last_exc: Exception | None = None
        while time.monotonic() < deadline:
            if proc.poll() is not None:
                log_file.flush()
                tail = Path(log_path).read_text(encoding="utf-8", errors="replace")[-1200:]
                raise ServerUnavailable(
                    f"managed oMLX server exited with code {proc.returncode}: {tail}"
                )
            try:
                server.served_model_ids()
                break
            except (ServerUnavailable, ServerError) as exc:
                last_exc = exc
                time.sleep(poll_interval_s)
        else:
            raise ServerUnavailable(
                f"managed oMLX server did not become ready within {ready_timeout_s:.0f}s: {last_exc}"
            )
        yield server
    finally:
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                try:
                    os.killpg(proc.pid, signal.SIGKILL)
                except ProcessLookupError:
                    pass
                proc.wait(timeout=5)
        log_file.close()
        with contextlib.suppress(OSError):
            os.unlink(log_path)
