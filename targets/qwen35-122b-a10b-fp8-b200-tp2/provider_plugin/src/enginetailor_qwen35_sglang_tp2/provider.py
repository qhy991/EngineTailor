"""Runtime Host provider for the qualified SGLang HTTP executor."""

from __future__ import annotations

import json
import os
import signal
import socket
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

from enginetailor.plugin_sdk import ENGINE_PROVIDER_API
from enginetailor.runtime import GenerationCapabilities, GenerationRequest

from .plan import (
    ACCELERATOR_COUNT,
    ARCH,
    CAPACITY,
    HARDWARE,
    MAX_LENGTH,
    MODEL_NAME,
    MODEL_REVISION,
    PRECISION,
    SERVED_MODEL_NAME,
    WORKLOAD,
    Qwen35SGLangPlan,
)

PROVIDER_NAME = "sglang-qwen35-tp2"


def _free_local_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


def _http_json(url: str, *, payload: dict[str, Any] | None = None, timeout=30):
    data = None if payload is None else json.dumps(payload).encode()
    request = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"} if data is not None else {},
        method="POST" if data is not None else "GET",
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.loads(response.read())


class SGLangHTTPProcessEngine:
    """Own one localhost-only SGLang server process and normalized requests."""

    def __init__(self, execution_plan: Any, model_dir: str) -> None:
        self.execution_plan = execution_plan
        self.plan: Qwen35SGLangPlan = execution_plan.model
        plan = self.plan
        self.model_dir = str(Path(model_dir).resolve())
        # Compatibility attributes consumed by the OpenAI protocol facade. The
        # actual request lifecycle still flows through HostedEngineInstance.
        self.arch = execution_plan.target.arch
        self.model_id = execution_plan.target.served_model_name
        self.capacity = execution_plan.target.capacity
        self.cbatch = None
        self.gpu_pool = None
        self.lock = None
        environment = dict(os.environ)
        environment.update({"HF_HUB_OFFLINE": "1", "PYTHONNOUSERSITE": "1"})
        visible_devices = [
            value.strip()
            for value in environment.get("CUDA_VISIBLE_DEVICES", "").split(",")
            if value.strip()
        ]
        if (
            len(visible_devices) != ACCELERATOR_COUNT
            or len(set(visible_devices)) != ACCELERATOR_COUNT
        ):
            raise RuntimeError(
                "Qwen3.5 TP2 provider requires exactly two distinct Host-leased "
                "CUDA_VISIBLE_DEVICES entries"
            )
        self._temporary = tempfile.TemporaryDirectory(prefix="enginetailor-qwen35-provider-")
        self._log_path = Path(self._temporary.name) / "server.log"
        self._log = self._log_path.open("w", encoding="utf-8")
        port = _free_local_port()
        self.base_url = f"http://127.0.0.1:{port}"
        command = [
            sys.executable,
            "-m",
            "sglang.launch_server",
            "--model-path",
            self.model_dir,
            "--tp-size",
            "2",
            "--context-length",
            str(plan.server_context_length),
            "--kv-cache-dtype",
            plan.kv_cache_dtype,
            "--mem-fraction-static",
            plan.mem_fraction_static,
            "--max-running-requests",
            str(plan.max_running_requests),
            "--cuda-graph-max-bs-decode",
            str(plan.cuda_graph_max_bs_decode),
            "--enable-metrics",
            "--fp8-gemm-backend",
            plan.fp8_gemm_backend,
            "--moe-runner-backend",
            plan.moe_runner_backend,
            "--host",
            "127.0.0.1",
            "--port",
            str(port),
        ]
        self._process = subprocess.Popen(
            command,
            env=environment,
            stdout=self._log,
            stderr=subprocess.STDOUT,
            start_new_session=True,
            text=True,
        )
        try:
            self._wait_ready(timeout_seconds=1800)
            self._verify_server_info()
        except BaseException:
            self.close()
            raise

    def _wait_ready(self, *, timeout_seconds: int) -> None:
        deadline = time.monotonic() + timeout_seconds
        last_error = "not attempted"
        while time.monotonic() < deadline:
            if self._process.poll() is not None:
                raise RuntimeError(
                    f"SGLang exited during startup with {self._process.returncode}"
                )
            try:
                with urllib.request.urlopen(self.base_url + "/health", timeout=3) as response:
                    if response.status == 200:
                        return
            except (OSError, urllib.error.URLError) as exc:
                last_error = str(exc)
            time.sleep(2)
        raise TimeoutError(f"SGLang did not become healthy: {last_error}")

    def _verify_server_info(self) -> None:
        info = _http_json(self.base_url + "/server_info")
        expected = {
            "tp_size": 2,
            "context_length": self.plan.server_context_length,
            "kv_cache_dtype": self.plan.kv_cache_dtype,
            "quantization": "fp8",
            "moe_runner_backend": self.plan.moe_runner_backend,
        }
        drift = [name for name, value in expected.items() if info.get(name) != value]
        backend = info.get("fp8_gemm_runner_backend", info.get("fp8_gemm_backend"))
        if backend != self.plan.fp8_gemm_backend:
            drift.append("fp8_gemm_backend")
        if Path(str(info.get("model_path", ""))).resolve() != Path(self.model_dir):
            drift.append("model_path")
        if drift:
            raise RuntimeError("SGLang server identity differs at: " + ", ".join(drift))

    @property
    def generation_capabilities(self) -> GenerationCapabilities:
        return GenerationCapabilities(sampling=True, token_stop=True, text_stop=True)

    def generate_request(self, request: GenerationRequest) -> Iterator[tuple[str, str]]:
        sampling = request.sampling
        params: dict[str, Any] = {
            "max_new_tokens": request.max_tokens,
            "temperature": sampling.temperature,
            "top_p": sampling.top_p,
            "top_k": sampling.top_k,
        }
        if sampling.seed is not None:
            params["seed"] = sampling.seed
        if request.stop.token_ids:
            params["stop_token_ids"] = list(request.stop.token_ids)
        if request.stop.text:
            params["stop"] = list(request.stop.text)
        response = _http_json(
            self.base_url + "/generate",
            payload={"text": request.prompt, "sampling_params": params},
            timeout=3600,
        )
        text = response.get("text")
        if not isinstance(text, str):
            raise TypeError("SGLang /generate returned no text")
        yield text, "stop"

    def configure_deployment(self, policy) -> None:
        self._deployment_policy = policy

    def cancel(self, _request_id: str) -> bool:
        return False

    def path_metrics(self) -> dict[str, str]:
        return {"serve_path": "external-engine-provider"}

    def close(self) -> None:
        process = getattr(self, "_process", None)
        if process is not None and process.poll() is None:
            os.killpg(process.pid, signal.SIGTERM)
            try:
                process.wait(timeout=30)
            except subprocess.TimeoutExpired:
                os.killpg(process.pid, signal.SIGKILL)
                process.wait(timeout=10)
        log = getattr(self, "_log", None)
        if log is not None and not log.closed:
            log.close()
        temporary = getattr(self, "_temporary", None)
        if temporary is not None:
            temporary.cleanup()


class SGLangTP2Provider:
    name = PROVIDER_NAME
    api_version = ENGINE_PROVIDER_API

    def __init__(self, engine_factory: Callable[[Any, str], Any] | None = None) -> None:
        self._engine_factory = engine_factory or SGLangHTTPProcessEngine

    def supports(self, plan) -> bool:
        model = getattr(plan, "model", None)
        target = getattr(plan, "target", None)
        parallel = getattr(plan, "parallel", None)
        capabilities = getattr(plan, "capabilities", None)
        attributes = (
            dict(capabilities.attributes)
            if capabilities is not None
            and isinstance(getattr(capabilities, "attributes", None), tuple)
            else {}
        )
        return bool(
            isinstance(model, Qwen35SGLangPlan)
            and model.kind == ARCH
            and target.model == MODEL_NAME
            and target.revision == MODEL_REVISION
            and target.hardware == HARDWARE
            and target.workload == WORKLOAD
            and target.arch == ARCH
            and target.precision == PRECISION
            and target.served_model_name == SERVED_MODEL_NAME
            and target.capacity == CAPACITY
            and target.max_len == MAX_LENGTH == model.user_max_length
            and target.accelerator_count == ACCELERATOR_COUNT
            and capabilities.device_kind == "cuda"
            and capabilities.flashinfer
            and capabilities.deepgemm
            and attributes.get("compute_capability") == "10.0"
            and attributes.get("cuda_runtime") == "13.0"
            and attributes.get("device_name") == "NVIDIA B200"
            and parallel.provider == self.name
            and parallel.world_size == 2
            and parallel.tensor_parallel_size == 2
            and parallel.collective_backend == "nccl"
        )

    def create(self, plan, model_dir: str):
        if not self.supports(plan):
            raise RuntimeError("SGLang provider received an unqualified plan")
        return self._engine_factory(plan, model_dir)


ENGINE_PROVIDER = SGLangTP2Provider()
