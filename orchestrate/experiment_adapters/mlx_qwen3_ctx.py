"""Launch envelope for the Qwen3-0.6B BF16 M1 Pro context-tier experiment; restrictions belong here.

Same model, gate and engine slot as mlx_qwen3, with its own workload: context tiers 1024/4096/16384, 128 output
tokens, batch one, timed by enginetailor.models.mlx.bench_context.
"""
from orchestrate.experiment_target import resolve_hf

WORKLOAD = {"name": "ctx-1k-4k-16k-o128-b1", "batch": 1, "prompt_tokens": [1024, 4096, 16384], "steps": 128,
            "max_context": 16512}


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    if (target.accelerator != "metal" or target.experiment["resources"]["mode"] != "lock"
            or target.repo_id != "Qwen/Qwen3-0.6B"
            or target.revision != "c1899de289a04d12100db370d81485cdf75e47ca"
            or target.device_name != "Apple M1 Pro"
            or target.workload != WORKLOAD
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "fusion"):
        raise ReproductionError("mlx_qwen3_ctx supports the reviewed Qwen3-0.6B M1 Pro Metal "
                                "ctx-1k-4k-16k-o128-b1 public/fusion envelope")


def semantic_runtime(target):
    return "mlx-m1pro"


def resolve_model(target, python, offline, run):
    return resolve_hf(target, python, offline, run)


def preflight(target, python, run):
    import json
    from orchestrate.experiment_target import device_run
    from orchestrate.reproduce_campaign import ReproductionError

    def _run(argv, **kwargs):
        return device_run(target, argv, run=run, **kwargs)

    _run([str(python), "-c", "import torch, mlx.core, mlx_lm, huggingface_hub; "
          "assert torch.backends.mps.is_available(), 'PyTorch MPS unavailable'"], capture=True)
    hardware = json.loads(_run([str(python), "-c", "import json, mlx.core as mx; "
                                "print(json.dumps(mx.device_info()))"], capture=True).stdout)
    if (hardware.get("device_name") != target.device_name or
            hardware.get("memory_size") != target.memory_bytes):
        raise ReproductionError(
            f"hardware mismatch: expected {target.device_name}/{target.memory_bytes} bytes, "
            f"observed {hardware.get('device_name')}/{hardware.get('memory_size')} bytes")
    pinned = json.loads(run([str(python), "-c", (
        "import json; from enginetailor.models.mlx import runner as r, bench_context as b; b.load_suite(); "
        "print(json.dumps({'model': r.DEFAULT_MODEL, 'revision': r.DEFAULT_REVISION, "
        "'tiers': list(b.TIERS), 'steps': b.OUTPUT_TOKENS}))")], capture=True).stdout)
    if pinned != {"model": target.repo_id, "revision": target.revision,
                  "tiers": target.workload["prompt_tokens"], "steps": target.workload["steps"]}:
        raise ReproductionError("trusted context benchmark pins differ from the reviewed target config")
