"""Launch envelope for the reviewed Qwen3-ASR Apple M2 experiment."""
from pathlib import Path


def validate(target):
    from orchestrate.reproduce_campaign import ReproductionError
    from enginetailor.models.qwen3_asr.contract import MODEL, REVISION, read_suite

    # The configuration loader confines this suite path to the repository.
    from orchestrate.reproduce_campaign import REPO
    suite_path = REPO / target.experiment["semantic"]["suite"]
    suite = read_suite(suite_path)
    if (target.target_id != "qwen3-asr-17b-m2-bf16-offline-v1"
            or target.accelerator != "metal"
            or target.device_name != "Apple M2" or target.memory_bytes != 17179869184
            or target.experiment["resources"]["mode"] != "lock"
            or target.repo_id != MODEL or target.revision != REVISION
            or not target.checkpoint_manifest
            or target.workload != suite.get("workload")
            or target.experiment["semantic"]["baseline_variant"] != "public"
            or target.experiment["semantic"]["candidate_variant"] != "candidate"):
        raise ReproductionError("mlx_qwen3_asr requires the reviewed Qwen3-ASR-1.7B "
                                "Apple M2/16 GiB Metal workload, pinned checkpoint manifest, "
                                "and public/candidate selections")


def semantic_runtime(target):
    return "qwen3-asr-mlx"


def resolve_model(target, python, offline, run):
    import os
    from orchestrate.reproduce_campaign import ReproductionError
    from enginetailor.models.qwen3_asr.contract import snapshot_identity

    raw = os.environ.get("ENGINETAILOR_MODEL_DIR")
    if not raw or not Path(raw).expanduser().is_dir():
        raise ReproductionError("ASR launch requires the downloaded ModelScope snapshot via --snapshot")
    snapshot = Path(raw).expanduser().resolve()
    identity = snapshot_identity(snapshot)
    if (identity["model"] != target.repo_id or identity["revision"] != target.revision
            or identity["manifest_sha256"] != target.checkpoint_manifest):
        raise ReproductionError("ASR snapshot differs from the reviewed ModelScope identity")
    return snapshot


def preflight(target, python, run):
    import json
    from orchestrate.experiment_target import device_run
    from orchestrate.reproduce_campaign import ReproductionError

    probe = device_run(target, [str(python), "-c",
        "import json; from enginetailor.models.qwen3_asr.collector import preflight; "
        "print(json.dumps(preflight()))"], run=run, capture=True)
    hardware = json.loads(probe.stdout)
    if (hardware.get("device_name") != target.device_name
            or hardware.get("memory_size") != target.memory_bytes):
        raise ReproductionError("ASR hardware differs from the reviewed experiment configuration")
    run([str(python), "-c", "import importlib.util; "
         "assert all(importlib.util.find_spec('enginetailor.models.qwen3_asr.' + name) "
         "is not None for name in ('contract', 'reference', 'gate', 'bench', 'smoke', 'collector')), "
         "'reviewed ASR infrastructure is missing'"], capture=True)
