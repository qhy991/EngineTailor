"""No source file gains a hard-coded hex digest (docs/HASHING.md).

Pins in source code had become the main reason harmless edits broke gates.
Each count below is a ceiling: a new external-input pin goes into its model
contract or target manifest and raises that file's count in the same reviewed
change; removing a pin lowers it.
"""
import re
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DIGEST = re.compile(r"(?<![0-9A-Za-z])([0-9a-f]{64}|[0-9a-f]{40})(?![0-9A-Za-z])")
CEILING = {
    # Clef-Flash (both chips): frozen-evidence bindings and upstream source pins.
    "enginetailor/models/clef_flash/README.md": 1,
    "enginetailor/models/clef_flash/a04.py": 2,
    "enginetailor/models/clef_flash/contract.py": 2,
    "enginetailor/models/clef_flash/explore_gate.py": 2,
    "enginetailor/models/clef_flash/gate.py": 1,
    "enginetailor/models/clef_flash/m4a012.py": 2,
    "enginetailor/models/clef_flash/protocol_contract.py": 104,
    "enginetailor/models/clef_flash/snapshot_contract.py": 18,
    "orchestrate/target_clef.py": 1,
    "enginetailor/models/flux/loader_vae.py": 2,
    "enginetailor/models/kimi/README.md": 2,
    "enginetailor/models/kimi/gate_k3_situ.py": 3,
    "enginetailor/models/llama/bench_ostd.py": 1,
    "enginetailor/models/llamacpp/metal_contract.py": 1,
    "enginetailor/models/minicpm/contract.py": 2,
    "enginetailor/models/minicpm/dspark.py": 3,
    "enginetailor/models/minicpm/dspark_contract.py": 6,
    "enginetailor/models/mlx/agent_text_oracle_lifetime.py": 1,
    "enginetailor/models/mlx/bench_context.py": 2,
    "enginetailor/models/mlx/testdata/context-tiers.json": 12,
    "enginetailor/models/mlx/contracts.py": 1,
    "enginetailor/models/mlx/gate_m4.py": 1,
    "enginetailor/models/mlx/gate_questions.py": 1,
    "enginetailor/models/mlx/gate_semantic_realqa.py": 1,
    "enginetailor/models/mlx/m4/engine.py": 1,
    "enginetailor/models/mlx/m4/kernels.py": 1,
    "enginetailor/models/qwen35/SGLANG-TP2.md": 2,
    "enginetailor/models/qwen35/gate_sglang_tp2.py": 6,
    "enginetailor/models/qwen35/loader_moe.py": 3,
    "enginetailor/models/qwen35/sglang_tp2_contract.py": 4,
    "enginetailor/models/qwen35/testdata/qwen35_sglang_tp2_reference.json": 28,
    "enginetailor/models/qwen3_asr/contract.py": 2,
    "enginetailor/models/qwen_image21/README.md": 2,
    "enginetailor/models/qwen_image21/collector.py": 2,
    "enginetailor/models/walloss/bench.py": 2,
    "enginetailor/models/walloss/gate.py": 2,
    "enginetailor/models/walloss/loader.py": 14,
    "native/kvstore/prebuilt/sm_100/provenance.txt": 1,
    "native/qknorm/prebuilt/sm_100/provenance.txt": 1,
    "native/rmsnorm_a/prebuilt/sm_100/provenance.txt": 1,
    "native/rope_store/prebuilt/sm_100/provenance.txt": 1,
    "native/swiglu/prebuilt/sm_100/provenance.txt": 1,
    "native/swiglu/prebuilt/sm_110/provenance.txt": 4,
    "orchestrate/campaign/hmz_executor.py": 1,
    "orchestrate/campaign/search_finalize.py": 2,
    "orchestrate/campaign/target_text_corpus.py": 6,
    "orchestrate/campaign/text_existing_source.py": 4,
    "orchestrate/experiment_adapters/cuda_qwen3.py": 1,
    "orchestrate/experiment_adapters/mlx_minicpm.py": 1,
    "orchestrate/experiment_adapters/mlx_qwen3.py": 1,
    "orchestrate/experiment_adapters/mlx_qwen3_ctx.py": 1,
    "orchestrate/hmz_clef_judge.py": 1,
    "orchestrate/local_experiment.py": 1,
    "orchestrate/semantic_compare.py": 4,
    "orchestrate/target_agent_text.py": 2,
    "orchestrate/target_m4_realqa.py": 2,
    "orchestrate/target_qwen3.py": 1,
    "scripts/check_m4_packaging.py": 1,
    "scripts/mlx_qk_norm_rope_product_ab.py": 2,
    "scripts/serve_mlx_anthropic.py": 1,
    "scripts/use_anchors.sh": 3,
    # Registered by #475 at the count each file already carried. These pins
    # landed between 2026-10-22 and 2026-10-29 without the registration
    # docs/HASHING.md asks for, which left this gate red and therefore unable
    # to report the one thing it exists for: a file gaining a new digest.
    # External inputs: checkpoint, tokenizer and dataset identities.
    "enginetailor/models/qwen35_dlite/contract.py": 11,
    "enginetailor/models/jev/README.md": 2,
    "enginetailor/models/jev/contract.py": 2,
    "enginetailor/models/jev/requirements.txt": 2,
    "enginetailor/models/qwen3_tts/mlx/README.md": 1,
    "enginetailor/models/qwen3_tts/mlx/weights.py": 1,
    "orchestrate/experiment_adapters/mlx_qwen3_m4_ctx.py": 1,
    # Third-party source snapshots: the upstream revision, recorded as provenance.
    "enginetailor/models/d3lite/kernels.py": 2,
    "enginetailor/models/d3lite/native/gdn_fused_prep.metal": 1,
    "enginetailor/models/d3lite/vendor/mlx_lm_gated_delta.py": 1,
    "enginetailor/models/qwen_image21/engine.py": 1,
    # Frozen corpus and oracle: the digest binds semantic content.
    "enginetailor/models/clef_flash/vision_manifest.json": 105,
    "enginetailor/models/qwen35_dlite/gate_final.py": 1,
    # Staged removal, docs/HASHING.md "Existing pins that violate this policy
    # are being removed in stages". workload.json pairs every digest with an
    # absolute path, which the policy's external-input row forbids ("No
    # paths"). Re-serialising a frozen workload belongs to the d3lite owner.
    "enginetailor/models/d3lite/testdata/workload.json": 109,
}


def digest_counts():
    listed = subprocess.run(["git", "-C", str(ROOT), "ls-files", "-z", "orchestrate", "enginetailor",
                             "scripts", "native"], capture_output=True, check=True).stdout.split(b"\0")
    counts = {}
    for raw in listed:
        path = raw.decode()
        if not path or not (ROOT / path).is_file():
            continue
        found = len(DIGEST.findall((ROOT / path).read_bytes().decode(errors="replace")))
        if found:
            counts[path] = found
    return counts


def test_no_source_file_gains_a_digest_literal():
    grown = {path: (n, CEILING.get(path, 0)) for path, n in digest_counts().items()
             if n > CEILING.get(path, 0)}
    assert grown == {}, "hex digest literals above ceiling (count, ceiling); see docs/HASHING.md"


def test_ceilings_are_tight():
    counts = digest_counts()
    loose = {path: (counts.get(path, 0), ceiling) for path, ceiling in CEILING.items()
             if counts.get(path, 0) < ceiling}
    assert loose == {}, "lower these ceilings to the current count (count, ceiling)"
