"""CPU-only audit of this archive's eight complete image observations."""

from pathlib import Path
from PIL import Image
import hashlib
import itertools
import json
import math
import statistics

HERE = Path(__file__).resolve().parent
SOURCE_SHA = "9b910e1da34c0bbe967824fa595a6a1e01d3b343c20ba48b70071034303b7d94"
COLLECTOR_SHA = "7dc232a609c51f839e4df1bcfc2e00f1f9bd9c523a2929c272930f3a5aa13918"
ORIGIN = "5b4eefa4f2fe637602ad7fb6eee006fe1a633e7e"
RUNTIME = "f0bf9cf0506a2ae15115af1c72e3dc0093e41597"


def read(path):
    return json.loads(path.read_text())


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def canonical(value):
    return hashlib.sha256(
        json.dumps(
            value,
            sort_keys=True,
            separators=(",", ":"),
            ensure_ascii=False,
            allow_nan=False,
        ).encode()
    ).hexdigest()


def rgb(path):
    with Image.open(path) as image:
        return image.size, image.convert("RGB").tobytes()


def audit_group(name, size, draws):
    protocol = read(HERE / "protocol.json")
    settings = protocol["settings"]
    case = next(
        row for row in protocol["cases"] if row["id"] == "composition-en-" + size
    )
    root = HERE / "evidence" / name
    ref = next(
        row
        for row in read(HERE / "SOURCE.json")["references"]
        if row["case"] == case["id"]
    )
    reference = HERE / ref["relative"]
    assert sha(reference) == ref["sha256"]
    rows = []
    for draw, arm in draws:
        directory = root / draw
        job = read(root / (draw + ".job.json"))
        receipt = read(directory / "receipt.json")
        process = read(root / (draw + ".process.json"))
        samples = [
            json.loads(line)
            for line in (root / (draw + ".resources.jsonl")).read_text().splitlines()
        ]
        source = job["source"]
        expected_closure = {"checkout_root": None, "files": []}
        if arm == "fc25":
            assert source["selection"] == "candidate"
            assert source["commit"] == ORIGIN and source["entry_sha256"] == SOURCE_SHA
            expected_closure = {
                "checkout_root": source["checkout_root"],
                "files": [{"path": source["entry"], "sha256": SOURCE_SHA}],
            }
        else:
            assert source == {"selection": "reference", "runtime_revision": RUNTIME}
        expected_precision = {
            "quantization_bits": 4,
            "compute_override": None,
            "stream_dtype": "mlx.core.bfloat16",
        }
        checks = {
            "terminal_complete": receipt["status"] == process["status"] == "complete",
            "exit_zero_no_abort": process["exit_code"] == 0
            and process["resource_abort_reason"] is None,
            "source_binding": receipt["source"] == source,
            "canonical_job": receipt["job_sha256"] == canonical(job),
            "fixed_case": receipt["case"] == case
            and job["case_id"] == receipt["case_id"] == case["id"],
            "fixed_settings": job["settings"] == receipt["settings"] == settings,
            "timing_mode": job["mode"] == receipt["mode"] == "timing"
            and job["reference"] is None,
            "binding": job["binding"] == receipt["binding"],
            "precision": receipt["runtime_precision"] == expected_precision,
            "unchanged_collector": receipt["collector_sha256"] == COLLECTOR_SHA,
            "source_closure": receipt["candidate_source_closure"] == expected_closure,
            "saved_png_hash": sha(directory / "image.png")
            == receipt["artifacts"]["image.png"]["sha256"],
            "exact_reference_rgb": rgb(directory / "image.png") == rgb(reference),
            "completed_work": "40/40" in (root / (draw + ".log")).read_text()
            and 0 < receipt["generation_and_save_seconds"] < process["wall_seconds"],
            "sampled_rss": bool(samples)
            and max(row["rss_bytes"] for row in samples)
            == process["peak_sampled_rss_bytes"]
            < protocol["resources"]["rss_limit_bytes"],
            "sampled_swap": max(row["swap_growth_bytes"] for row in samples)
            == process["max_swap_growth_bytes"]
            <= protocol["resources"]["swap_growth_limit_bytes"],
            "disk_guard": min(row["free_disk_bytes"] for row in samples)
            >= protocol["resources"]["minimum_free_disk_bytes"],
            "monotonic_samples": all(
                a["elapsed_seconds"] <= b["elapsed_seconds"]
                for a, b in zip(samples, samples[1:])
            ),
            "timeout": 0
            < process["wall_seconds"]
            < protocol["resources"]["run_timeout_seconds"],
        }
        assert all(checks.values()), {draw: checks}
        rows.append(
            {
                "draw": draw,
                "implementation": arm,
                "seconds": process["wall_seconds"],
                "checks": checks,
                "resource_samples": len(samples),
                "rss_peak_bytes": process["peak_sampled_rss_bytes"],
                "swap_growth_bytes": process["max_swap_growth_bytes"],
                "mlx_peak_bytes": receipt["mlx_peak_bytes"],
                "job_sha256": canonical(job),
                "receipt_sha256": sha(directory / "receipt.json"),
                "image_sha256": sha(directory / "image.png"),
            }
        )
    pair_rows = []
    for index in range(2):
        arms = {
            row["implementation"]: row["seconds"]
            for row in rows[2 * index : 2 * index + 2]
        }
        pair_rows.append(
            {
                **arms,
                "log_gain": math.log(arms["stock"] / arms["fc25"]),
                "time_reduction_percent": 100 * (1 - arms["fc25"] / arms["stock"]),
            }
        )
    logs = [row["log_gain"] for row in pair_rows]
    ratio = math.exp(-statistics.mean(logs))
    probability = (
        sum(
            sum(s * x for s, x in zip(signs, logs)) >= sum(logs) - 1e-12
            for signs in itertools.product([-1, 1], repeat=2)
        )
        / 4
    )
    recorded = read(root / "RESULT.json")
    assert math.isclose(
        recorded["paired_time_reduction_percent"], 100 * (1 - ratio), abs_tol=1e-10
    )
    stats = {}
    for arm in ["stock", "fc25"]:
        seconds = [row["seconds"] for row in rows if row["implementation"] == arm]
        stats[arm] = {
            "n": len(seconds),
            "median_seconds": statistics.median(seconds),
            "minimum_seconds": min(seconds),
            "maximum_seconds": max(seconds),
        }
    return {
        "size": size,
        "rows": rows,
        "statistics": stats,
        "pairs": pair_rows,
        "paired_time_reduction_percent": 100 * (1 - ratio),
        "speedup": 1 / ratio,
        "one_sided_signflip_p": probability,
        "stable_gain": "unknown",
        "deployment_qualified": False,
        "full_internal_numerics": "unknown",
    }


def main():
    assert sha(HERE / "candidate/engine.py") == SOURCE_SHA
    assert sha(HERE / "collector.py") == COLLECTOR_SHA
    wide = audit_group(
        "wide",
        "1024x576",
        [
            ("draw-01-A", "stock"),
            ("draw-02-B", "fc25"),
            ("draw-03-B", "fc25"),
            ("draw-04-A", "stock"),
        ],
    )
    small = audit_group(
        "small",
        "512x512",
        [
            ("draw-01-stock", "stock"),
            ("draw-02-fc25", "fc25"),
            ("draw-03-fc25", "fc25"),
            ("draw-04-stock", "stock"),
        ],
    )
    small_review = read(HERE / "evidence/small/ROOT-REVIEW.json")
    wide_review = read(HERE / "evidence/wide/ROOT-REVIEW.json")
    assert small_review["images_reviewed"] == [row["draw"] for row in small["rows"]]
    assert wide_review["images"]["all_four_full_images_inspected"]
    assert small_review["owned_processes_reaped"] and small_review["metal_lock_idle"]
    result = {
        "status": "independently verified complete observations",
        "failed_images": 0,
        "source_sha256": SOURCE_SHA,
        "groups": [small, wide],
        "collection_cleanup_review": "small/ROOT-REVIEW.json",
        "root_full_image_review": {
            "status": "complete",
            "small": sha(HERE / "evidence/small/ROOT-REVIEW.json"),
            "wide": sha(HERE / "evidence/wide/ROOT-REVIEW.json"),
        },
        "no_source_promotion": True,
    }
    (HERE / "evidence/PERFORMANCE.json").write_text(json.dumps(result, indent=2) + "\n")
    for group in result["groups"]:
        print(
            group["size"], group["statistics"], group["paired_time_reduction_percent"]
        )


if __name__ == "__main__":
    main()
