"""Requalify the unchanged MiniCPM seed without fabricating a source promotion.

This campaign-specific preparation authority never applies source. Every later
public boundary repeats the committed archive, raw verification and both full
answer checks. Historical promotion and source-gain authorities are untouched.
"""
from __future__ import annotations

import datetime as dt
import copy
import hashlib
import json
from pathlib import Path
import subprocess
import sys

from . import collect, lifecycle, promotion, state, verification_evidence


class ExistingSourceError(ValueError):
    pass


STATUS = "existing_source_requalified"
PURPOSE = "final_own_corpus_source"
GATE = "enginetailor.models.minicpm.gate_performance_final"
TEMPLATE_COMMIT = "6f4201d3ed64dbf54e37cb4dfd2e36fac63a9a87"
SLUG = "minicpm-perf-final-source-qualification"
ROOT = "/Users/haiyan-mini/Agent4Kernel/EngineTailor"
BENCHMARK = ["python", "-P", ROOT + "/enginetailor/models/minicpm/bench_dspark.py",
             "--runtime-worktree", ".", "--repeats=5", "--output", "runs/" + SLUG + "/comparison-normal"]
# Campaign authority is separate from the unchanged frozen experiment in
# performance_contract. Only these reviewed owner windows may reuse its seed.
CAMPAIGNS = {
    "minicpm5-m4-performance-12h-20261007": {
        "slug": SLUG, "created_utc": "2026-10-07T04:02:09Z",
        "start_utc": "2026-10-07T04:02:09Z", "source_search_cutoff_utc": "2026-10-07T14:02:09Z",
        "deadline_utc": "2026-10-07T16:02:09Z",
    },
    "minicpm5-m4-astra-12h-20261008": {
        "slug": "minicpm-astra-final-source-qualification", "created_utc": "2026-10-08T00:51:09Z",
        "start_utc": "2026-10-08T00:51:03Z", "source_search_cutoff_utc": "2026-10-08T10:51:03Z",
        "deadline_utc": "2026-10-08T12:51:03Z",
        "window_path": "campaigns/minicpm5-m4-astra-12h-20261008/OWNER-WINDOW.json",
        "window_sha256": "f19f8d115496e9cc4a879d92b4c659031e24efd4ea6ad808f8973fdfd414de7a",
    },
    "minicpm5-m4-astra-renewal-20261008": {
        "slug": "minicpm-astra-renewal-final-source-qualification", "created_utc": "2026-10-08T10:27:33Z",
        "start_utc": "2026-10-08T10:20:16Z", "source_search_cutoff_utc": "2026-10-08T22:01:03Z",
        "deadline_utc": "2026-10-09T00:51:03Z",
        "window_path": "campaigns/minicpm5-m4-astra-renewal-20261008/OWNER-WINDOW.json",
        "window_sha256": "03243f397accbd04c8f1240d6b18c8cbc61e16dee63982a4161ca46343750412",
    },
}


def _campaign(st):
    if st.name not in CAMPAIGNS:
        raise ExistingSourceError("unchanged-source reuse requires a reviewed campaign identity")
    return CAMPAIGNS[st.name]


def _benchmark(slug):
    return [*BENCHMARK[:-1], "runs/" + slug + "/comparison-normal"]


def _owner_window(repo, st, policy):
    parse = lambda value: dt.datetime.strptime(value, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=dt.timezone.utc)
    if (st.created_utc != policy["created_utc"]
            or st.wall_window() != (parse(policy["start_utc"]), parse(policy["deadline_utc"]))
            or st.original_window.get("source_search_cutoff_utc") != policy["source_search_cutoff_utc"]):
        raise ExistingSourceError("reuse cannot alter the original created_utc/cutoff/hard deadline")
    if "window_path" in policy:
        from .continuation import verify_original_window
        if (getattr(st, "continuations", []) or st.original_window.get("spec_path") != policy["window_path"]
                or st.original_window.get("spec_sha256") != policy["window_sha256"]):
            raise ExistingSourceError("reuse requires this campaign's exact original owner-window proof")
        committed(repo, policy["window_path"], policy["window_sha256"])
        verify_original_window(st, repo=repo)


def digest(raw):
    return hashlib.sha256(raw).hexdigest()


def committed(repo, path, expected=None, *, ref="main"):
    """Require canonical regular local bytes equal the named immutable Git blob."""
    relative = Path(path)
    if (not isinstance(path, str) or relative.is_absolute() or not relative.parts
            or relative.as_posix() != path or any(p in {".", ".."} for p in relative.parts)):
        raise ExistingSourceError("noncanonical committed evidence path")
    local = repo / relative
    if local.resolve(strict=True) != local or not local.is_file():
        raise ExistingSourceError("committed evidence must be a regular file")
    entry = promotion._git(repo, "--literal-pathspecs", "ls-tree", ref, "--", path)
    blob = promotion._git(repo, "show", f"{ref}:{path}", text=False)
    if (entry.returncode or not entry.stdout.startswith(("100644 blob ", "100755 blob "))
            or blob.returncode or local.read_bytes() != blob.stdout
            or (expected is not None and digest(blob.stdout) != expected)):
        raise ExistingSourceError("evidence must be committed unchanged: " + path)
    return blob.stdout


def _exact_commit(repo, value):
    if not isinstance(value, str) or lifecycle.resolve_commit(repo, value) != value:
        raise ExistingSourceError("require a full exact commit")
    if promotion._git(repo, "merge-base", "--is-ancestor", value, "main").returncode:
        raise ExistingSourceError("reviewed commit must remain reachable from main")
    return value


def _closure(repo, spec, seed, reviewed):
    from . import target_publish as public
    # An immutable reviewed template supplies the closed allowlist; no ambient
    # main inventory or caller-supplied overlay origin can expand it.
    path = "campaigns/minicpm5-m4-performance-12h-20261007/delivery-review/target-spec.performance.DRAFT.json"
    template = public._read_json_blob(repo, TEMPLATE_COMMIT, path)
    template["overlay_files"].remove("targets/minicpm5-2b-m4-bf16-agent-v1/performance/DELIVERY.md")
    if (any(spec.get(k) != template[k] for k in ("common_runtime_files", "overlay_files", "generated_source_overrides"))
            or spec.get("delivery", {}).get("tools") != template["delivery"]["tools"]
            or spec.get("reference_relocations") or "controller_overlay_files" in spec):
        raise ExistingSourceError("reuse requires the exact closed seed inventory and four reviewed tools")
    closure = {}
    for path in template["common_runtime_files"] + template["overlay_files"]:
        entries = [public._tree_blob(repo, ref, path) for ref in (seed, reviewed, "main")]
        if len(set(entries)) != 1:
            raise ExistingSourceError("seed runtime/overlay mode or blob drifted: " + path)
        mode, blob = entries[0]
        closure[path] = {"origin": seed, "mode": mode, "blob": blob}
    tools = {}
    for path in [*template["delivery"]["tools"]]:
        mode, blob = public._tree_blob(repo, reviewed, path)
        if (public._tree_blob(repo, "main", path) != (mode, blob)
                or public._tree_blob(repo, TEMPLATE_COMMIT, path) != (mode, blob)):
            raise ExistingSourceError("reviewed delivery tool drifted: " + path)
        tools[path] = {"origin": reviewed, "mode": mode, "blob": blob}
    return closure, tools


def _task_archive(repo, st, slug, seed):
    campaign_policy = _campaign(st)
    task = promotion._qualification_task(st, slug, seed)
    if task.get("source_change_paths") != []:
        raise ExistingSourceError("final qualification cannot authorize source changes")
    archive = "runs/" + slug
    material = task["task_material"]
    for name, pin, snapshot in (("TASK.md", "task_sha256", "task_snapshot"),
                                (".task-contract.json", "contract_sha256", "contract_snapshot")):
        raw = committed(repo, archive + "/" + name, material[pin])
        location = Path(material[snapshot])
        snapshot_root = (repo / "campaigns" / st.name / "dispatch-snapshots"
                         / f"{slug}-{material['task_sha256'][:12]}-{material['contract_sha256'][:12]}")
        expected_name = "TASK.md" if name == "TASK.md" else "task-contract.json"
        if not location.is_absolute() or location != snapshot_root / expected_name:
            raise ExistingSourceError("dispatch snapshot must be absolute and retained")
        committed(repo, location.relative_to(repo).as_posix(), material[pin])
    contract = json.loads(committed(repo, archive + "/.task-contract.json"))
    front = collect.parse_front_matter(committed(repo, archive + "/TASK.md").decode())
    policy, acceptance, benchmark = contract["policy"], contract["acceptance"], contract["benchmark"]
    from orchestrate.gate_registry import capability, validate_invocation
    validate_invocation(GATE, acceptance["argv"], precision=acceptance["precision"],
                        fp8_baseline_attr=acceptance.get("fp8_baseline_attr") or "")
    if (slug != campaign_policy["slug"] or front.get("qualification_purpose") != PURPOSE
            or contract.get("source_sha256") != material["task_sha256"]
            or policy.get("change_class") != "measurement" or policy.get("integration_policy") != "archive_only"
            or policy.get("source_change_paths") != [] or acceptance.get("gate_module") != GATE
            or not capability(GATE).qualification_only
            or benchmark.get("argv") != _benchmark(campaign_policy["slug"]) or benchmark.get("repeats") != 5
            or benchmark.get("environment") != {} or acceptance.get("environment") != {}
            or benchmark.get("guardrail_argv") != ["python", "-m", GATE, "--negative-control"]
            or benchmark.get("guardrail_environment") != {}):
        raise ExistingSourceError("require actual final own-corpus qualification; preparation/calibration is insufficient")
    committed(repo, archive + "/RESULT.md")
    report = collect.collect(repo / archive / "RESULT.md")
    f = report["front_matter"]
    if (collect._to_bool(f.get("successful_source_qualification", "")) is not True
            or f.get("slug") != slug or f.get("candidate_commit") != seed
            or task["result"].get("candidate_commit") != seed or report["gate"] != "PASS"
            or report["verdict"] != "STOP" or task["result"].get("verdict") != "STOP"
            or report["default_on"] is not False or report["task_done_slug"] != slug):
        raise ExistingSourceError("final report lacks successful exact-tip qualification")
    meta = committed(repo, archive + "/META.md").decode()
    if (f"- base:        {seed}" not in meta or f"- head:        {seed}" not in meta
            or committed(repo, archive + "/diff.patch").strip()
            or committed(repo, archive + "/.task-base").decode().strip() != seed):
        raise ExistingSourceError("final archive is not the unchanged exact seed")
    return task, contract, archive


def _raw_gate(records, seed, pins):
    from enginetailor.models.minicpm import gate_performance_final as final, gate_dspark_final, gate_dspark
    from enginetailor.models.minicpm.gate import score as trusted_score
    from enginetailor.models.minicpm.contract import sha256_file
    expected = {"source_commit": seed, "campaign": pins.CAMPAIGN, "reference_sha256": pins.REFERENCE_SHA256,
                "original_sha256": pins.ORIGINAL_SHA256, "suite_sha256": pins.SUITE_SHA256,
                "trusted_gate_sha256": sha256_file(final.__file__),
                "numerical_algorithm_sha256": sha256_file(gate_dspark_final.__file__), "speed_admission": False}
    scoped = [r for r in records if r.get("trusted_gate_sha256") == expected["trusted_gate_sha256"]]
    if len(scoped) != 2 or {r.get("corrupt") for r in scoped} != {False, True}:
        raise ExistingSourceError("independent raw evidence needs one final faithful gate and corrupt control")
    edge_names = [name for i in (0, 3, 7) for name in
                  (f"accepted-prefix-{i}", "bonus-eos-all-accept" if i == 7 else f"replacement-eos-accepted-{i}")]
    edge_names += [f"budget-{i}" for i in range(1, 10)] + [f"model-derived-eos-slot-{i}" for i in (0, 1, 3, 7)]
    edge_names += ["fresh-reversed-repeated", "valid-4096-span", "context-overflow-rejected"]
    cases = json.loads(pins.REFERENCE_PATH.read_bytes())["cases"]
    for r in scoped:
        corrupt = r["corrupt"]
        if (any(r.get(k) != v for k, v in expected.items()) or type(corrupt) is not bool
                or r.get("passed") is not (not corrupt) or r.get("control_passed") is not corrupt):
            raise ExistingSourceError("raw final gate/control binding is red or stale")
        for child in (r["untapped_off"], r["historical_joint"]):
            if (any(child.get(k) != expected[k] for k in ("source_commit", "reference_sha256", "suite_sha256"))
                    or child.get("corrupt") is not corrupt or child.get("negative_control_rejected") is not True
                    or child.get("passed") is not (not corrupt)
                    or type(child.get("peak_memory_bytes")) is not int
                    or not 0 <= child["peak_memory_bytes"] <= 17179869184):
                raise ExistingSourceError("raw untapped/tapped numerical or control evidence differs")
        if (r["untapped_off"].get("capture_hidden_taps") is not False
                or r["historical_joint"].get("trusted_gate_sha256") != sha256_file(gate_dspark.__file__)
                or [e.get("test") for e in r["historical_joint"]["edges"]] != edge_names):
            raise ExistingSourceError("raw final evidence lacks exact untapped OFF and all22 state edges")
        for aggregate, child, component in (("untapped_teacher_forced", "untapped_off", "untapped_teacher_forced"),
                                             ("tapped_t1_teacher_forced", "historical_joint", "off_teacher_forced"),
                                             ("block_teacher_forced", "historical_joint", "block_teacher_forced")):
            if r[aggregate] != r[child].get(component):
                raise ExistingSourceError("raw final aggregate differs from its actual component score")
        for key in ("untapped_teacher_forced", "tapped_t1_teacher_forced", "block_teacher_forced"):
            score = r[key]
            rows = score.get("cases", [])
            if [row.get("id") for row in rows] != [case["id"] for case in cases]:
                raise ExistingSourceError("raw numerical score omits own frozen reference cases")
            reconstructed = {}
            for case, row in zip(cases, rows):
                steps = row.get("mismatch_steps")
                if (not isinstance(steps, list) or any(type(i) is not int or not 0 <= i < len(case["token_ids"]) for i in steps)
                        or steps != sorted(set(steps))):
                    raise ExistingSourceError("raw numerical mismatch positions are malformed")
                reconstructed[case["id"]] = [(t + 1) % 130560 if i in steps else t for i, t in enumerate(case["token_ids"])]
            if trusted_score(cases, reconstructed) != score:
                raise ExistingSourceError("raw numerical summary differs from the unchanged scorer and own case populations")
            if (score.get("passed") is not (not corrupt) or set(score.get("languages", {})) != {"en", "zh"}
                    or any(type(score.get(k)) is not int for k in ("matched", "total"))
                    or score["total"] <= 0 or score["agreement"] != score["matched"] / score["total"]):
                raise ExistingSourceError("raw numerical population is malformed")
            populations = [score, *score["languages"].values()]
            if any(type(s.get("matched")) is not int or type(s.get("total")) is not int
                   or not 0 <= s["matched"] <= s["total"] or s["total"] <= 0
                   or s.get("agreement") != s["matched"] / s["total"] for s in populations):
                raise ExistingSourceError("raw numerical population totals differ")
            if any(score[k] != sum(s[k] for s in score["languages"].values()) for k in ("matched", "total")):
                raise ExistingSourceError("raw numerical language totals do not cover the overall population")
            passed = all(s["matched"] * 100 >= 98 * s["total"] for s in populations)
            if passed is not (not corrupt):
                raise ExistingSourceError("raw numerical scorer/control does not pass unchanged98 rule")
        predictions = r["untapped_off"].get("predictions")
        if (not isinstance(predictions, dict) or any(type(t) is not int or not 0 <= t < 130560
                for tokens in predictions.values() for t in tokens)
                or trusted_score(cases, predictions) != r["untapped_teacher_forced"]):
            raise ExistingSourceError("raw untapped full trajectory predictions differ from own reference scoring")


def _independent(repo, st, task, seed, pins):
    slug = _campaign(st)["slug"]
    evidence = task["verify"]["evidence"]
    prefix = f"campaigns/{st.name}/independent-verification/{slug}/"
    if not evidence.get("path", "").startswith(prefix) or Path(evidence["path"]).name != "receipt.json":
        raise ExistingSourceError("independent receipt must belong to this campaign final task")
    destination = Path(st.integration_worktree).resolve(strict=True)
    if lifecycle.resolve_commit(destination, "HEAD") != seed or promotion._git(destination, "status", "--porcelain").stdout.strip():
        raise ExistingSourceError("integration worktree must be clean at the exact seed")
    verification_evidence.validate_record(repo, evidence, {**task, "worktree": str(destination)}, seed)
    receipt = json.loads(committed(repo, evidence["path"], evidence["sha256"]))
    if (receipt.get("schema_version") != 1 or receipt.get("returncode") != 0 or receipt.get("selected_gate") != GATE
            or receipt.get("slug") != slug
            or receipt.get("argv") != ["bash", str(repo / "orchestrate/verify.sh"), slug]
            or Path(receipt.get("accelerator_lock", "")).expanduser().resolve() != Path("~/.cache/enginetailor/metal-measure.lock").expanduser().resolve()
            or receipt.get("effective_verify_env") != task.get("verify_env")):
        raise ExistingSourceError("independent receipt must bind the final authority and captured environment")
    _exact_commit(repo, receipt["controller_commit"])
    started = dt.datetime.fromisoformat(receipt["started_utc"].replace("Z", "+00:00"))
    ended = dt.datetime.fromisoformat(receipt["ended_utc"].replace("Z", "+00:00"))
    window_start, window_end = st.wall_window()
    dispatched = dt.datetime.fromisoformat(task["dispatched_utc"].replace("Z", "+00:00"))
    if not window_start <= dispatched <= started <= ended <= window_end:
        raise ExistingSourceError("final verification is outside the original owner window")
    env = task["verify_env"]
    if (env.get("ENGINETAILOR_SEMANTIC_CANDIDATE_VARIANT") != "dspark-off"
            or env.get("ENGINETAILOR_SEMANTIC_BASELINE_VARIANT") != "candidate"
            or env.get("ENGINETAILOR_SEMANTIC_BASELINE") != seed
            or Path(env.get("ENGINETAILOR_SEMANTIC_REFERENCE", "")).resolve() != pins.ORIGINAL_PATH.resolve()
            or Path(env.get("ENGINETAILOR_SEMANTIC_SUITE", "")).resolve() != pins.SUITE_PATH.resolve()):
        raise ExistingSourceError("final qualification needs captured own-corpus primary OFF selection")
    expected_tools = {p.relative_to(repo).as_posix() for pattern in ("*.py", "*.sh")
                      for p in (repo / "orchestrate").rglob(pattern)}
    expected_tools |= {p.relative_to(repo).as_posix() for p in (repo / "enginetailor/models/minicpm").glob("*.py")}
    expected_sources = set(promotion._git(repo, "ls-tree", "-r", "--name-only", seed, "--", "enginetailor/models/minicpm").stdout.splitlines())
    expected_sources = {p for p in expected_sources if p.endswith(".py") and p.count("/") == 3}
    expected_inputs = {str(p.relative_to(Path("/"))) for p in [pins.SUITE_PATH, *pins.ORIGINAL_PATH.glob("*.json")]}
    for key, expected_paths in (("tools_after", expected_tools), ("source_after", expected_sources), ("inputs_after", expected_inputs)):
        if {b["path"] for b in receipt[key]} != expected_paths:
            raise ExistingSourceError("final independent receipt omits complete " + key + " binding")
    folder = Path(evidence["path"]).parent
    for binding in receipt["raw_output"]:
        committed(repo, (folder / binding["path"]).as_posix(), binding["sha256"])
    for binding in receipt["tools_after"]:
        committed(repo, binding["path"], binding["sha256"])
    for binding in receipt["inputs_after"]:
        location = Path("/") / binding["path"]
        committed(repo, location.relative_to(repo).as_posix(), binding["sha256"])
    stdout = committed(repo, (folder / "stdout.log").as_posix()).decode()
    records = [json.loads(line[len("MEASUREMENT_JSON "):]) for line in stdout.splitlines() if line.startswith("MEASUREMENT_JSON ")]
    _raw_gate(records, seed, pins)
    return dict(evidence)


def _answers(repo, st, task, archive, seed, pins):
    from enginetailor.models.minicpm import gate_semantic_performance as semantic
    from enginetailor.models.minicpm.contract import sha256_file, canonical_hash
    from . import source_gain_review as reviews
    root = repo / archive / "evidence"
    descriptor = json.loads(committed(repo, archive + "/evidence/final-source-qualification.json"))
    expected = {"schema": "enginetailor.final_own_corpus_source.v1", "purpose": PURPOSE,
                "campaign": st.name, "source_commit": seed, "original_sha256": pins.ORIGINAL_SHA256,
                "reference_sha256": pins.REFERENCE_SHA256, "suite_sha256": pins.SUITE_SHA256}
    if (set(descriptor) != set(expected) | {"artifacts"}
            or any(descriptor.get(k) != v for k, v in expected.items())):
        raise ExistingSourceError("final full-answer descriptor has stale source/corpus/purpose")
    census = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file() or p.is_symlink()}
    census.discard("final-source-qualification.json")
    if not descriptor["artifacts"] or set(descriptor["artifacts"]) != census:
        raise ExistingSourceError("final full-answer artifact census is incomplete")
    for path, expected_sha in descriptor["artifacts"].items():
        committed(repo, (Path(archive) / "evidence" / path).as_posix(), expected_sha)
    oracle = json.loads(pins.REFERENCE_PATH.read_bytes())
    for mode, folder in (("dspark-off", "semantic"), ("dspark-on", "semantic-on")):
        output = root / folder
        candidate = json.loads((output / "candidate.json").read_bytes())
        draft_path = candidate["draft"]["path"]
        if Path(draft_path).resolve() != Path(task["verify_env"]["ENGINETAILOR_DSPARK_DRAFT_DIR"]).resolve():
            raise ExistingSourceError("final semantic official draft differs from dispatch")
        argv = [sys.executable, "-P", str(Path(semantic.__file__)), "--check-review",
                "--candidate-worktree", st.integration_worktree, "--baseline", seed, "--baseline-variant", "candidate",
                "--candidate-variant", mode, "--runtime", "minicpm-mlx", "--suite", str(pins.SUITE_PATH),
                "--snapshot", oracle["snapshot"]["path"], "--draft-snapshot", draft_path,
                "--reference", str(pins.ORIGINAL_PATH), "--output", str(output)]
        result = subprocess.run(argv, cwd=repo, capture_output=True, text=True, timeout=180)
        if result.returncode or "SEMANTIC REVIEW ACCEPTED" not in result.stdout:
            raise ExistingSourceError("complete " + mode + " final answer review failed: " + (result.stderr or result.stdout)[-600:])
    comparison = json.loads((root / "comparison-normal/comparison.json").read_bytes())
    suite = json.loads(pins.SUITE_PATH.read_bytes())
    original_request = json.loads((pins.ORIGINAL_PATH / "request.json").read_bytes())
    inputs = json.loads((pins.ORIGINAL_PATH / "inputs.json").read_bytes())
    from enginetailor.models.minicpm.dspark_contract import draft_identity
    identity = {"snapshot": original_request["snapshot"], "draft": draft_identity(draft_path),
                "suite_sha256": pins.SUITE_SHA256, "inputs_sha256": canonical_hash(inputs)}
    rows = reviews.comparison_rows(comparison, task, "normal", identity, suite["cases"])
    review = json.loads((root / "comparison-normal/final-review.json").read_bytes())
    header = {**expected, "benchmark_sha256": comparison["benchmark_sha256"],
              "comparison_sha256": sha256_file(root / "comparison-normal/comparison.json")}
    if any(review.get(k) != v for k, v in header.items()) or not isinstance(review.get("reviewer"), str) or not review["reviewer"].strip():
        raise ExistingSourceError("final normal-output full review header differs")
    originals = {a["id"]: a for a in json.loads((pins.ORIGINAL_PATH / "original.json").read_bytes())["answers"]}
    reviews.decisions(review, originals, rows)
    return {"path": archive + "/evidence/final-source-qualification.json", "sha256": digest(committed(repo, archive + "/evidence/final-source-qualification.json"))}


def validate(st, slug, *, repo, spec_path, reviewed_main_commit, evidence_path):
    if st.name == "qwen3-m4-text-agent-12h-20261010-s04":
        from .text_existing_source import validate as validate_text
        return validate_text(st, slug, repo=repo, spec_path=spec_path,
                             reviewed_main_commit=reviewed_main_commit, evidence_path=evidence_path)
    from enginetailor.models.minicpm import performance_contract as pins
    from orchestrate import target_minicpm_performance as adapter
    from .target_publish import _validate_delivery
    repo = repo.resolve(strict=True)
    policy = _campaign(st)
    pins.require_frozen()
    for path in [pins.REFERENCE_PATH, pins.REFERENCE_PATH.with_suffix(".receipt.json"), pins.SUITE_PATH,
                 *(p for p in pins.ORIGINAL_PATH.iterdir() if p.is_file())]:
        committed(repo, path.relative_to(repo).as_posix(), digest(path.read_bytes()))
    if (st.substrate_kind != "existing_target"
            or st.target_identity.get("id") != "minicpm5-2b-m4-bf16-agent-v1"
            or st.target_branch != "target/minicpm5-2b-m4-bf16-agent-v1"
            or st.status not in promotion._PROMOTABLE_CAMPAIGN_STATES or st.running_tasks()
            or any(t.get("merge", {}).get("archived") is not True for t in st.tasks.values())):
        raise ExistingSourceError("reuse requires this terminal, fully archived existing-target campaign")
    seed = promotion._integration_head(st, repo)
    if seed != st.substrate_commit or seed != pins.ORIGINAL_SOURCE_COMMIT or promotion._git(repo, "diff", "--name-only", st.substrate_commit, seed).stdout:
        raise ExistingSourceError("reuse requires exact integration==seed and empty delta")
    _owner_window(repo, st, policy)
    reviewed = _exact_commit(repo, reviewed_main_commit)
    for path in (spec_path, evidence_path):
        if not isinstance(path, str) or not path.startswith(f"campaigns/{st.name}/delivery-review/"):
            raise ExistingSourceError("reuse spec and independent review must remain in this campaign delivery-review")
    raw_spec = committed(repo, spec_path, ref=reviewed)
    committed(repo, spec_path, digest(raw_spec))
    spec = json.loads(raw_spec)
    adapter.validate_spec(spec)
    _validate_delivery(spec)
    if (spec.get("source_commit") != seed or spec["experiment_binding"]["accepted_source_commit"] != seed
            or spec["experiment_binding"]["final_qualification_source_commit"] != seed
            or spec.get("branch") != st.target_branch):
        raise ExistingSourceError("ready spec must bind the unchanged qualified seed")
    closure, tools = _closure(repo, spec, seed, reviewed)
    task, contract, archive = _task_archive(repo, st, slug, seed)
    receipt = _independent(repo, st, task, seed, pins)
    if spec["experiment_binding"]["final_qualification_receipt_sha256"] != receipt["sha256"]:
        raise ExistingSourceError("ready spec does not bind the actual new final independent receipt")
    answers = _answers(repo, st, task, archive, seed, pins)
    evidence = committed(repo, evidence_path, ref=reviewed)
    committed(repo, evidence_path, digest(evidence))
    review = json.loads(evidence)
    required = {"schema": "enginetailor.existing_source_review.v1", "campaign": st.name, "source_commit": seed,
                "qualification_task": slug, "spec_sha256": digest(raw_spec), "independent_verification": receipt,
                "full_answer_proof": answers,
                "seed_closure": {p: {k: v for k, v in b.items() if k != "origin"} for p, b in closure.items()},
                "delivery_tools": {p: {k: v for k, v in b.items() if k != "origin"} for p, b in tools.items()}}
    if (set(review) != set(required) | {"reviewer", "reason", "verdict"}
            or any(review.get(k) != v for k, v in required.items()) or review.get("verdict") != "PASS"
            or any(not isinstance(review.get(k), str) or not review[k].strip() for k in ("reviewer", "reason"))):
        raise ExistingSourceError("committed independent manager reuse review lacks exact final/source/spec/tool bindings")
    return {"schema_version": 1, "kind": "reused_existing_source", "campaign": st.name,
            "source_commit": seed, "source_applied": False, "changed_paths": [], "qualification_task": slug,
            "reviewed_main_commit": reviewed, "spec_path": spec_path, "spec_sha256": digest(raw_spec),
            "evidence_path": evidence_path, "evidence_sha256": digest(evidence), "search_outcome": st.status,
            "independent_verification": receipt, "full_answer_proof": answers,
            "seed_closure": closure, "delivery_tools": tools, "task_material": copy.deepcopy(task["task_material"]),
            "target_identity": copy.deepcopy(st.target_identity), "owner_window": copy.deepcopy(st.original_window)}


def revalidate(st, *, repo, spec_path=None):
    record = st.promotion
    proof = record.get("reuse_proof", {})
    if (record.get("status") != STATUS or record.get("source_applied") is not False
            or record.get("source_commit") != proof.get("source_commit") or "main_commit" in record or "base_commit" in record
            or record.get("qualification_task") != proof.get("qualification_task")
            or record.get("changed_paths") != [] or (spec_path is not None and str(spec_path) != proof.get("spec_path"))):
        raise ExistingSourceError("forged or mismatched existing-source reuse record")
    expected = validate(st, proof["qualification_task"], repo=repo, spec_path=proof["spec_path"],
                        reviewed_main_commit=proof["reviewed_main_commit"], evidence_path=proof["evidence_path"])
    if proof != expected:
        raise ExistingSourceError("existing-source proof changed after binding")
    return expected


def validate_public_spec(repo, spec, proof):
    """Reject target spec substitution after a legitimate reuse binding."""
    if proof.get("kind") == "reused_text_agent_source":
        from .text_existing_source import validate_public_spec as validate_text_spec
        return validate_text_spec(repo, spec, proof)
    original = json.loads(committed(repo, proof["spec_path"], proof["spec_sha256"]))
    # The existing publisher owns only these generated provenance fields.
    generated = {"branch", "family", "model", "hardware", "workload", "history_mode", "source_repository",
                 "base_commit", "previous_projection_commit", "qualification", "delivery_source_commit"}
    if ({k: v for k, v in spec.items() if k not in generated}
            != {k: v for k, v in original.items() if k not in generated}
            or spec.get("source_commit") != proof["source_commit"]
            or spec.get("delivery_source_commit") != proof["reviewed_main_commit"]):
        raise ExistingSourceError("public spec differs from the committed reuse spec")
    if (any(spec.get(k) != proof["target_identity"][k] for k in ("model", "hardware", "workload"))
            or spec.get("history_mode") != "orphan_root"
            or spec.get("family") != (original.get("family") or proof["target_identity"]["id"])
            or spec.get("branch") != "target/minicpm5-2b-m4-bf16-agent-v1"
            or spec.get("base_commit") != ""):
        raise ExistingSourceError("public target identity differs from unchanged-source proof")


def bind(name, slug, *, repo, spec_path, reviewed_main_commit, evidence_path, dry_run=False):
    with state.campaign_lock(name):
        st = state.load(name)
        if st.promotion:
            raise ExistingSourceError("reuse cannot overwrite a promotion or old campaign record")
        proof = validate(st, slug, repo=repo, spec_path=spec_path,
                         reviewed_main_commit=reviewed_main_commit, evidence_path=evidence_path)
        if dt.datetime.now(dt.timezone.utc) >= st.wall_window()[1]:
            raise ExistingSourceError("unchanged-source binding cannot extend the owner hard deadline")
        if not dry_run:
            st.promotion = {"status": STATUS, "bound_utc": state.utcnow(), "source_commit": proof["source_commit"],
                            "source_applied": False, "changed_paths": [], "qualification_task": slug,
                            "reuse_proof": proof, "publication_status": "pending"}
            state.save(st)
        return {"status": STATUS, "reuse_proof": proof, "dry_run": dry_run}
