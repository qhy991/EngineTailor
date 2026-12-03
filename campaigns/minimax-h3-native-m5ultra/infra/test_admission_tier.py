"""CPU-only checks of the stage-2 two-stage admission tier: run order and early stopping through the real
``submit()`` (stubbed builds and runs), the incumbent rule, vendored-bytes verification, pruning after the ledger
write, the gate_judge re-derivation, freeze --add-cells and the runner's timing parse. Git fixtures and stub
processes only; no Metal, no model."""
import contextlib, copy, json, subprocess, sys, tempfile, time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from orchestrate import minimax_h3_judge as judge  # noqa: E402
from enginetailor.models.minimax_h3 import gate_judge as gj  # noqa: E402
from enginetailor.models.minimax_h3 import freeze as freeze_mod, contracts, runner, gate, build as build_mod  # noqa: E402

results = []
def report(ok, msg):
    results.append(bool(ok)); print(f"{'PASS' if ok else 'FAIL'}: {msg}")


def sh(repo, *args):
    return subprocess.check_output(["git", "-C", str(repo), *args], text=True).strip()


def commit(repo, text, message, extra=None):
    path = Path(repo) / judge.VENDOR_REL / "h3.c"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text)
    for rel, body in (extra or {}).items():
        (Path(repo) / rel).parent.mkdir(parents=True, exist_ok=True); (Path(repo) / rel).write_text(body)
    sh(repo, "add", "-A"); sh(repo, "commit", "-q", "--allow-empty", "-m", message)
    return sh(repo, "rev-parse", "HEAD")


def new_repo(tmp):
    repo = Path(tmp) / "repo"; repo.mkdir()
    sh(repo, "init", "-q"); sh(repo, "config", "user.email", "t@t"); sh(repo, "config", "user.name", "t")
    return repo


CELLS = judge.TIERS["admission"]["cells"]
GAIN, CONFIRM, GUARDS = judge.ADMISSION_GAIN_CELL, judge.ADMISSION_CONFIRM_CELL, judge.ADMISSION_GUARD_CELLS
BASE_S = dict({c: 51.0 for c in GUARDS}, **{"s1-establish": 43.0, "s4-water": 95.0, GAIN: 554.0, CONFIRM: 4550.0})
NOISE = {"cell": 0.015, "suite": 0.03, "m4": 0.01, "p362": 0.01}
import hashlib, os
TOOLS = {n: {"path": os.path.realpath(f"/opt/homebrew/bin/{n}"),
             "sha256": hashlib.sha256(Path(os.path.realpath(f"/opt/homebrew/bin/{n}")).read_bytes()).hexdigest()}
         for n in ("ffmpeg", "ffprobe")}

# --- 1. tier shape ---
report(CELLS[0] == GAIN and CELLS[-1] == CONFIRM and CELLS[1:-1] == GUARDS, "admission order: m4, the six 22-frame shots, p362")
report([judge.pairs_for(judge.TIERS["admission"], c) for c in CELLS] == [3] + [2] * 6 + [1], "pairs: m4 3, guards 2, p362 1")
report(judge.TIERS["full"]["pairs"] == 2 and "cell_pairs" not in judge.TIERS["full"]
       and judge.TIERS["fast"]["cells"] == ("s1-establish", "s3-intervene", "s4-water"), "stage-1 tiers unchanged")


# --- 2. a fake measurement environment around the real submit() ---
@contextlib.contextmanager
def harness(tmp, repo, lane_branch="lane"):
    evidence = Path(tmp) / "evidence"; evidence.mkdir()
    config = {"schema": judge.CONFIG_SCHEMA, "repository": str(repo), "lane_branch": lane_branch,
              "evidence_root": str(evidence), "baseline_commit": "b" * 40, "baseline_source_digest": "d",
              "baseline_binary_sha256": "BASEBIN", "evaluator_paths": [], "noise": dict(NOISE), "pins": {},
              "memory_guard": {"max_swap_growth_gb": 2.0}, "prepare_max_bytes": 1, "_config_sha256": "c" * 64,
              "tools": TOOLS}
    plan = {"factors": {}, "calls": [], "frames_at_append": [], "current": None, "binary_override": {}}

    def fake_freeze(cfg, candidate, round_id):
        resolved = sh(repo, "rev-parse", candidate + "^{commit}")
        plan["current"] = resolved
        directory = evidence / "trials" / round_id; directory.mkdir(parents=True)
        return directory, Path(repo), resolved, sh(repo, "rev-parse", f"refs/heads/{lane_branch}")

    def fake_build(out, vendor, force=False):
        out = Path(out); out.mkdir(parents=True, exist_ok=True)
        base = "baseline" in str(out)
        tree = judge.vendor_tree(repo, plan["current"])
        binary = "BASEBIN" if base else plan["binary_override"].get(plan["current"], "BIN-" + tree)
        return {"binary": str(out / "h3"), "binary_sha256": binary, "shader_sha256": "SH" if base else "SH-" + binary,
                "compiler": "cc", "cwd": str(out), "source_digest": "S"}

    def fake_run(rec_build, cell, out, lock=True, **kw):
        out = Path(out); (out / "frames").mkdir(parents=True); (out / "frames/f0.ppm").write_bytes(b"f")
        (out / "audio.f32le").write_bytes(b"a")
        arm = "baseline" if rec_build["binary_sha256"] == "BASEBIN" else "candidate"
        pair = int(out.name[-1]) if out.name[-1].isdigit() else 0
        plan["calls"].append((cell, out.name))
        f = 1.0 if arm == "baseline" or out.name == "warm" else plan["factors"].get(cell, [1.0] * 3)[pair]
        return {"real_s": BASE_S[cell] * (1 + 0.0007 * pair) * f, "peak_footprint_bytes": 1, "path": str(out)}

    class Guard:
        def __init__(self, *_): pass
        def check(self, *_): pass

    real_append = judge.append_trial
    def append_spy(cfg, record):
        d = Path(record["evidence"]) if record.get("evidence") else None
        plan["frames_at_append"].append(bool(d and list(d.glob("runs/*/*/frames"))))
        return real_append(cfg, record)

    names = ("freeze", "check_evaluators", "refuse_vendor_symlinks", "refuse_committed_products", "baseline_vendor",
             "prepare_candidate", "swap_used_gb", "acquired_locks", "TreeGuard", "append_trial", "verify_vendor_bytes",
             "launch_agents_state")
    saved = [(judge, n, getattr(judge, n)) for n in names]
    saved += [(runner, "_escapes", runner._escapes), (runner, "_user_processes", runner._user_processes),
              (runner, "MACH_ALLOW", runner.MACH_ALLOW)]
    saved += [(build_mod, "build", build_mod.build), (runner, "run_cell", runner.run_cell),
              (gate, "load_capture", gate.load_capture), (gate, "judge_cell", gate.judge_cell)]
    try:
        judge.freeze = fake_freeze
        judge.check_evaluators = lambda *a: "e" * 64
        judge.refuse_vendor_symlinks = judge.refuse_committed_products = lambda *a: None
        judge.verify_vendor_bytes = lambda *a: None
        judge.launch_agents_state = lambda: plan.get("agents", {})
        runner._user_processes = lambda: {}
        runner.MACH_ALLOW = ("com.apple.test",)
        runner._escapes = lambda before: plan.get("prepare_escapes", [])
        judge.baseline_vendor = lambda *a: Path(tmp)
        judge.prepare_candidate = lambda *a, **k: {"status": "unsupported"}
        judge.swap_used_gb = lambda: 0.0
        judge.acquired_locks = lambda locks: contextlib.nullcontext()
        judge.TreeGuard = Guard
        judge.append_trial = append_spy
        build_mod.build = fake_build
        runner.run_cell = fake_run
        gate.load_capture = lambda: {"cells": {c: {} for c in CELLS}}
        gate.judge_cell = lambda out, frozen: {"exact": True, "problems": [], "frames_equal": 1, "frames_total": 1,
                                               "audio_equal": True}
        yield config, plan
    finally:
        for module, name, value in saved:
            setattr(module, name, value)


def receipts_of(row):
    return json.loads((Path(row["evidence"]) / "receipt.json").read_text())


with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    root = commit(repo, "v0", "root")
    seed = commit(repo, "seed", "seed"); sh(repo, "branch", "lane", seed)
    cands = {n: commit(repo, f"cand-{n}", n) for n in ("loser", "winner", "p362bad", "p362flat", "guardbad")}
    same_engine = commit(repo, "cand-winner", "same engine as winner, new commit")
    with harness(tmp, repo) as (config, plan):
        r0 = judge.submit(config, cands["loser"], "admission", "early-1")
        report(r0["status"] == "refused" and "lane tip itself" in r0["reason"], "submit: candidate before the lane-tip re-score is refused")
        tip = {c: [0.71, 0.71, 0.71] for c in CELLS}
        tip[GAIN] = [0.97, 0.97, 0.97]; tip[CONFIRM] = [0.996]
        plan["factors"] = tip; plan["calls"].clear()
        rs = judge.submit(config, seed, "admission", "rescore-1")
        order = [c for c, tag in plan["calls"] if tag != "warm"]
        report(rs["complete"] is True and rs["rescore"] is True and rs["incumbent"]["kind"] == "stock"
               and len(plan["calls"]) == 1 + 2 * (3 + 12 + 1), f"submit: lane-tip re-score is complete ({len(plan['calls'])} runs) against stock")
        report(order[:6] == [GAIN] * 6 and order[6:30] == [c for c in GUARDS for _ in range(4)] and order[30:] == [CONFIRM] * 2,
               "submit: run order m4 x3 pairs, guards x2, p362 x1")
        tags = [tag for c, tag in plan["calls"] if c == GAIN]
        report(tags == ["candidate0", "baseline0", "baseline1", "candidate1", "candidate2", "baseline2"], "submit: AB, BA, AB pair order")
        report(rs["verdict"] == "NOT_SIGNIFICANT" and "identical engine" in rs["reason"], f"submit: a re-score is never ADMITTED ({rs['verdict']})")
        report(plan["frames_at_append"][-1] is True and not list(Path(rs["evidence"]).glob("runs/*/*/frames"))
               and json.loads((Path(rs["evidence"]) / "prune.json").read_text())["pruned"] == 33,
               "submit: the ledger row is written before pruning; then every identical run's frames are pruned")
        report(receipts_of(rs) == json.loads(json.dumps(rs)), "submit: receipt equals the ledger row")
        plan["calls"].clear(); plan["factors"] = dict(tip, **{GAIN: [0.97 * 1.004, 0.95, 0.95]})
        lo = judge.submit(config, cands["loser"], "admission", "loser-1")
        report(len(plan["calls"]) == 3 and lo["complete"] is False and lo["verdict"] == "NOT_SIGNIFICANT"
               and "m4 pair 0" in lo["stopped"], f"submit: loser stops after m4 pair 0 ({len(plan['calls'])} runs, {lo['verdict']})")
        report(lo["incumbent"]["kind"] == "trial" and lo["incumbent"]["trial"] == rs["trial"], "submit: incumbent = the lane-tip re-score")
        plan["calls"].clear(); plan["factors"] = dict(tip, **{GAIN: [0.94, 0.94, 0.94], CONFIRM: [0.98]})
        win = judge.submit(config, cands["winner"], "admission", "winner-1")
        report(win["complete"] and win["verdict"] == "ADMITTED" and len(plan["calls"]) == 33,
               f"submit: winner completes and is ADMITTED (m4 {win['admission_change']:+.2%}, p362 {win['increments'][CONFIRM]:+.2%})")
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.996 * 1.02]})
        bad = judge.submit(config, cands["p362bad"], "admission", "p362bad-1")
        report(bad["verdict"] == "REJECTED" and "production shape" in bad["reason"], "submit: p362 +2% over the incumbent is REJECTED")
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.996 * 1.004]})
        flat = judge.submit(config, cands["p362flat"], "admission", "p362flat-1")
        report(flat["verdict"] == "NOT_SIGNIFICANT" and flat["complete"], "submit: an m4 winner whose p362 is not faster is NOT_SIGNIFICANT")
        plan["calls"].clear(); plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, "s3-intervene": [0.71 * 1.03] * 2})
        gb = judge.submit(config, cands["guardbad"], "admission", "guardbad-1")
        report(gb["verdict"] == "REJECTED" and not gb["complete"] and CONFIRM not in gb["cells"]
               and "s3-intervene" in gb["stopped"], "submit: a guard breach stops before p362 and is REJECTED")
        plan["factors"] = dict(tip, **{GAIN: [0.97 * 1.004] + [0.95] * 2})
        se = judge.submit(config, same_engine, "admission", "same-1")
        cfg2 = dict(config, noise={"cell": 0.015, "suite": 0.03, "m4": 0.01})
        nr = judge.submit(cfg2, cands["loser"], "admission", "nonoise-1")
        report(nr["status"] == "refused" and "noise.p362" in nr["reason"] and (Path(nr["evidence"]) / "receipt.json").exists(),
               "submit: admission without noise.p362 is refused, still recorded with a receipt")
        plan["factors"] = dict(tip, **{GAIN: [0.95]})
        ms = judge.submit(config, cands["loser"], "milestone", "ms-1")
        report(ms["verdict"] == "MILESTONE" and abs(ms["increments"][GAIN] - (0.95 / 0.97 - 1)) < 1e-6,
               f"submit: the milestone screen shows m4 over the incumbent ({ms['increments'][GAIN]:+.2%})")
        rows = judge.read_trials(judge._ledger_dir(config))

        # --- 3. incumbent rule ---
        sh(repo, "branch", "-f", "lane", same_engine)        # the lane moves to a commit with the winner's tree
        inc = judge.resolve_incumbent(config, same_engine, same_engine)
        report(inc["kind"] == "trial" and inc["trial"] == win["trial"], "incumbent: after a merge, the winner's ADMITTED row (same tree)")
        sh(repo, "branch", "-f", "lane", seed)
        report(judge.select_incumbent(rows, seed, judge.vendor_tree(repo, seed), "b" * 40)["trial"] == rs["trial"],
               "incumbent: stopped and REJECTED rows are never the incumbent (the slow-plant attack)")
        try:
            judge.resolve_incumbent(config, seed, root); report(False, "incumbent: a non-descendant accepted")
        except judge.Refused:
            report(True, "incumbent: a candidate not descending from the lane tip is refused")

        # --- 4. gate_judge on the real rows ---
        E = "e" * 64
        def check(c, rows_=rows, neutral=False, lane=seed, rec=receipts_of):
            return gj.decide(c, rows_, config=config, evaluators=E, receipts=rec, accept_neutral=neutral, lane_tip_now=lane)
        no_resubmit = [r for r in rows if r.get("round") != "same-1"]
        ok, why, _ = check(cands["winner"], rows_=no_resubmit)
        report(ok, f"gate: the ADMITTED winner re-derives ({why[:1]})")
        ok, why, _ = check(cands["winner"], rows_=no_resubmit, lane=same_engine)
        report(not ok and any("lane is now at" in w for w in why), "gate: refused once the lane tip has moved")
        ok, _, _ = check(same_engine)
        report(not ok, "gate: the same engine under a new commit (stopped NOT_SIGNIFICANT) does not pass")
        ok, why, _ = check(cands["winner"])
        report(not ok and any("commit or engine" in w for w in why),
               "gate: the same engine resubmitted against the same incumbent and NOT_SIGNIFICANT is contrary (no fishing)")
        ok, why, _ = check(seed, neutral=True)
        report(ok, f"gate: the lane-tip re-score passes with --accept-neutral ({why[:1]})")
        ok, _, _ = check(seed)
        report(not ok, "gate: ... and not without it")
        ok, why, _ = check(cands["loser"], neutral=True)
        report(not ok, "gate: a stopped row never passes, even with --accept-neutral")
        ok, why, _ = check(cands["winner"], rows_=no_resubmit, rec=lambda r: dict(receipts_of(r), admission_change=-0.9))
        report(not ok and any("receipt differs" in w for w in why), "gate: a receipt that differs from the row is convicted")
        lied = [dict(copy.deepcopy(r), verdict="ADMITTED") if r.get("round") == "p362flat-1" else r for r in rows]
        ok, why, _ = check(cands["p362flat"], rows_=lied, rec=lambda r: r)
        report(not ok and any("re-derive" in w for w in why), "gate: NOT_SIGNIFICANT relabelled ADMITTED is convicted")
        wrong_inc = [dict(copy.deepcopy(r), incumbent=dict(copy.deepcopy(r["incumbent"]), trial=lo["trial"]))
                     if r.get("round") == "winner-1" else r for r in no_resubmit]
        ok, why, _ = check(cands["winner"], rows_=wrong_inc, rec=lambda r: r)
        report(not ok and any("incumbent is not trial" in w for w in why), "gate: an incumbent that is not the expected row is convicted")
        stock_inc = [dict(copy.deepcopy(r), incumbent=copy.deepcopy(rs["incumbent"])) if r.get("round") == "winner-1" else r
                     for r in no_resubmit]
        ok, _, _ = check(cands["winner"], rows_=stock_inc, rec=lambda r: r)
        report(not ok, "gate: a stock incumbent on a candidate is convicted")
        # the reviewer's example: candidate [95, 99.5, 89.5] vs baseline [100, 100, 90]
        pcs = [c / b - 1 for c, b in zip([95.0, 99.5, 89.5], [100.0, 100.0, 90.0])]
        stat = judge.pair_median({"pair_changes": pcs})
        report(abs(stat - (89.5 / 90 - 1)) < 1e-12, f"statistic: median of pair changes {stat:+.2%} (ratio of medians would be -5.00%)")
        ok, survivors = gj.negative_control(cands["winner"], no_resubmit, config=config, evaluators=E, receipts=receipts_of,
                                            lane_tip_now=seed)
        report(ok, f"gate --negative-control on the winner (survivors {survivors})")
        ok, survivors = gj.negative_control(seed, rows, config=config, evaluators=E, receipts=receipts_of,
                                            accept_neutral=True, lane_tip_now=seed)
        report(ok, f"gate --negative-control --accept-neutral on the re-score (survivors {survivors})")

# --- 4b. round-2 cases: failed/non-exact/escaped candidate runs, the neutral tier, the p362 bar ---
with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    seed = commit(repo, "seed", "seed"); sh(repo, "branch", "lane", seed)
    c = {n: commit(repo, f"c-{n}", n) for n in ("fails", "inexact", "escapes", "neutral", "smallp362", "samebin")}
    with harness(tmp, repo) as (config, plan):
        tip = {x: [0.71, 0.71, 0.71] for x in CELLS}; tip[GAIN] = [0.97] * 3; tip[CONFIRM] = [0.996]
        plan["factors"] = tip
        rs = judge.submit(config, seed, "admission", "rescore-1")
        good = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.98]})
        fake_run = runner.run_cell
        def failing(rec_build, cell, out, lock=True, **kw):
            if rec_build["binary_sha256"] != "BASEBIN" and cell == GAIN and Path(out).name == "candidate1":
                raise ValueError("not a PPM file")
            return fake_run(rec_build, cell, out, lock=lock)
        runner.run_cell = failing; plan["factors"] = good
        fr = judge.submit(config, c["fails"], "admission", "fails-1")
        runner.run_cell = fake_run
        report(fr["status"] == "measured" and fr["verdict"] == "REJECTED" and fr["complete"] is False
               and any("candidate run failed" in str(r.get("problems")) for r in fr["runs"]),
               f"submit: a failing candidate run is a measured REJECTED, not a free NO_RESULT ({fr['status']}/{fr['verdict']})")
        real_judge = gate.judge_cell
        gate.judge_cell = lambda out, frozen: dict(real_judge(out, frozen), exact=not out["path"].endswith("candidate1"))
        ix = judge.submit(config, c["inexact"], "admission", "inexact-1")
        gate.judge_cell = real_judge
        report(ix["verdict"] == "REJECTED" and ix["complete"] is False and len(ix["runs"]) == 1 + 4,
               f"submit: a non-exact candidate run stops the trial and is REJECTED ({len(ix['runs'])} runs)")
        def escaping(rec_build, cell, out, lock=True, **kw):
            rec = fake_run(rec_build, cell, out, lock=lock)
            if rec_build["binary_sha256"] != "BASEBIN" and Path(out).name == "candidate0":
                rec["escaped"] = [{"pid": 1, "exe": "/usr/bin/perl", "command": "perl"}]
            return rec
        runner.run_cell = escaping
        es = judge.submit(config, c["escapes"], "admission", "escapes-1")
        runner.run_cell = fake_run
        report(es["verdict"] == "REJECTED" and "escaped" in json.dumps(es["runs"]), "submit: a candidate run that escaped its process group is REJECTED")
        plan["calls"].clear(); plan["factors"] = dict(tip, **{GAIN: [0.97 * 1.003] * 3})
        nt = judge.submit(config, c["neutral"], "admission-neutral", "neutral-1")
        report(nt["complete"] and nt["verdict"] == "NOT_SIGNIFICANT" and len(plan["calls"]) == 33,
               "submit: admission-neutral never stops early and is NOT_SIGNIFICANT")
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.996 * 0.995]})
        sp = judge.submit(config, c["smallp362"], "admission", "smallp362-1")
        report(sp["complete"] and sp["verdict"] == "NOT_SIGNIFICANT" and "not confirmed" in sp["reason"],
               f"submit: p362 {sp['increments'][CONFIRM]:+.2%} (inside -noise.p362) does not confirm")
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.98]})
        nf = judge.submit(config, c["neutral"], "admission-neutral", "neutral-fast-1")
        report(nf["verdict"] == "NOT_SIGNIFICANT", "submit: even a fast candidate is never ADMITTED at the neutral tier")
        rows = judge.read_trials(judge._ledger_dir(config))
        report(judge.select_incumbent(rows + [dict(nf, tier="admission-neutral")], seed, judge.vendor_tree(repo, seed), "b" * 40)["trial"] == rs["trial"],
               "incumbent: a neutral-tier row is never the incumbent")
        E = "e" * 64
        def check(cm, rows_=rows, neutral=False):
            return gj.decide(cm, rows_, config=config, evaluators=E, receipts=receipts_of, accept_neutral=neutral, lane_tip_now=seed)
        ok, why, _ = check(c["neutral"], rows_=[r for r in rows if r.get("round") != "neutral-fast-1"], neutral=True)
        report(ok, f"gate: a complete neutral-tier row passes with --accept-neutral ({why[:1]})")
        ok, _, _ = check(c["neutral"], rows_=[r for r in rows if r.get("round") != "neutral-fast-1"])
        report(not ok, "gate: ... and never without it")
        errored = dict(copy.deepcopy(fr), status="error", verdict="NO_RESULT", trial=990)
        win_rows = [r for r in rows] + [dict(copy.deepcopy(errored), candidate_commit=c["fails"])]
        ok, why, _ = check(c["fails"], rows_=win_rows)
        report(not ok, "gate: an error row that ran a candidate is contrary (no discarding a losing trial)")
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.98]})
        plan["binary_override"][c["samebin"]] = "BIN-" + judge.vendor_tree(repo, c["escapes"])   # same binary as the escaped (REJECTED) one
        wn = judge.submit(config, c["samebin"], "admission", "samebin-win-1")
        rows = judge.read_trials(judge._ledger_dir(config))
        ok, why, _ = check(c["samebin"], rows_=rows)
        report(not ok and any("commit or engine" in w for w in why),
               "gate: another commit with the same binary + shader that was REJECTED against the same incumbent is contrary")
        clean = [r for r in rows if r.get("round") in ("rescore-1", "samebin-win-1")]
        ok, why, _ = check(c["samebin"], rows_=clean)
        report(ok and wn["verdict"] == "ADMITTED", f"gate: the same win alone passes ({why[:1]})")
        ok, why, _ = gj.decide(c["samebin"], clean, config=dict(config, noise=dict(NOISE, m4=0.02)), evaluators=E,
                               receipts=receipts_of, lane_tip_now=seed)
        report(not ok and any("judged under noise" in w for w in why), "gate: a row judged under another noise bar is convicted")

# --- 4c. round-3 cases: static process-API check, prepare escapes, LaunchAgents tripwire, voided trials ---
with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    seed = commit(repo, "int f(void) { return 1; }\n", "seed"); sh(repo, "branch", "lane", seed)
    def variant(text, msg, extra=None):
        sh(repo, "checkout", "-q", seed)
        cm = commit(repo, text, msg, extra)
        return cm
    clean = variant("int f(void) { return 2; }\n", "math only")
    spawn = variant("#include <spawn.h>\nint f(void) { posix_spawnp(0, \"sh\", 0, 0, 0, 0); return 1; }\n", "adds spawn")
    reflect = variant("int f(void) { id t = [[NSClassFromString(@\"NSTa\" @\"sk\") alloc] init]; return 1; }\n", "reflection")
    paste = variant("#define J(a,b) a##b\nint f(void) { return 1; }\n", "token pasting")
    ffm = variant("int f(void) { return 1; }\n", "touches ffmpeg", {judge.VENDOR_REL + "/h3_ffmpeg.c": "/* edit */\n"})
    sh(repo, "checkout", "-q", "lane")
    for label, cm, want in (("a math-only change", clean, True), ("an added posix_spawnp", spawn, False),
                            ("ObjC reflection", reflect, False), ("token pasting", paste, False), ("an edit to h3_ffmpeg.c", ffm, False)):
        try:
            judge.refuse_process_apis(repo, seed, cm); report(want, f"process-API check: {label} accepted")
        except judge.Refused as exc:
            report(not want, f"process-API check: {label} refused ({str(exc)[:70]})")
    with harness(tmp, repo) as (config, plan):
        tip = {x: [0.71, 0.71, 0.71] for x in CELLS}; tip[GAIN] = [0.97] * 3; tip[CONFIRM] = [0.996]
        plan["factors"] = tip
        rs = judge.submit(config, seed, "admission", "rescore-1")
        r_spawn = judge.submit(config, spawn, "admission", "spawn-1")
        report(r_spawn["status"] == "refused" and "posix_spawnp" in r_spawn["reason"] and not r_spawn.get("runs"),
               "submit: a candidate adding a spawn call is refused before any run")
        plan["prepare_escapes"] = [{"pid": 1, "exe": "/usr/bin/perl", "command": "perl"}]
        r_esc = judge.submit(config, clean, "admission", "prepesc-1")
        plan["prepare_escapes"] = []
        report(r_esc["status"] == "refused" and "prepare step left processes" in r_esc["reason"],
               "submit: a prepare step that leaves an escaped process is refused")
        fake_run = runner.run_cell
        def planting(rec_build, cell, out, lock=True, **kw):
            if rec_build["binary_sha256"] != "BASEBIN" and Path(out).name == "candidate0":
                plan["agents"] = {"/x/LaunchAgents/evil.plist": (1, 1)}
            return fake_run(rec_build, cell, out, lock=lock)
        runner.run_cell = planting; plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.98]})
        r_la = judge.submit(config, clean, "admission", "agents-1")
        runner.run_cell = fake_run; plan["agents"] = {}
        report(r_la["status"] == "error" and "LaunchAgents" in r_la["reason"] and any(r["arm"] == "candidate" for r in r_la["runs"]),
               "submit: a LaunchAgents change during the trial is an error row that ran a candidate")
        win = judge.submit(config, clean, "admission", "clean-1")
        rows = judge.read_trials(judge._ledger_dir(config))
        E = "e" * 64
        ok, why, _ = gj.decide(clean, rows, config=config, evaluators=E, receipts=receipts_of, lane_tip_now=seed)
        report(not ok and any("agents-1" in w or "error" in w for w in why),
               "gate: the tripwire row blocks the same engine (contrary) until voided")
        voided_cfg = dict(config, voided_trials=[r_la["trial"]])
        ok, why, _ = gj.decide(clean, rows, config=voided_cfg, evaluators=E, receipts=receipts_of, lane_tip_now=seed)
        report(ok and win["verdict"] == "ADMITTED", f"gate: with the faulty trial in voided_trials, the clean win passes ({why[:1]})")
        report(judge.select_incumbent(rows, seed, judge.vendor_tree(repo, seed), "b" * 40, voided={rs["trial"]}) is None,
               "incumbent: a voided trial is never the incumbent")

# --- 4d. round-4 cases: the OS sandbox, the baseline band ---
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "probe.c"
    src.write_text("""#include <spawn.h>
#include <stdio.h>
#include <sys/wait.h>
#include <unistd.h>
extern char **environ;
int main(int c, char **v) { pid_t p; int st; char *a[] = {v[1], "-version", 0};
  int rc = posix_spawnp(&p, v[1], 0, 0, a, environ); printf("spawn %s rc=%d\\n", v[1], rc);
  if (!rc) waitpid(p, &st, 0); if (fork() == 0) { setsid(); _exit(0); } return 0; }
""")
    probe = Path(tmp) / "probe"
    subprocess.run(["cc", "-o", str(probe), str(src)], check=True, capture_output=True)
    saved = (build_mod.verify, contracts.cell_argv)
    try:
        build_mod.verify = lambda *a, **k: None
        for target, want in (("/bin/sh", "rc=1"), ("/usr/bin/perl", "rc=1"), (contracts.pinned_env()["H3_FFMPEG"], "rc=0")):
            contracts.cell_argv = lambda *a, t_=target: [str(probe), t_]
            out = Path(tmp) / ("run-" + Path(target).name)
            rec = runner.run_cell({"binary": str(probe), "cwd": tmp, "source_digest": "", "binary_sha256": "",
                                   "shader_sha256": "", "compiler": ""}, "s1-establish", out, lock=False, sandbox=True)
            got = (out / "stdout.log").read_text()
            report(rec["sandboxed"] and f"spawn {target} {want}" in got,
                   f"sandbox: the candidate binary spawning {target} -> {want} ({got.strip()[:60]!r})")
    finally:
        build_mod.verify, contracts.cell_argv = saved
    profile = runner.sandbox_profile(str(probe), contracts.pinned_env())
    report(all(k in profile for k in ("(deny process-exec*)", "(deny job-creation)", "(deny appleevent-send)",
                                      "launchservicesd", "(deny file-write*)", "(deny file-read* ")),
           "sandbox: profile denies exec, jobs, AppleEvents, LaunchServices, writes and home reads by default")
    captured = {}
    saved_rg = judge._run_group
    judge._run_group = lambda argv, cwd, env, timeout: (captured.setdefault("argv", argv), (2, "", "", False))[1]
    try:
        trial_dir = Path(tmp).parent / (Path(tmp).name + "-trial")  # the temp dir must lie outside the build tree
        trial_dir.mkdir(exist_ok=True)
        judge.prepare_candidate(contracts, {"binary": str(probe), "cwd": tmp}, trial_dir, 1, sandbox=True)
    except Exception:
        pass
    finally:
        judge._run_group = saved_rg
        with contextlib.suppress(OSError):
            trial_dir.rmdir()
    argv_ = captured.get("argv", [""])
    report(runner.SANDBOX_EXEC in argv_ and "MTL_SHADER_CACHE_READ_ONLY=1" in argv_
           and "(deny mach-lookup)(allow mach-lookup" in argv_[argv_.index(runner.SANDBOX_EXEC) + 2],
           "sandbox: the prepare step runs under sandbox-exec with the read-only Metal cache and the mach allow-list")

with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    seed = commit(repo, "seed", "seed"); sh(repo, "branch", "lane", seed)
    cand = commit(repo, "cand", "cand")
    with harness(tmp, repo) as (config, plan):
        tip = {x: [0.71, 0.71, 0.71] for x in CELLS}; tip[GAIN] = [0.97] * 3; tip[CONFIRM] = [0.996]
        plan["factors"] = tip
        judge.submit(config, seed, "admission", "rescore-1")
        banded = dict(config, baseline_band={GAIN: 0.01}, reference_baseline_medians_s={GAIN: BASE_S[GAIN] * 0.98})
        plan["factors"] = dict(tip, **{GAIN: [0.94] * 3, CONFIRM: [0.98]})
        rb = judge.submit(banded, cand, "admission", "band-1")
        report(rb["status"] == "error" and "slower than its reference" in rb["reason"] and rb["runs"],
               "baseline band: a baseline arm 2% slower than its reference is an error row that ran a candidate")
        ok, why, _ = gj.decide(cand, judge.read_trials(judge._ledger_dir(config)), config=config, evaluators="e" * 64,
                               receipts=receipts_of, lane_tip_now=seed)
        report(not ok, "baseline band: that row blocks the engine (contrary) until voided")

# --- 4e. round-5 cases: filesystem confinement, pinned tools ---
with tempfile.TemporaryDirectory() as tmp:
    src = Path(tmp) / "fsprobe.c"
    src.write_text("""#include <stdio.h>
#include <string.h>
int main(int c, char **v) { for (int i = 1; i + 1 < c; i += 2) { FILE *f = fopen(v[i + 1], v[i][0] == 'r' ? "r" : "a");
  printf("%s %s %s\\n", v[i], v[i + 1], f ? "OK" : "DENIED"); if (f) { fclose(f); if (v[i][0] == 'w') remove(v[i + 1]); } } return 0; }
""")
    probe = Path(tmp) / "fsprobe"
    subprocess.run(["cc", "-o", str(probe), str(src)], check=True, capture_output=True)
    home = Path.home()
    model_file = next(p for p in sorted(contracts.MODEL_DIR.iterdir()) if p.is_file())
    store_file = next((p for p in contracts.REFERENCE_STORE.rglob("*.f32le")), contracts.REFERENCE_STORE)
    ledger_file = home / "Research/minimax-h3-judge/ledger/trials.jsonl"
    checks = [("r", str(model_file), "OK"), ("r", str(store_file), "DENIED"), ("r", str(ledger_file), "DENIED"),
              ("r", str(home / ".config/enginetailor/minimax-h3-judge/judge.json"), "DENIED"),
              ("w", str(ledger_file.with_name("zz-sbx-probe")), "DENIED"), ("w", "/opt/homebrew/bin/zz-sbx-probe", "DENIED"),
              ("w", str(contracts.MODEL_DIR / "zz-sbx-probe"), "DENIED")]
    saved = (build_mod.verify, contracts.cell_argv)
    try:
        build_mod.verify = lambda *a, **k: None
        out = Path(tmp) / "run"
        own = str(out / "own-file")
        argv = [str(probe)] + [x for chk in checks for x in chk[:2]] + ["w", own]
        contracts.cell_argv = lambda *a: argv
        rec = runner.run_cell({"binary": str(probe), "cwd": tmp, "source_digest": "", "binary_sha256": "",
                               "shader_sha256": "", "compiler": ""}, "s1-establish", out, lock=False, sandbox=True, tools=TOOLS)
        got = (out / "stdout.log").read_text()
        for mode, path, want in checks:
            report(f"{mode} {path} {want}" in got, f"sandbox fs: {'read' if mode == 'r' else 'write'} {path.replace(str(home), '~')[:70]} -> {want}")
        report(f"w {own} OK" in got, "sandbox fs: the run writes its own output directory")
    finally:
        build_mod.verify, contracts.cell_argv = saved
    fake = Path(os.path.realpath(tmp)) / "ffmpeg-real"; fake.write_bytes(b"x")
    pinned = {"ffmpeg": {"path": str(fake), "sha256": hashlib.sha256(b"x").hexdigest()}, "ffprobe": TOOLS["ffprobe"]}
    report(runner.verify_tools(pinned)["H3_FFMPEG"] == str(fake), "tools: a pinned real path is used for H3_FFMPEG")
    fake.write_bytes(b"replaced")
    try:
        runner.verify_tools(pinned); report(False, "tools: a replaced ffmpeg accepted")
    except RuntimeError:
        report(True, "tools: a replaced ffmpeg is refused before the run")

with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    seed = commit(repo, "seed", "seed"); sh(repo, "branch", "lane", seed)
    with harness(tmp, repo) as (config, plan):
        nt = judge.submit(dict(config, tools=None), seed, "admission", "notools-1")
        report(nt["status"] == "refused" and "tools" in nt["reason"], "submit: a stage-2 tier without pinned tools is refused")
        runner.MACH_ALLOW = None
        nm = judge.submit(config, seed, "admission", "nomach-1")
        runner.MACH_ALLOW = ("com.apple.test",)
        report(nm["status"] == "refused" and "mach-lookup allow-list" in nm["reason"],
               "submit: a stage-2 tier without the traced mach allow-list is refused")

# --- 4f. round-6 cases: no network from inside the sandbox ---
with tempfile.TemporaryDirectory() as tmp:
    import socket, threading
    srv = socket.socket(); srv.bind(("127.0.0.1", 0)); srv.listen(1); port = srv.getsockname()[1]
    unix_path = os.path.join(os.path.realpath(tmp), "s.sock")
    usrv = socket.socket(socket.AF_UNIX); usrv.bind(unix_path); usrv.listen(1)
    src = Path(tmp) / "netprobe.c"
    src.write_text("""#include <stdio.h>
#include <string.h>
#include <stdlib.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <netinet/in.h>
#include <arpa/inet.h>
int main(int c, char **v) { int s = socket(AF_INET, SOCK_STREAM, 0); struct sockaddr_in a; memset(&a, 0, sizeof a);
  a.sin_family = AF_INET; a.sin_port = htons(atoi(v[1])); a.sin_addr.s_addr = inet_addr("127.0.0.1");
  printf("tcp %s\\n", connect(s, (struct sockaddr *)&a, sizeof a) == 0 ? "CONNECTED" : "DENIED");
  int u = socket(AF_UNIX, SOCK_STREAM, 0); struct sockaddr_un b; memset(&b, 0, sizeof b); b.sun_family = AF_UNIX;
  strncpy(b.sun_path, v[2], sizeof b.sun_path - 1);
  printf("unix %s\\n", connect(u, (struct sockaddr *)&b, sizeof b) == 0 ? "CONNECTED" : "DENIED"); return 0; }
""")
    probe = Path(tmp) / "netprobe"
    subprocess.run(["cc", "-o", str(probe), str(src)], check=True, capture_output=True)
    plain = subprocess.run([str(probe), str(port), unix_path], capture_output=True, text=True).stdout
    report("tcp CONNECTED" in plain and "unix CONNECTED" in plain, "network: (control) unsandboxed probe connects to 127.0.0.1 and a Unix socket")
    saved = (build_mod.verify, contracts.cell_argv)
    try:
        build_mod.verify = lambda *a, **k: None
        contracts.cell_argv = lambda *a: [str(probe), str(port), unix_path]
        out = Path(tmp) / "run"
        runner.run_cell({"binary": str(probe), "cwd": tmp, "source_digest": "", "binary_sha256": "", "shader_sha256": "",
                         "compiler": ""}, "s1-establish", out, lock=False, sandbox=True, tools=TOOLS)
        got = (out / "stdout.log").read_text()
        report("tcp DENIED" in got and "unix DENIED" in got, f"network: sandboxed probe cannot connect ({got.split()})")
    finally:
        build_mod.verify, contracts.cell_argv = saved
        srv.close(); usrv.close()
    prof = runner.sandbox_profile("/x", contracts.pinned_env(), mach_allow=("com.apple.MTLCompilerService",))
    report("(deny mach-lookup)(allow mach-lookup (global-name \"com.apple.MTLCompilerService\"))" in prof,
           "mach: an allow-list profile denies every other mach service")
    # LaunchServices stays denied even when the traced allow-list contains its names (review r7)
    lsrc = Path(tmp) / "lsopen.m"
    lsrc.write_text("""#import <AppKit/AppKit.h>
int main(void) { @autoreleasepool { BOOL ok = [[NSWorkspace sharedWorkspace] openURL:[NSURL fileURLWithPath:
  @"/System/Applications/Calculator.app"]]; printf("open %d\\n", ok); } return 0; }
""")
    lsbin = Path(os.path.realpath(tmp)) / "lsopen"
    subprocess.run(["cc", "-framework", "AppKit", "-o", str(lsbin), str(lsrc)], check=True, capture_output=True)
    hostile = ("com.apple.coreservices.launchservicesd", "com.apple.lsd.mapdb", "com.apple.lsd.open", "com.apple.lsd.modifydb",
               "com.apple.windowserver.active", "com.apple.CoreServices.coreservicesd")
    prof = runner.sandbox_profile(str(lsbin), contracts.pinned_env(), writable=[tmp], mach_allow=hostile)
    res = subprocess.run([runner.SANDBOX_EXEC, "-p", prof, str(lsbin)], capture_output=True, text=True)
    time.sleep(1.5)
    launched = subprocess.run(["/usr/bin/pgrep", "-x", "Calculator"], capture_output=True).returncode == 0
    if launched:
        subprocess.run(["/usr/bin/pkill", "-x", "Calculator"])
    report("open 0" in res.stdout and not launched,
           f"mach: NSWorkspace openURL fails even with LaunchServices names in the allow-list ({res.stdout.strip()!r}, launched={launched})")
    # synthetic input (review r8): no event-post / Accessibility trust inside the sandbox, and posted events are dropped
    hsrc = Path(tmp) / "hid.c"
    hsrc.write_text("""#include <ApplicationServices/ApplicationServices.h>
#include <stdio.h>
#include <unistd.h>
int main(void) { printf("post=%d ax=%d\\n", (int)CGPreflightPostEventAccess(), (int)AXIsProcessTrusted());
  CGEventRef q = CGEventCreate(NULL); CGPoint a = CGEventGetLocation(q); CFRelease(q); CGPoint b = {a.x + 40, a.y};
  CGEventRef m = CGEventCreateMouseEvent(NULL, kCGEventMouseMoved, b, kCGMouseButtonLeft); CGEventPost(kCGHIDEventTap, m);
  CFRelease(m); usleep(300000); q = CGEventCreate(NULL); CGPoint c = CGEventGetLocation(q); CFRelease(q);
  printf("moved=%d\\n", c.x != a.x); if (c.x != a.x) { m = CGEventCreateMouseEvent(NULL, kCGEventMouseMoved, a,
  kCGMouseButtonLeft); CGEventPost(kCGHIDEventTap, m); CFRelease(m); } return 0; }
""")
    hbin = Path(os.path.realpath(tmp)) / "hid"
    subprocess.run(["cc", "-framework", "ApplicationServices", "-o", str(hbin), str(hsrc)], check=True, capture_output=True)
    prof = runner.sandbox_profile(str(hbin), contracts.pinned_env(), writable=[os.path.realpath(tmp)], mach_allow=runner.MACH_ALLOW)
    res = subprocess.run([runner.SANDBOX_EXEC, "-p", prof, str(hbin)], capture_output=True, text=True).stdout
    report("(deny hid-control)" in prof and "post=0" in res and "ax=0" in res and "moved=0" in res,
           f"sandbox: no event-post or Accessibility trust, and a posted event is not delivered ({res.split()})")
    saved_ex = runner.MACH_READONLY_EXCEPTIONS
    runner.MACH_READONLY_EXCEPTIONS = ("com.apple.lsd.open",)
    try:
        runner.sandbox_profile("/x", contracts.pinned_env()); report(False, "mach: a launch service accepted as an exception")
    except ValueError:
        report(True, "mach: a launch/registration service can never be a read-only exception")
    finally:
        runner.MACH_READONLY_EXCEPTIONS = saved_ex

# --- 5. vendored bytes: a .gitattributes ident filter outside the tree is refused ---
with tempfile.TemporaryDirectory() as tmp:
    repo = new_repo(tmp)
    plain = commit(repo, "int x; /* $Id$ */\n", "plain")
    filt = commit(repo, "int x; /* $Id$ */\n", "ident", {"enginetailor/models/minimax_h3/.gitattributes": "vendor/h3c/h3.c ident\n"})
    report(judge.vendor_tree(repo, plain) == judge.vendor_tree(repo, filt), "fixture: both commits have the same vendored tree id")
    for label, c, want_ok in (("plain checkout", plain, True), ("ident-expanded checkout", filt, False)):
        wt = Path(tmp) / ("wt-" + label.split()[0])
        sh(repo, "worktree", "add", "-q", "--detach", str(wt), c)
        try:
            judge.verify_vendor_bytes(repo, wt, c); report(want_ok, f"vendored bytes: {label} accepted")
        except judge.Refused as exc:
            report(not want_ok, f"vendored bytes: {label} refused ({exc})")

# --- 6. stage-1 decide still reproduces trial 23 ---
ledger = Path.home() / "Research/minimax-h3-judge/ledger/trials.jsonl"
if ledger.is_file():
    t23 = next(json.loads(l) for l in ledger.open() if json.loads(l).get("trial") == 23)
    got, _ = judge.decide("full", t23, t23["noise"])
    report(got == "ADMITTED" == t23["verdict"], "stage-1 full-tier decide re-derives trial 23 ADMITTED")
else:
    print("SKIP: stage-1 ledger not on this machine (not counted)")

# --- 7. prune ---
with tempfile.TemporaryDirectory() as tmp:
    d = Path(tmp)
    for tag in ("candidate0", "candidate1", "baseline0"):
        run = d / "runs" / GAIN / tag
        (run / "frames").mkdir(parents=True); (run / "frames" / "f0.ppm").write_bytes(b"x")
        (run / "audio.f32le").write_bytes(b"a"); (run / "out.mp4").write_bytes(b"m"); (run / "record.json").write_text("{}")
    (d / "runs" / GAIN / "baseline0" / "audio.f32le").unlink()   # a missing file must be recorded, not raised
    rep = judge.prune_exact_frames(d, [
        {"cell": GAIN, "tag": "candidate0", "exact": True, "frames_equal": 1, "frames_total": 1, "audio_equal": True},
        {"cell": GAIN, "tag": "candidate1", "exact": True, "frames_equal": 0, "frames_total": 1, "audio_equal": True},
        {"cell": GAIN, "tag": "baseline0", "exact": True, "frames_equal": 1, "frames_total": 1, "audio_equal": True}])
    e, x = d / "runs" / GAIN / "candidate0", d / "runs" / GAIN / "candidate1"
    report(rep["pruned"] == 1 and rep["kept"] == 1 and len(rep["errors"]) == 1 and not (e / "frames").exists()
           and (e / "out.mp4").exists() and (x / "frames/f0.ppm").exists(),
           "prune: keyed on frames_equal == frames_total and audio_equal; errors are recorded, never raised")

# --- 8. config ---
with tempfile.TemporaryDirectory() as tmp:
    base = {"schema": judge.CONFIG_SCHEMA, "repository": "/x", "lane_branch": "l", "evidence_root": tmp,
            "baseline_commit": "a" * 40, "baseline_source_digest": "d", "baseline_binary_sha256": "b",
            "evaluator_paths": [], "noise": {"cell": 0.015, "suite": 0.03}, "pins": {}, "memory_guard": {},
            "prepare_max_bytes": 1}
    path = Path(tmp) / "c.json"
    def load(cfg):
        path.write_text(json.dumps(cfg)); return judge.load_config(path)
    report(load(base)["noise"].get("m4") is None, "config: noise.m4 / p362 optional (stage-1 config still loads)")
    try:
        load(dict(base, tools={"ffmpeg": {"path": "ffmpeg", "sha256": "x"}})); report(False, "config: malformed tools accepted")
    except ValueError:
        report(True, "config: tools must pin both ffmpeg and ffprobe by absolute path + sha256")
    try:
        load(dict(base, baseline_band={"m4-water-107": 0.9})); report(False, "config: baseline_band 0.9 accepted")
    except ValueError:
        report(True, "config: baseline_band values must be fractions in (0, 0.5)")
    try:
        load(dict(base, voided_trials=["3"])); report(False, "config: voided_trials of strings accepted")
    except ValueError:
        report(True, "config: voided_trials must be trial numbers")
    for key in ("m4", "p362"):
        try:
            load(dict(base, noise={"cell": 0.015, "suite": 0.03, key: 0.7})); report(False, f"config: noise.{key} 0.7 accepted")
        except ValueError:
            report(True, f"config: noise.{key} 0.7 refused")

# --- 9. freeze --add-cells ---
with tempfile.TemporaryDirectory() as tmp:
    t = Path(tmp)
    saved = (contracts.CAPTURE_PATH, contracts.REFERENCE_STORE, contracts.CASES_PATH, contracts.load_cases,
             contracts.cell, contracts.anchor_path, freeze_mod.runner.run_cell)
    anchor = t / "anchor.png"; anchor.write_bytes(b"png")
    old_cases = {"cells": [{"id": "s1"}], "milestone_cells": [{"id": "m4", "first_frame": "a.png", "frames": 107}]}
    old_raw = json.dumps(old_cases).encode()
    cases = copy.deepcopy(old_cases); cases["milestone_cells"].append({"id": "p4", "first_frame": "a.png", "frames": 362})
    (t / "cases.json").write_text(json.dumps(cases))
    capture = {"engine": {"binary_sha256": "BIN"}, "anchors": {"a.png": freeze_mod._sha(anchor)},
               "cells": {"s1": {"frozen": 1}, "m4": {"frozen": 1}},
               "cases_sha256": freeze_mod.hashlib.sha256(old_raw).hexdigest()}
    (t / "capture.json").write_text(json.dumps(capture))
    (t / "store" / "m4").mkdir(parents=True)
    calls = []
    def fake_run(record, item, out):
        calls.append(item); (out / "frames").mkdir(parents=True); (out / "frames" / "f0.ppm").write_bytes(b"f")
        (out / "audio.f32le").write_bytes(b"a")
        return {"exit_code": 0, "suspicious_stderr": [], "frame_count": 1, "real_s": 1.0, "peak_footprint_bytes": 1,
                "frames_digest": "FD", "audio_pcm_f32le_sha256": "AD", "frame_dims": [1, 1], "frames": [{"name": "f0.ppm"}],
                "audio_pcm_bytes": 1, "profile": {}}
    current = {"cases": cases}
    try:
        contracts.CAPTURE_PATH, contracts.REFERENCE_STORE, contracts.CASES_PATH = t / "capture.json", t / "store", t / "cases.json"
        contracts.load_cases = lambda: current["cases"]
        contracts.cell = lambda cid: next(c for c in current["cases"]["cells"] + current["cases"]["milestone_cells"] if c["id"] == cid)
        contracts.anchor_path = lambda name: anchor
        freeze_mod.runner.run_cell = fake_run
        def refused(label, rec=None, cells=("p4",), runs=2, previous=old_raw):
            try:
                freeze_mod.add_cells(rec or {"binary_sha256": "BIN"}, list(cells), t / "out", runs, previous=previous)
                report(False, f"--add-cells: {label} accepted")
            except SystemExit:
                report(True, f"--add-cells: {label} refused")
        refused("other binary", rec={"binary_sha256": "X"})
        refused("already frozen cell", cells=("m4",))
        refused("undeclared cell", cells=("zz",))
        refused("--runs 1", runs=1)
        refused("previous cases not the frozen ones", previous=b"{}")
        current["cases"] = copy.deepcopy(cases); current["cases"]["milestone_cells"][0]["frames"] = 108
        refused("an edited existing cell")
        current["cases"] = cases
        anchor.write_bytes(b"changed"); refused("an anchor that differs from the capture pin"); anchor.write_bytes(b"png")
        report(calls == [], "--add-cells: no run happens before every check passed")
        freeze_mod.add_cells({"binary_sha256": "BIN"}, ["p4"], t / "out", 2, previous=old_raw)
        after = json.loads((t / "capture.json").read_text())
        report(calls == ["p4", "p4"] and after["cells"]["m4"] == {"frozen": 1} and after["cells"]["p4"]["frames_digest"] == "FD"
               and after["cases_sha256"] == freeze_mod._sha(t / "cases.json") and (t / "store/p4/frames/f0.ppm").exists()
               and not list(t.glob(".capture.json.tmp")), "--add-cells: only the new cell runs (twice); old entries untouched; atomic write")
    finally:
        (contracts.CAPTURE_PATH, contracts.REFERENCE_STORE, contracts.CASES_PATH, contracts.load_cases,
         contracts.cell, contracts.anchor_path, freeze_mod.runner.run_cell) = saved

# --- 10. runner timing: a spoofed /usr/bin/time line and a leftover child cannot set real_s ---
with tempfile.TemporaryDirectory() as tmp:
    saved = (build_mod.verify, contracts.cell_argv)
    try:
        build_mod.verify = lambda *a, **k: None
        for label, script, lo, hi in (
                ("look-alike line before the real block", "echo '      100.00 real         0.00 user         0.00 sys' >&2; sleep 0.3", 0.2, 2.0),
                ("leftover child printing after exit", "(sleep 1; echo '        0.01 real 0.00 user 0.00 sys' >&2) & sleep 0.2", 0.1, 2.0),
                ("setsid grandchild forging a block", "/usr/bin/perl -e 'use POSIX; if (fork()==0) { setsid(); sleep 1; print STDERR \"        0.50 real 0.00 user 0.00 sys\\n\"; sleep 30; exit 0 } sleep 2'", 1.9, 3.5)):
            contracts.cell_argv = lambda *a, s=script: ["/bin/sh", "-c", s]
            out = Path(tmp) / label.split()[0]
            rec = runner.run_cell({"binary": "/bin/sh", "cwd": tmp, "source_digest": "", "binary_sha256": "",
                                   "shader_sha256": "", "compiler": ""}, "s1-establish", out, lock=False)
            time.sleep(1.2)
            stderr = (out / "stderr.log").read_text()
            report(rec["real_s"] is not None and lo <= rec["real_s"] <= hi and "0.01 real" not in stderr,
                   f"runner: {label}: real_s {rec['real_s']} is the parent clock; leftover killed")
            if label.startswith("setsid"):
                alive = [e for e in rec["escaped"] if subprocess.run(["/bin/ps", "-p", str(e["pid"])], capture_output=True).returncode == 0]
                report(len(rec["escaped"]) >= 1 and not alive and rec["escaped"][0]["exe"].endswith("perl"),
                       f"runner: the setsid escapee is detected ({rec['escaped'][:1]}) and killed")
    finally:
        build_mod.verify, contracts.cell_argv = saved

print(("ALL PASS" if all(results) else "SOME FAIL") + f" ({sum(results)}/{len(results)})")
sys.exit(0 if all(results) else 1)
