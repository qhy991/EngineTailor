"""CPU tests of the proposed Qwen3-TTS MLX gate's judge (qualify_mlx.judge_stage, decisions): NumPy only, no MLX."""
import numpy as np
import pytest

from enginetailor.models.qwen3_tts import qualify_mlx as q


def stage(oracle, stock, cand):
    return q.judge_stage(q.decisions(q.softmax(oracle), q.softmax(stock), q.softmax(cand)))


def test_identical_candidate_passes():
    rng = np.random.default_rng(0)
    o = rng.normal(size=(50, 16))
    s = o + rng.normal(scale=0.01, size=o.shape)
    r = stage(o, s, s.copy())
    assert r["passed"] and r["changed_vs_stock"] == 0


def test_confident_change_fails_and_near_tie_change_passes():
    rng = np.random.default_rng(2)
    o = np.concatenate([[[3.0, 0.0, 0.0], [0.02, 0.0, -5.0]], rng.normal(size=(98, 3))])   # row 0 confident, row 1 a near tie
    s = o + rng.normal(scale=0.02, size=o.shape)                                          # stock's drift scale
    s[1] = [0.025, 0.0, -5.0]
    flip_tie = s.copy()
    flip_tie[1] = [0.0, 0.03, -5.0]                              # the near tie changes (margin ~0.6 % < 2 x 1.05 D)
    r = stage(o, s, flip_tie)
    assert 1 not in r["confident_changes"] and r["changed_vs_stock"] >= 1
    flip_conf = s.copy()
    flip_conf[0] = [0.0, 3.0, 0.0]
    r = stage(o, s, flip_conf)
    assert 0 in r["confident_changes"] and not r["passed"]


def test_drift_budget_is_relative_to_stock():
    rng = np.random.default_rng(1)
    o = rng.normal(size=(200, 32)) * 3
    s = o + rng.normal(scale=0.02, size=o.shape)
    worse = o + rng.normal(scale=0.05, size=o.shape)            # 2.5x stock's drift, same decisions mostly
    r = stage(o, s, worse)
    assert "mean" in r["drift_over_budget"] and not r["passed"]


def test_talker_mask_matches_the_generator():
    m = q.talker_mask(4, 3072)
    assert m[0, q.EOS] and m[1, q.EOS] and not m[2, q.EOS]       # EOS suppressed in the first two steps only
    assert m[3, 3072 - 1024] and not m[3, 100]


def test_change_toward_the_oracle_is_allowed():
    o = np.array([[1.0, 0.0]])
    s = np.array([[0.0, 1.0]])                                   # stock wrong with margin ~0.46
    c = np.array([[1.0, 0.0]])
    r = stage(o, s, c)
    assert r["changed_toward_oracle"] == 1 and not r["confident_changes"]


# --- R4: distribution and ASR (synthetic codes, frames, audio and transcripts) ------------------------------------------
import json

from enginetailor.models.qwen3_tts.contract import read_suite

CASES = [c["id"] for c in read_suite()["cases"]]
MEAN_FRAMES = dict(zip(CASES, (43, 122, 110, 60, 46, 110, 101, 78)))
UNITS = dict(zip(CASES, (13, 29, 30, 23, 9, 21, 20, 14)))


def code_law(V=q.VOCAB_CODES, seed=7):
    """One Zipf-like code distribution per codebook (a fixed permutation each)."""
    rng = np.random.default_rng(seed)
    base = 1 / np.arange(1, V + 1) ** 1.1
    base /= base.sum()
    return np.stack([base[rng.permutation(V)] for _ in range(q.CODEBOOKS)])


LAW = code_law()


def run(rng, case, law=LAW, frames_scale=1.0, asr_p=0.02, finish="eos", peak=0.3):
    frames = max(5, int(round(rng.normal(MEAN_FRAMES[case], 0.1 * MEAN_FRAMES[case]) * frames_scale)))
    codes = np.stack([rng.choice(q.VOCAB_CODES, size=frames, p=law[k]) for k in range(q.CODEBOOKS)], axis=1).astype(np.int32)
    wav = (rng.uniform(-1, 1, size=frames * 32) * peak).astype(np.float32)
    edits = rng.binomial(UNITS[case], asr_p)
    return {"natural_eos": finish == "eos", "frames": frames, "codes_in_range": True, "finite": bool(np.isfinite(wav).all()),
            "nonzero": True, "unclipped": bool(np.abs(wav).max() < 1.0), "codes": codes, "wav": wav, "finish": finish,
            "valid": finish == "eos" and bool(np.abs(wav).max() < 1.0) and bool(np.isfinite(wav).all()),
            "asr": {"error_rate": edits / UNITS[case], "ref_units": UNITS[case], "edits": int(edits)}}


def runs(rng, seeds, overrides=None, **kw):
    out = {j: {c: run(rng, c, **kw) for c in CASES} for j in seeds}
    for (j, c), changes in (overrides or {}).items():
        out[j][c] = run(rng, c, **{**kw, **changes})
    return out


def write(folder, R):
    """The `collect --seeds` layout: <case>.jNN/{result.json, codes.npy, waveform.npy} and asr.json."""
    rows = {}
    for j, cases in R.items():
        for c, v in cases.items():
            d = folder / f"{c}.j{j:02d}"
            d.mkdir(parents=True)
            (d / "result.json").write_text(json.dumps({"case": c, "seed": 42 + CASES.index(c) + 1000 * j, "seed_index": j,
                                                       "finish_reason": v["finish"], "frames": v["frames"], "tokens": []}))
            np.save(d / "codes.npy", v["codes"])
            np.save(d / "waveform.npy", v["wav"])
            rows[d.name] = {"case": c, **v["asr"]}
    (folder / "asr.json").write_text(json.dumps({"rows": rows}))
    return folder


STOCK = list(q.SEED_SETS["stock"])
CAND = list(q.SEED_SETS["candidate"])


def test_calibration_seeds_are_disjoint_from_the_timing_workload():
    suite = read_suite()["cases"]
    pinned = q.seeded_cases(suite, "pinned")
    assert [c["seed"] for c, _ in pinned] == list(range(42, 50)) and [f for _, f in pinned] == CASES
    sets = {name: q.seeded_cases(suite, name) for name in ("stock", "candidate", "twin")}
    assert [len(v) for v in sets.values()] == [128, 128, 128]
    seeds = {name: {c["seed"] for c, _ in v} for name, v in sets.items()}
    assert not seeds["stock"] & set(range(42, 50)) and not seeds["twin"] & seeds["stock"]
    assert seeds["candidate"] <= seeds["stock"] and len(seeds["stock"]) == 128
    assert len({f for _, f in sets["stock"]}) == 128 and sets["stock"][0][1] == "zh_short.j01"
    assert sets["stock"][8][0]["seed_index"] == 2                  # seed index outer: one suite pass per j


def test_asr_scoring_drops_punctuation_and_case_and_counts_digits():
    assert q.asr_score("你好，请帮我把窗户关上，谢谢。", "你好请帮我把窗户关上谢谢", "Chinese")["error_rate"] == 0
    r = q.asr_score("你好，请帮我把窗户关上，谢谢。", "你好，请帮我把窗关上，谢谢！", "Chinese")
    assert (r["edits"], r["ref_units"]) == (1, 12)
    assert q.asr_score("Hello, could you close the window?", "hello could you close the window", "English")["error_rate"] == 0
    r = q.asr_score("starts at three fifteen", "Starts at 3:15.", "English")
    assert (r["edits"], r["ref_units"]) == (2, 4)                 # spelled-out numbers: same ASR for both arms, never against zero


def test_stock_equivalent_candidate_and_twin_pass(tmp_path):
    rng = np.random.default_rng(11)
    stock = write(tmp_path / "stock", runs(rng, STOCK))
    for name, seeds in (("candidate", CAND), ("twin", list(q.SEED_SETS["twin"]))):
        r = q.distribution_check(stock, write(tmp_path / name, runs(rng, seeds)))
        assert r["passed"], (name, r["failed"])
        assert set(r["codes"]) == {str(k) for k in range(16)} and set(r["frames"]) == set(CASES) == set(r["asr"])


def test_failing_controls(tmp_path):
    rng = np.random.default_rng(12)
    stock = write(tmp_path / "stock", runs(rng, STOCK))
    collapsed = LAW * 0.5
    collapsed[:, 7] += 0.5                                         # half the mass on one code (a buzzing codec)
    controls = {"codes": ({"law": collapsed}, "c codes"), "frames": ({"frames_scale": 1.6}, "b frames"),
                "asr": ({"asr_p": 0.35}, "d asr")}
    for name, (kw, failed) in controls.items():
        r = q.distribution_check(stock, write(tmp_path / name, runs(rng, CAND, **kw)))
        assert not r["passed"] and failed in r["failed"], (name, r.get("failed"))
    eos = q.distribution_check(stock, write(tmp_path / "eos", runs(rng, CAND, {(3, "en_tone"): {"finish": "length"}})))
    assert eos["verdict"].startswith("candidate fails (a)") and eos["invalid_runs"] == ["en_tone.j03"]
    clip = q.distribution_check(stock, write(tmp_path / "clip", runs(rng, CAND, {(1, "zh_short"): {"peak": 1.5}})))
    assert clip["invalid_runs"] == ["zh_short.j01"]


def test_invalid_stock_calibration_stops(tmp_path):
    rng = np.random.default_rng(13)
    bad = write(tmp_path / "stock", runs(rng, STOCK, {(5, "zh_tone"): {"finish": "length"}}))
    r = q.distribution_check(bad, write(tmp_path / "cand", runs(rng, CAND)))
    assert r["verdict"] == "stock calibration invalid: stop" and r["stock_invalid_runs"] == ["zh_tone.j05"]


def test_null_false_failure_and_power_of_the_rule():
    """In memory. A candidate drawn from stock's own law (16 + 16 seeds) failed 3.5 % of 1,200 simulated suites when the
    seed counts were set; 50 fresh suites must stay within that rate's 99th percentile (5). A 5 % uniform noise floor in
    the codec codes, 1.25x frames and a 15 % ASR unit error rate fail."""
    rng = np.random.default_rng(14)
    null = sum(not q.distribution_rule(runs(rng, STOCK), runs(rng, CAND))["passed"] for _ in range(50))
    assert null <= 5, null
    for kw in ({"law": LAW * 0.95 + 0.05 / q.VOCAB_CODES}, {"frames_scale": 1.25}, {"asr_p": 0.15}):
        caught = sum(not q.distribution_rule(runs(rng, STOCK), runs(rng, CAND, **kw))["passed"] for _ in range(5))
        assert caught == 5, (kw, caught)


def test_compile_options_follow_the_engine():
    q.check_options("k944", True, "block")
    q.check_options("promoted", False, "frame")
    for arm, cp, ct in (("stock", True, "frame"), ("promoted", True, "frame"), ("fp32", False, "talker"), ("fp32", True, "none"), ("stock", False, "graph")):
        with pytest.raises(ValueError):
            q.check_options(arm, cp, ct)
