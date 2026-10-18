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
