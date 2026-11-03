"""CPU checks of the context-tier benchmark's prompt construction, reply parsing, pairing and admission rule."""
import json
import random

import pytest

from enginetailor.models.mlx import bench_context as bc

TIERS = ('1024', '4096', '16384')


def visit(tpot, ttft=500.0):
    return {'tpot': {t: tpot * (1 + i / 10) for i, t in enumerate(TIERS)},
            'ttft': {t: ttft * (1 + i) for i, t in enumerate(TIERS)}}


def block(times, *, contaminated=False, seed=0):
    """A palindromic block; `times` maps arm -> (tpot, ttft) for both of its visits."""
    names = list(times)
    random.Random(seed).shuffle(names)
    order = names + names[::-1]
    return {'order': order, 'calls': [visit(*times[n]) for n in order], 'contaminated': contaminated}


def blocks(n, times, **kw):
    return [block(times, seed=i, **kw) for i in range(n)]


def test_tier_ids_is_exact_and_keeps_the_envelope():
    encode = lambda text: [ord(c) for c in text]
    ids = bc.tier_ids(encode, 'x' * 5000, 1024)
    assert len(ids) == 1024
    assert ids[:len(bc.PREFIX)] == encode(bc.PREFIX)
    assert ids[-len(bc.SUFFIX):] == encode(bc.SUFFIX)
    with pytest.raises(ValueError):
        bc.tier_ids(encode, 'x' * 10, 1024)


def test_committed_suite_matches_its_pin_and_tiers():
    suite, prompts = bc.load_suite()
    assert {len(v) for v in prompts.values()} == set(bc.TIERS)
    assert sorted(prompts) == list(bc.TIERS)
    assert suite['output_tokens'] == bc.OUTPUT_TOKENS == 128
    assert suite['source_commit'] == bc.SOURCE_COMMIT


def test_suite_rejects_a_changed_file(tmp_path):
    raw = bc.SUITE.read_bytes()
    changed = tmp_path / 'tiers.json'
    changed.write_bytes(raw.replace(b'"output_tokens":128', b'"output_tokens":127'))
    with pytest.raises(ValueError, match='differs from the pinned'):
        bc.load_suite(changed)


def test_parse_reply_ignores_library_output():
    assert bc.parse_reply('Fetching 4 files: 100%') is None
    assert bc.parse_reply(bc.REPLY + json.dumps({'ttft_ms': 1.5})) == {'ttft_ms': 1.5}


def test_pair_keeps_palindromic_order_of_two_arms():
    b = block({'baseline': (10, 500), 'candidate': (9, 500), 'mlx': (8, 400), 'twin': (10, 500)})
    paired = bc.pair(b, 'baseline', 'candidate', 'tpot')
    assert paired['order'] in ('ABBA', 'BAAB')
    assert len(paired['calls']) == 4 and set(paired['calls'][0]) == set(TIERS)


def test_mlx_ratio_is_per_tier_candidate_over_mlx():
    ratios = bc.mlx_ratios(blocks(3, {'candidate': (12, 500), 'mlx': (10, 400)}), 'candidate', 'tpot', TIERS)
    assert all(r == pytest.approx(1.2) for r in ratios.values())


def noisy_blocks(n, base, cand, mlx, seed=1):
    """Blocks with independent jitter so the Wilcoxon test sees variation."""
    rng = random.Random(seed)
    out = []
    for i in range(n):
        times = {'baseline': (base * rng.uniform(0.995, 1.005), 500), 'candidate': (cand * rng.uniform(0.995, 1.005), 500),
                 'mlx': (mlx * rng.uniform(0.995, 1.005), 400), 'twin': (base * rng.uniform(0.995, 1.005), 500)}
        b = block(times, seed=i)
        for c, name in zip(b['calls'], b['order']):
            scale = rng.uniform(0.998, 1.002)
            for metric in c:
                c[metric] = {t: v * scale for t, v in c[metric].items()}
        out.append(b)
    return out


def run_judge(bs, *, tokens_ok=True, required=10, footprint=None):
    return bc.judge(bs, TIERS, required_blocks=required, twin=True, stats=bc.rank_stats(),
                    tokens_ok=tokens_ok, footprint=footprint)


def test_admits_a_clear_tpot_gain_that_beats_mlx():
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0))
    assert verdict['admitted'], verdict['reasons']
    assert verdict['tpot']['workload_gain'] > 0.2


def test_rejects_a_gain_that_is_still_slower_than_mlx():
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=11.0, mlx=10.0))
    assert verdict['tpot']['admitted']
    assert not verdict['admitted']
    assert any('slower than MLX' in r for r in verdict['reasons'])


def test_rejects_no_gain_even_when_faster_than_mlx():
    verdict = run_judge(noisy_blocks(10, base=9.0, cand=9.0, mlx=10.0))
    assert not verdict['admitted'] and 'TPOT verdict not admitted' in verdict['reasons']


def test_rejects_a_ttft_regression():
    bs = noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0)
    for b in bs:
        for name, c in zip(b['order'], b['calls']):
            if name == 'candidate':
                c['ttft'] = {t: v * 1.2 for t, v in c['ttft'].items()}
    verdict = run_judge(bs)
    assert not verdict['admitted'] and 'TTFT tier regression' in verdict['reasons']


def test_contaminated_blocks_do_not_count():
    bs = noisy_blocks(12, base=12.0, cand=9.5, mlx=10.0)
    for b in bs[:4]:
        b['contaminated'] = True
    verdict = run_judge(bs)
    assert verdict['valid_blocks'] == 8 and not verdict['admitted']
    assert any('valid blocks' in r for r in verdict['reasons'])


def test_unstable_tokens_reject():
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0), tokens_ok=False)
    assert not verdict['admitted']


def footprint(baseline_gb, candidate_gb, tier='16384'):
    gb = 1 << 30
    return {'baseline': {tier: {'peak_mlx_bytes': int(baseline_gb * gb), 'peak_rss_bytes': 1 << 30}},
            'candidate': {tier: {'peak_mlx_bytes': int(candidate_gb * gb), 'peak_rss_bytes': 1 << 30}}}


def test_a_candidate_within_the_footprint_margin_is_not_charged():
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0),
                        footprint=footprint(3.6, 3.9))
    assert verdict['admitted'], verdict['reasons']


def test_a_candidate_that_inflates_peak_memory_is_rejected_not_voided():
    """The wavefront's defect: 3.59 GB -> 7.84 GB at 16384 paged every block.

    contaminated() is arm-blind, so the paging voided all 14 blocks and the run
    reported environment_unusable. A resource regression the candidate causes
    must be its own rejection reason, visible without a valid-block quorum.
    """
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0),
                        footprint=footprint(3.594, 7.840))
    assert not verdict['admitted']
    assert any('peak memory' in r for r in verdict['reasons']), verdict['reasons']
    assert verdict['footprint']['16384']['ratio'] > 2.0


def test_footprint_rejection_survives_having_no_valid_blocks():
    bs = noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0)
    for b in bs:
        b['contaminated'] = True
    verdict = run_judge(bs, footprint=footprint(3.594, 7.840))
    assert verdict['valid_blocks'] == 0
    assert any('peak memory' in r for r in verdict['reasons']), verdict['reasons']


def test_footprint_is_optional_so_historical_receipts_still_judge():
    verdict = run_judge(noisy_blocks(10, base=12.0, cand=9.5, mlx=10.0), footprint=None)
    assert verdict['admitted'] and 'footprint' not in verdict


def test_resource_stop_on_swap_growth_and_disk():
    start = {'swap_used': 1000.0, 'disk_free': 100 << 30}
    assert bc.resource_stop(start, {'swap_used': 4000.0, 'disk_free': 100 << 30}) is None
    assert 'swap grew' in bc.resource_stop(start, {'swap_used': 5200.0, 'disk_free': 100 << 30})
    assert 'free disk' in bc.resource_stop(start, {'swap_used': 1000.0, 'disk_free': 7 << 30})


class FakeArm:
    def __init__(self, sha='ok'):
        self.calls, self.sha = [], sha

    def request(self, op, tier):
        self.calls.append((op, tier))
        slow = 210.0 if len(self.calls) == 1 else 0.0
        return {'ttft_ms': 500.0 + slow + tier / 100, 'tpot_ms': 10.0, 'tokens_sha256': self.sha}


def test_a_visit_starts_with_an_untimed_smallest_tier_request():
    arm = FakeArm()
    visit, stable = bc.timed_visit(arm, (1024, 4096, 16384), TIERS, {1024: 'ok', 4096: 'ok', 16384: 'ok'})
    assert arm.calls == [('run', 1024), ('run', 1024), ('run', 4096), ('run', 16384)]
    assert visit['ttft']['1024'] == pytest.approx(510.24) and stable


def test_an_unstable_untimed_request_marks_the_visit_unstable():
    _, stable = bc.timed_visit(FakeArm('changed'), (1024, 4096, 16384), TIERS, {1024: 'ok', 4096: 'ok', 16384: 'ok'})
    assert not stable


class SpyArm:
    """An Arm stand-in that records its own liveness in a shared list."""

    def __init__(self, live, name):
        self.live, self.name = live, name
        live.append(name)
        self.ready = {'ready': True, 'memory': {'peak_mlx_bytes': 1}}

    def close(self):
        self.live.remove(self.name)


def residency(live, **kw):
    specs = {'baseline': ('engine', 'scratch', 'fusion'), 'candidate': ('engine', 'root', 'fusion'),
             'mlx': ('mlx', 'root', None)}
    return bc.Residency(specs, factory=lambda name, *a: SpyArm(live, name), **kw)


def test_only_the_arm_being_used_is_resident():
    """Three arms at 7.84/3.43/3.27 GB co-resident exceed a 16 GiB host; one at a time fits."""
    live = []
    r = residency(live)
    r.use('baseline')
    assert live == ['baseline']
    r.use('candidate')
    assert live == ['candidate']
    r.use('mlx')
    assert live == ['mlx']
    r.close()
    assert live == []


def test_twin_reuses_the_resident_baseline_process_without_reloading():
    """twin is an A/A control precisely because it is the same process as baseline."""
    live, loads = [], []
    r = bc.Residency({'baseline': ('engine', 'scratch', 'fusion')},
                     factory=lambda name, *a: (loads.append(name), SpyArm(live, name))[1])
    first = r.use('baseline')
    assert r.use('twin') is first and loads == ['baseline']


def test_priming_reports_every_arm_without_holding_them_together():
    live = []
    r = residency(live)
    ready = r.prime()
    assert set(ready) == {'baseline', 'candidate', 'mlx'} and len(live) <= 1
    r.close()


def test_ancestors_walk_the_real_process_tree_without_ps(monkeypatch):
    import os
    import subprocess
    def refuse(argv, *args, **kwargs):
        raise PermissionError(argv[0])
    monkeypatch.setattr(subprocess, 'run', refuse)
    ancestors = bc._ancestors()
    assert os.getpid() in ancestors and os.getppid() in ancestors
    assert 1 not in ancestors
