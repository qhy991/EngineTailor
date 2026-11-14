"""What the host CAN measure cleanly, computed only from arms/cases that are clean.

All four arms ran the SAME configuration (int8=5632), so they are A/A: any
spread between them is this host's noise, not an effect.  Three of the four
were VOIDed, but the per-case swapout deltas show the dirt is localised, so the
seven cases that stayed at delta=0 in all four arms carry a usable floor.

This is a diagnosis of the host, NOT a criterion.  #306 judges the registered
eight-case aggregate; a seven-case number cannot stand in for it.
"""
import json
from math import exp, log
from pathlib import Path

o = Path('/Users/haiyan-mini/r61-worktree-warn/devlocal/ab68-5632-vs-7168-20261114-235451')
arms = {'clean-0': json.loads((o / 'aa-0.json').read_text())}
for i in (1, 2, 3):
    arms[f'void#{i}'] = json.loads((o / 'voids' / f'aa-1.attempt{i}.json').read_text())

samples = {n: {s['id']: s for s in a['samples']} for n, a in arms.items()}
ids = [s['id'] for s in arms['clean-0']['samples']]

clean_ids = [cid for cid in ids
             if all(samples[n][cid]['timed_swapout_delta'] == 0 for n in arms)]
dirty_ids = [cid for cid in ids if cid not in clean_ids]

print('四条臂里逐例始终 delta=0 的:', len(clean_ids), '例')
for cid in clean_ids:
    print('   ', cid, samples['clean-0'][cid]['tokens'])
print('曾经脏过的:', dirty_ids)
print()


def geo(ids_, arm):
    return exp(sum(log(samples[arm][c]['milliseconds']) for c in ids_) / len(ids_))


print('=== 七例干净子集的 A/A 跨度（同一配置，应为 0） ===')
g = {n: geo(clean_ids, n) for n in arms}
for n, v in g.items():
    print(f'  {n:<9} {v:>9.1f} ms')
lo, hi = min(g.values()), max(g.values())
print(f'  跨度 {lo:.1f} .. {hi:.1f} = {(hi / lo - 1) * 100:.2f}%   <- 本机此刻在干净例上的噪声底')
print()

print('=== 八例（含脏例）的 A/A 跨度 ===')
g8 = {n: arms[n]['geomean_ms'] for n in arms}
lo8, hi8 = min(g8.values()), max(g8.values())
print(f'  跨度 {lo8:.1f} .. {hi8:.1f} = {(hi8 / lo8 - 1) * 100:.2f}%')
print()

print('=== 那个脏例自己 ===')
for cid in dirty_ids:
    ms = [samples[n][cid]['milliseconds'] for n in arms]
    sw = [samples[n][cid]['timed_swapout_delta'] for n in arms]
    print(f'  {cid} (T={samples["clean-0"][cid]["tokens"]}): '
          f'{min(ms):.0f}..{max(ms):.0f} ms = {(max(ms) / min(ms) - 1) * 100:.1f}% 跨度, '
          f'swapout {sw}')
print()
print('对照：owner 的 4x4 网格在同类 band 上的 A/A 地板是 0.37-0.77%。')
