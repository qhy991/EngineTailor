"""Does the short5 fallback escape the host limit?  Measure it, do not assume.

CHECKLIST section 6 offers short5 (the five 0-511 cases) as the memory-safe
subset.  All five stayed swapout-clean in all four arms tonight, so the
question is no longer "can it run" but "can it resolve anything".
"""
import json
from math import exp, log
from pathlib import Path

o = Path('/Users/haiyan-mini/r61-worktree-warn/devlocal/ab68-5632-vs-7168-20261114-235451')
arms = {'clean-0': json.loads((o / 'aa-0.json').read_text())}
for i in (1, 2, 3):
    arms[f'void#{i}'] = json.loads((o / 'voids' / f'aa-1.attempt{i}.json').read_text())
samples = {n: {s['id']: s for s in a['samples']} for n, a in arms.items()}

short5 = [cid for cid, s in samples['clean-0'].items() if s['tokens'] <= 512]
print('short5 =', sorted(short5), f'({len(short5)} 例)')
assert len(short5) == 5


def geo(ids_, arm):
    return exp(sum(log(samples[arm][c]['milliseconds']) for c in ids_) / len(ids_))


g = {n: geo(short5, n) for n in arms}
for n, v in g.items():
    dirty = any(samples[n][c]['timed_swapout_delta'] for c in short5)
    print(f'  {n:<9} {v:>8.1f} ms   swapout {"脏" if dirty else "干净"}')
lo, hi = min(g.values()), max(g.values())
print(f'  A/A 跨度 = {(hi / lo - 1) * 100:.2f}%')
print()
print('对照本轮预期效应（owner 的 4x4 网格，同 band）:')
print('  0-511      +3.31%   该网格自己的 A/A 地板 0.77%')
print('  512-1023   +3.17%   地板 0.37%')
print('  1024-2047 +13.06%   地板 0.48%')
