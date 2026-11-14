import json
from pathlib import Path

o = Path('/Users/haiyan-mini/r61-worktree-warn/devlocal/ab68-5632-vs-7168-20261114-235451')
rows = {'clean-0': json.loads((o / 'aa-0.json').read_text())}
for i in (1, 2, 3):
    rows[f'void#{i}'] = json.loads((o / 'voids' / f'aa-1.attempt{i}.json').read_text())

first = rows['clean-0']['samples']
hdr = f"{'case':<20}{'T':>6}  " + '  '.join(f'{n:>9}' for n in rows) + '   per-case 跨度'
print(hdr)
print('-' * len(hdr))
for k, s in enumerate(first):
    ms = [r['samples'][k]['milliseconds'] for r in rows.values()]
    spread = (max(ms) / min(ms) - 1) * 100
    line = f"{s['id']:<20}{s['tokens']:>6}  " + '  '.join(f'{v:>9.1f}' for v in ms)
    print(line + f"   {spread:>8.2f}%")
print('-' * len(hdr))
g = [r['geomean_ms'] for r in rows.values()]
print(f"{'geomean':<20}{'':>6}  " + '  '.join(f'{v:>9.1f}' for v in g)
      + f"   {(max(g) / min(g) - 1) * 100:>8.2f}%")
print(f"{'timed swapout':<20}{'':>6}  "
      + '  '.join(f"{r['timing_guard_swapout_growth']:>9}" for r in rows.values()))
print(f"{'peak GiB':<20}{'':>6}  "
      + '  '.join(f"{max(x['peak'] for x in r['samples']) / 2**30:>9.2f}" for r in rows.values()))
print(f"{'load_s':<20}{'':>6}  " + '  '.join(f"{r['load_s']:>9.1f}" for r in rows.values()))

print()
print('四条臂全是 A 配置 (int8=5632)：它们是 A/A 底噪臂，不是 A/B。')
print('同一配置本应读数相同；上面的跨度就是本机此刻的噪声。')

print()
print('=== 逐例 timed_swapout_delta（哪些例子脏） ===')
for k, s in enumerate(first):
    d = [r['samples'][k]['timed_swapout_delta'] for r in rows.values()]
    mark = '  <- 干净' if all(x == 0 for x in d) else ''
    print(f"  {s['id']:<20}{s['tokens']:>6}  " + '  '.join(f'{x:>8}' for x in d) + mark)
