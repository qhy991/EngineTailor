import sys, json, collections, statistics as st
sys.path.insert(0, '/Users/infini-studio/Research/EngineTailor-internal')
from enginetailor.headroom import trace
R = sys.argv[1]; label = sys.argv[2]
d = json.load(open(R + '/driver.json'))
ph = [k for k in d['phases'] if k.endswith('_TRACED')][0]
ncyc = d['phases'][ph]['cycles']
sh = sorted(trace.load_shaders(R + '/metal-shader-profiler-intervals.xml', None))
pf = [r for r in sh if 'flash_banded' in r[2] or 'full_nax' in r[2]]
pend = max(r[1] for r in pf); pstart = min(r[0] for r in pf)
def stage(n):
    if 'multirow_gemv_router16' in n or 'router16' in n or ('multirow_gemv' in n and '_2304_128_' in n): return '1 router gemv'
    if 'route_topk' in n: return '2 route_topk'
    if 'gather_qmv_tile_swiglu' in n: return '3 experts w13+swiglu'
    if 'gather_qmv_tile' in n: return '4 experts w2'
    if 'moe_combine_rows' in n: return '5 combine (rows)'
    if 'moe_combine_sorted' in n: return '5p combine+unsort (prefill)'
    if 'gather_qmm' in n and ('nvfp4' in n or 'mxfp8' in n): return '3p/4p experts gather_qmm (prefill)'
    if 'prefill_moe_swiglu_v4' in n: return '3p swiglu v4 (prefill)'
    if 'moe_swiglu' in n: return '3x moe swiglu (separate)'
    if 'gather_front' in n or 'mbsort' in n or 'sort_' in n: return '0p sort/gather (prefill)'
    if 'steel_gemm_fused_nax_nt_float32' in n and pstart <= 0: return '1p router gemm (prefill)'
    return None
out = {}
for window, rows, norm in (('decode', [r for r in sh if r[0] >= pend], ncyc), ('prefill', [r for r in sh if pstart - 5e8 <= r[0] < pend], 1)):
    agg = collections.defaultdict(float); cnt = collections.defaultdict(int); gaps = collections.defaultdict(list)
    prev_end = None
    for s, e, n in rows:
        g = stage(n)
        if g:
            agg[g] += (e - s) / 1e6; cnt[g] += 1
            if prev_end is not None and 0 <= s - prev_end < 200_000: gaps[g].append((s - prev_end) / 1e3)
        prev_end = e
    tot = sum((e - s) for s, e, n in rows) / 1e6
    out[window] = {'norm': norm, 'total_named_ms': tot / norm,
                   'stages': {g: {'ms': agg[g] / norm, 'dispatches': cnt[g] / norm,
                                  'median_gap_us': (st.median(gaps[g]) if gaps[g] else None)} for g in sorted(agg)}}
print(json.dumps({'capture': label, 'cycles': ncyc, **out}, indent=1))
