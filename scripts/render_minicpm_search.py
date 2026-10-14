"""Render bilingual README figures from the closed MiniCPM experiment archives.

CPU-only documentation tool. It neither runs models nor changes campaign state.
Run with Python, Matplotlib and a supported Chinese font installed. Regeneration
uses durable run archives, without requiring live campaign events or state.
"""
import hashlib
import json
import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / 'docs/assets'
OUT.mkdir(parents=True, exist_ok=True)
os.environ.setdefault('MPLCONFIGDIR', '/tmp/enginetailor-readme-matplotlib')
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib import font_manager

CAMPAIGN = ROOT / 'campaigns/minicpm5-m4-agent-18h'
AUDIT = CAMPAIGN / 'continuation-24h/CURRENT-ACCEPTED-ADMISSION-CHAIN-CPU-AUDIT.json'
audit = json.loads(AUDIT.read_text())

# Human-reviewed labels and dispositions; quantitative admission data is read
# from the independently recomputed immutable source-pair audit below.
accepted = [
    ('local-parity-compile', '有序归一化与旋转位置编码局部编译', 'Local ordered normalization / rotary compilation'),
    ('decoder-block-compile', '显式状态解码块编译', 'Explicit-state decoder-block compilation'),
    ('full-step-compile', '完整单步解码编译', 'Complete decode-step compilation'),
    ('prefill-last-position-head', '预填充仅投影最后位置', 'Last-position vocabulary projection in prefill'),
    ('packed-residual-ownership', '单一缓冲区残差与归一化', 'Packed residual / normalization buffer'),
]
trials = [
    ('prefill-compile', '完整预填充编译', 'Whole-prefill compilation',
     '中文数值一致率 167/171 = 97.66%', 'Chinese agreement 167/171 = 97.66%',
     '低于 98% 门槛，拒绝', 'Below the 98% quality floor', 'quality'),
    ('selected-projection-screen', '选定投影的合并筛选', 'Selected-projection consolidation',
     '仅一个完整四臂组；测量集合不完整', 'Only one complete quartet; set incomplete',
     '未获得有效筛选结论', 'Incomplete screen', 'incomplete'),
    ('one-storage-projection-screen', '单一存储投影筛选', 'Single-storage projection screen',
     '只完成 17/20 个规定测量臂', 'Only 17/20 prescribed arms completed',
     '没有完整比值或区间', 'No complete ratio or interval', 'incomplete'),
    ('mlx-core-version-screen', '仅升级核心计算库', 'Core-library version upgrade',
     '1620.39 → 1637.54 毫秒；非配对诊断', '1620.39 → 1637.54 ms; descriptive diagnostic',
     '未接纳依赖变更', 'No dependency admission', 'screen'),
    ('native-ordered-rmsnorm', '复用原生有序归一化', 'Native ordered RMS normalization',
     '短/长输入比值 1.0200 / 1.0075', 'Short/long ratios 1.0200 / 1.0075',
     '消费者计时筛选未通过', 'Consumer timing filter failed', 'filter'),
    ('one-storage-qkv', '单一存储查询/键/值投影', 'Single-storage query/key/value projections',
     '短/长输入比值 0.9995 / 1.0031', 'Short/long ratios 0.9995 / 1.0031',
     '双输入收益规则未通过', 'Both-input gain rule failed', 'filter'),
    ('attention-live-key-view', '注意力有效键视图', 'Attention live-key views',
     '短/长输入比值 1.0406 / 0.9928', 'Short/long ratios 1.0406 / 0.9928',
     '双输入收益规则未通过', 'Both-input gain rule failed', 'filter'),
    ('rounded-residual-norm', '双输出残差与归一化原型', 'Dual-output residual / normalization prototype',
     '关闭后仍有约 4.50 GB 活跃分配', 'About 4.50 GB active allocation after close',
     '资源释放筛选未通过', 'Resource-release filter failed', 'resource'),
    ('lm-nested-stack-screen', '核心库/依赖/模型库分因素升级', 'Separate core / dependencies / model-library upgrades',
     '相邻版本比值 0.9985 / 0.9972 / 1.0206', 'Adjacent-role ratios 0.9985 / 0.9972 / 1.0206',
     '诊断集，不是接纳测量', 'Diagnostic set, not admission', 'screen'),
    ('prefill-runtime-normalizer', '预填充运行时归一化因子', 'Prefill runtime normalization factor',
     '40 臂比值 1.0049；95% 上界 1.0093', '40-arm ratio 1.0049; 95% upper bound 1.0093',
     '约慢 0.49%，未接纳', 'About 0.49% slower; rejected', 'stability'),
    ('prefill-block-runtime-factor', '预填充块编译与运行时因子', 'Prefill block compilation with runtime factor',
     '40 臂比值 0.9946；95% 上界 1.0054', '40-arm ratio 0.9946; 95% upper bound 1.0054',
     '约快 0.54%，稳定性未过', 'About 0.54% faster; stability failed', 'stability'),
    ('one-storage-current-consumer-screen', '当前消费者单一存储筛选', 'Current-consumer single-storage screen',
     '20 臂比值 0.9984；95% 上界 1.0233', '20-arm ratio 0.9984; 95% upper bound 1.0233',
     '约快 0.16%，未获提名', 'About 0.16% faster; not nominated', 'stability'),
]
diagnostics = [
    ('aa-calibration', '原同源计时校准', 'Initial same-source timing calibration',
     '计时区间校准失败，保留原数据', 'Timing calibration failed; raw data retained'),
    ('aa-balanced-v2', '平衡四臂同源计时校准', 'Balanced-quartet same-source calibration',
     '修订后校准通过；不是优化收益', 'Amended calibration passed; not a source gain'),
    ('native-consumer-profile', '原生消费者剖析', 'Native-consumer profiling',
     '记录真实路径与墙钟；不证明物理带宽', 'Execution and wall-time evidence; no physical bandwidth proof'),
    ('final-profile', '原阶段最终剖析', 'Initial-stage final profiling',
     '完整绝对测量；无源码候选', 'Complete absolute measurement; no source candidate'),
    ('final-qualification', '原阶段源码资格测试', 'Initial-stage source qualification',
     '精确版本数值、负控与完整答案通过', 'Exact-source numerical, control and full-answer checks passed'),
    ('continuation-seed-decode-attribution', '续期种子解码与来源核验', 'Continuation-seed decode / provenance checks',
     '核验迁移种子；不是新优化', 'Migrated seed qualified; not a new optimization'),
    ('kv-and-prefix-diagnostics', '键值状态与前缀复用诊断', 'Key/value state and prefix-reuse diagnostics',
     '两题暖前缀比值 0.8757 / 0.9040；不用于冷请求收益', 'Two warm-prefix ratios 0.8757 / 0.9040; not cold-request gains'),
    ('physical-decode-attribution', '解码物理成本归因', 'Physical decode-cost attribution',
     '时间戳可读，归因测量路线失败', 'Timestamps available; attribution route failed'),
    ('prefill-parity-diagnosis', '预填充数值失败定位', 'Prefill numerical-failure localization',
     '复现旧数值失败并定位；没有新接纳源码', 'Old quality failure reproduced / localized; no source admission'),
    ('cb-direct-interpreter-diagnostic', '直接解释器观测', 'Direct-interpreter observation',
     '观测探针崩溃，物理归因未完成', 'Observer probe crashed; physical attribution incomplete'),
    ('cb-forwarded-device-diagnostic', '转发设备观测', 'Forwarded-device observation',
     '实际负载开始前探针失败', 'Probe failed before the actual device workload'),
    ('cb-consumer-bound-diagnostic', '绑定消费者观测', 'Consumer-bound observation',
     '微型路线通过，完整归因资格未通过', 'Tiny route passed; complete attribution qualification failed'),
    ('continuation-final-qualification', '续期最终源码资格测试', 'Continuation final source qualification',
     '80 条绝对样本和完整质量通过；非收益测量', '80 absolute samples and full quality passed; not a gain draw'),
]

def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()

rows = []
chain = {x['slug']: x for x in audit['admission_chain']}
for slug, zh, en in accepted:
    full = 'minicpm-' + slug
    pairs = chain[full]['complete_separate_pair_audits']
    rows.append(dict(slug=full, group='accepted', label_zh=zh, label_en=en,
                     worker_gain_pct=(1 - pairs['worker']['summary']['geometric_ratio']) * 100,
                     manager_gain_pct=(1 - pairs['manager']['summary']['geometric_ratio']) * 100))
for slug, zh, en, evzh, even, outzh, outen, reason in trials:
    rows.append(dict(slug='minicpm-' + slug, group='not_admitted', label_zh=zh, label_en=en,
                     evidence_zh=evzh, evidence_en=even, outcome_zh=outzh, outcome_en=outen,
                     reason=reason, gain_pct=None))
for slug, zh, en, evzh, even in diagnostics:
    rows.append(dict(slug='minicpm-' + slug, group='diagnostic', label_zh=zh, label_en=en,
                     evidence_zh=evzh, evidence_en=even, gain_pct=None))

# Cover each unique terminal task exactly once. Same-source diagnostic metrics
# are deliberately never converted into a zero-percent optimization gain.
terminal = set()
for contract_path in (ROOT / 'runs').glob('*/.task-contract.json'):
    contract = json.loads(contract_path.read_text())
    if contract.get('lifecycle', {}).get('target_id') != 'minicpm5-2b-m4-bf16-agent-v1':
        continue
    meta = (contract_path.parent / 'META.md').read_text()
    stamp = next(line.split(': ', 1)[1] for line in meta.splitlines() if line.startswith('- archived-at:'))
    if stamp <= '2026-10-06T03:36:10Z':
        terminal.add(contract_path.parent.name)
assert len(rows) == len(terminal) == 30
assert {x['slug'] for x in rows} == terminal
bindings = []
for row in rows:
    f = ROOT / 'runs' / row['slug'] / 'RESULT.md'
    meta = (f.parent / 'META.md').read_text()
    stamp = next(line.split(': ', 1)[1] for line in meta.splitlines() if line.startswith('- archived-at:'))
    row['stage'] = 'initial' if stamp < '2026-10-05T05:05:52Z' else 'continuation'
    row['result_path'] = str(f.relative_to(ROOT))
    row['result_sha256'] = digest(f)
    for path in [f, f.parent / 'META.md', f.parent / '.task-contract.json']:
        bindings.append(dict(path=str(path.relative_to(ROOT)), sha256=digest(path)))
payload = dict(schema_version=1, scope='Closed initial 18h plus authorized 24h continuation; excludes new DSpark campaign',
               terminal_task_count=30, accepted_count=5, non_admitting_trial_count=12,
               diagnostic_count=13, rows=rows,
               source_audit=dict(path=str(AUDIT.relative_to(ROOT)), sha256=digest(AUDIT)),
               evidence=bindings,
               notes=['Accepted bars use independent exact-source paired audits, not cumulative gains.',
                      'Other timings are filters, diagnostics or failed stability sets with separate scopes.',
                      'Unmeasured / incomplete / unchanged-source work has null optimization gain.',
                      'W8 and history proposal were prepared but unexecuted; not official DSpark support.'])
(OUT / 'minicpm-search-data.json').write_text(json.dumps(payload, ensure_ascii=False, indent=2) + '\n')

font_names = {entry.name for entry in font_manager.fontManager.ttflist}
font_name = next((name for name in ['Arial Unicode MS', 'Noto Sans CJK SC',
                                  'Source Han Sans SC', 'PingFang SC',
                                  'WenQuanYi Zen Hei'] if name in font_names), None)
if font_name is None:
    raise RuntimeError('Install a Chinese font such as Noto Sans CJK SC to regenerate the figures.')
font = font_manager.FontProperties(fname=font_manager.findfont(font_name, fallback_to_default=False))
plt.rcParams.update({'svg.fonttype': 'path', 'font.family': 'DejaVu Sans'})
palette = dict(ink='#172b3a', muted='#506474', line='#e3e9ee', green='#13795b',
               pale='#f6f9fb', blue='#588dc4', red='#a13e38', amber='#925f18')

def render(lang):
    zh = lang == 'zh'
    fig = plt.figure(figsize=(18, 25), facecolor='white')
    def text(x, y, value, size=11, color=None, weight=None, **kw):
        fig.text(x, y, value, fontsize=size, color=color or palette['ink'],
                 fontproperties=font if zh else None, weight=weight, va='center', **kw)
    def line(y):
        fig.add_artist(plt.Line2D([.035, .97], [y, y], transform=fig.transFigure, color=palette['line'], lw=.8))
    def stage(row, y):
        initial = row['stage'] == 'initial'
        value = ('原 18 小时' if initial else '续期 24 小时') if zh else ('Initial 18h' if initial else 'Extra 24h')
        text(.91, y, value, 9, palette['muted'])
    text(.035, .97, 'MiniCPM5 / Apple M4：智能体探索方向与测试结果' if zh else
         'MiniCPM5 / Apple M4: agent search directions and measured outcomes', 23, weight='bold')
    text(.035, .947, '原 18 小时 + 授权续期 24 小时 · 2026 年 10 月 6 日收尾 · BF16 · 16 个真实问题' if zh else
         'Initial 18h + authorized extra 24h · Closed 6 October 2026 · BF16 · 16 real questions', 13, palette['muted'])
    text(.035, .922, '30 个唯一归档任务 = 5 项接纳 + 12 项未接纳试验/筛选 + 13 项校准/诊断/资格测试' if zh else
         '30 unique archived tasks = 5 admitted + 12 non-admitted trials/screens + 13 calibration/diagnostic/qualification tasks', 12)
    line(.909)
    text(.035, .89, '一、接纳的优化：精确源码配对的请求延迟下降' if zh else
         '1. Admitted optimizations: request-latency reduction on exact source pairs', 16, weight='bold')
    text(.43, .869, '工作智能体测量' if zh else 'Worker measurement', 10, palette['blue'])
    text(.63, .869, '独立复测' if zh else 'Independent confirmation', 10, palette['green'])
    ax = fig.add_axes([.415, .704, .455, .15])
    a = rows[:5]
    for i, row in enumerate(a):
        ax.barh(4-i+.16, row['worker_gain_pct'], height=.25, color=palette['blue'])
        ax.barh(4-i-.16, row['manager_gain_pct'], height=.25, color=palette['green'])
        for off, key in [(.16, 'worker_gain_pct'), (-.16, 'manager_gain_pct')]:
            ax.text(row[key]+.18, 4-i+off, f'{row[key]:.2f}%', va='center', fontsize=10, color=palette['ink'])
        y=.704 + ((4-i+.5)/5)*.15
        text(.035, y, row['label_'+lang], 11)
        stage(row,y)
    ax.set_xlim(0,23);ax.set_ylim(-.5,4.5);ax.set_yticks([])
    ax.set_xticks([0,5,10,15,20]);ax.set_xticklabels(['0%','5%','10%','15%','20%'],fontsize=10)
    ax.grid(axis='x', color=palette['line']);ax.set_axisbelow(True)
    for spine in ax.spines.values():spine.set_visible(False)
    text(.035, .678, '每项均有独立的 40 臂工作测量与 40 臂复测；不同源码对的收益不可相加或相乘。' if zh else
         'Each admission has separate 40-arm worker and confirmation sets. Gains across source pairs are not cumulative.', 10, palette['muted'])
    line(.661)
    text(.035, .644, '二、未接纳的源码方向与筛选：保留实际结果，不把未完成当成零收益' if zh else
         '2. Non-admitted source directions and screens: actual evidence, not fabricated zero gains', 16, weight='bold')
    text(.035,.625,'探索方向' if zh else 'Direction',11,weight='bold')
    text(.365,.625,'测量 / 证据' if zh else 'Measurement / evidence',11,weight='bold')
    text(.73,.625,'未接纳原因' if zh else 'Why not admitted',11,weight='bold')
    for i,row in enumerate(rows[5:17]):
        y=.603-i*.0215
        if i%2==0:
            fig.add_artist(plt.Rectangle((.03,y-.009),.94,.018,transform=fig.transFigure,color=palette['pale'],zorder=0))
        text(.035,y,row['label_'+lang],9.7)
        text(.365,y,row['evidence_'+lang],9.4,palette['muted'])
        text(.73,y,row['outcome_'+lang],9.3,palette['red'] if row['reason']=='quality' else palette['amber'])
        stage(row,y)
    text(.035,.343,'比值 = 候选延迟 / 对照延迟；小于 1 才更快。不同范围的筛选结果不能当作完整请求收益。' if zh else
         'Ratio = candidate latency / baseline latency; below 1 is faster. Filter scopes are not interchangeable with full-request gains.',10,palette['muted'])
    line(.328)
    text(.035,.311,'三、校准、诊断与资格测试：完成测量不等于提出或接纳优化' if zh else
         '3. Calibration, diagnostics and qualification: completing a measurement is not admitting an optimization',16,weight='bold')
    for i,row in enumerate(rows[17:]):
        y=.285-i*.0178
        text(.035,y,row['label_'+lang],10)
        text(.365,y,row['evidence_'+lang],9.6,palette['muted'])
        stage(row,y)
    line(.057)
    text(.035,.042,'仅准备、未执行：八位量化；历史词元提议（不是官方 DSpark）。旧阶段交付已合格，搜索仍未完成。' if zh else
         'Prepared, not executed: 8-bit quantization and history-token proposals (not official DSpark). Delivery qualified; search incomplete.',10)
    text(.035,.024,'来源：每个归档任务的完整结果报告与独立接纳链审计。未完成任务、只读诊断和质量失败不显示收益条。' if zh else
         'Sources: all archived result reports and independent admission-chain audits. Incomplete, read-only and quality-failed work has no gain bar.',9.8,palette['muted'])
    name=OUT/f'minicpm-search-{lang}'
    fig.savefig(name.with_suffix('.svg'),metadata={'Date':None})
    fig.savefig(name.with_suffix('.png'),dpi=100)
    plt.close(fig)

for language in ['en','zh']:
    render(language)
print('Rendered English and Chinese figures; all 30 archived tasks covered exactly once.')
