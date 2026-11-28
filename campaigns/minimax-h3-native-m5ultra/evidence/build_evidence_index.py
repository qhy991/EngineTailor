"""Build the campaign's evidence index: per task, the conclusion and how it was measured, with hashes.

Run from the repository root. It reads the judge ledger and receipts, the dispatch snapshots, the archived runs and
the external-evidence manifests. It writes evidence/EVIDENCE-INDEX.md and copies every manifest into
evidence/external-manifests/.
"""
import glob, hashlib, json, os, shutil
from pathlib import Path

C = Path('campaigns/minimax-h3-native-m5ultra')
EV = C / 'evidence'
LEDGER = Path.home() / 'Research/minimax-h3-judge/ledger/trials.jsonl'
def sha(p):
    h = hashlib.sha256()
    with open(p, 'rb') as f:
        for b in iter(lambda: f.read(1 << 20), b''): h.update(b)
    return h.hexdigest()

rows = [json.loads(l) for l in open(LEDGER)]
state = json.load(open(C / 'campaign_state.json'))
CONCLUSION = {
 'dit-load-prep-b': ('dit-load-weight-prep', 'Judge defect found: build.verify checked every candidate against the judging checkout\'s vendor tree (trial 2 never measured). Mechanism screened locally: 12/12 exact, -12.5% on 3 cells. CPU prefault through the mapping is an ANTI (+22-27 s).'),
 'dit-load-prep-c': ('dit-load-weight-prep', 'WIN: the text-independent DiT core runs behind the encoders. -7.63% vs the pinned baseline, all exact. Order effect measured: pair-0 -4.3% vs pair-1 -10.9%.'),
 'dit-adaln-offline-a': ('dit-adaln-schedule-offline', 'WIN: AdaLN tables prepared offline (1.55 GB, deterministic). Increment -9.56% vs trial 4; the order effect is nearly gone.'),
 'dit-int8-offline-a': ('dit-int8-offline-prep', 'WIN: int8 DiT weights prepared offline (20.8 GB, deterministic). Increment -6.20% vs trial 7. It left a denoise first-touch penalty of +2.3-3.3 s per 896x512 cell.'),
 'int8-residency-prefetch-a': ('int8-residency-prefetch', 'ENABLE: a background 8 MiB pread warm-up behind the encoders. Increment -2.02% vs trial 9. A per-page touch walk is an ANTI (trial 10).'),
 'fl2va-encoder-overlap-a': ('fl2va-encoder-overlap', 'Admitted (trial 14, increment -4.09% vs trial 12), but the worker recorded gate FAIL from the lane gate copy. About 45% of the ceiling was lost to setup contention.'),
 'fl2va-encoder-overlap-b': ('fl2va-encoder-overlap', 'ENABLE: the controller gate re-derived PASS for 05349f46 from trial 14 (no new measurement).'),
 'video-vae-decode-a': ('video-vae-decode', 'STOP: building the decoder during denoise hides only ~1.3 s per cell on the judge host, and denoise slows by as much. Fast increments -0.07%/+0.28%. One non-exact s4 run in trial 15.'),
 'prepared-weight-buffers-a': ('prepared-weight-memory-type', 'REJECTED: int8 in Metal-allocated buffers removes the ~1 s per cell denoise excess (cells -1.1..-3.3% vs trial 14), but one s4 run was non-exact (trial 18). Direction parked; tag keep/prepared-weight-buffers-a.'),
 'determinism-s4-a': ('determinism-s4', 'STOP (diagnostic): 16/16 overlap-on and 12/12 serialized s4 runs exact, with identical stage hashes. No reproduction; the tip is exact in 20/20 s4 runs.'),
 'text-encoder-buffers-a': ('text-encoder-path', 'ENABLE: recycled text-encoder weight buffers per prefetch slot (47 GiB of fresh first-touch removed). Increment -2.42% vs trial 14. Zero-copy mapping is an ANTI.'),
 'process-startup-compile-a': ('process-startup-compile', 'STOP: a process-wide library/pipeline cache is exact and gains -4.9..-6.8 s locally, but <= 0.2 s in the judge (trials 21-22).'),
 'kernel-census-a': ('denoise-exact-kernels', 'STOP (census): a denoise step is 73.7% int8 NAX GEMM, 23.7% MPSGraph SDPA, 2.8% already-fused glue, ~0 idle. The byte-exact ceiling is 0.005% of the suite. Video VAE is 95.8% MPSGraph.'),
 'final-qualification-a': ('final-qualification', 'PASS: trial 23 full ADMITTED on the exact tip fa12c653 (-28.66%, all exact). Milestone trial 24: -2.92%.'),
 'layer-t-calibration-a': ('layer-t-gate', 'See runs/layer-t-calibration-a/RESULT.md and CLOSURE-REPORT.md section "Layer T study".'),
}
out = ['# Evidence index - minimax-h3-native-m5ultra', '',
 'This index records, for every task: the conclusion, how it was measured, and where the authority lives.',
 '',
 'Raw media, build trees and prepared weights were deleted on the owner\'s decision of 2026-11-28. Their sha256',
 'manifests are kept under `evidence/external-manifests/`.',
 '',
 'The trusted judge receipts under `~/Research/minimax-h3-judge/` (`ledger/trials.jsonl`, `trials/<round>/receipt.json`)',
 'are **kept**, because `enginetailor.models.minimax_h3.gate_judge` re-derives every admission from them.',
 '',
 'Each external file can be regenerated from its pinned commit:',
 '- frames, MP4 and PCM: `python -m enginetailor.models.minimax_h3.runner --build <dir> --cell <id>`; every',
 '  exact run reproduces the frozen digests in `testdata/h3-baseline-capture.json`;',
 '- build trees: `python -m enginetailor.models.minimax_h3.build --out <dir> --vendor <checkout>/enginetailor/models/minimax_h3/vendor/h3c`;',
 '- prepared weights: `<build>/src/h3 --enginetailor-prepare -d ~/ApxInf-Model/MiniMax-H3`; artifact sha256 are',
 '  recorded in every judge receipt\'s `prepare` field.',
 '']
for slug, task in state['tasks'].items():
    if slug not in CONCLUSION: continue
    direction, concl = CONCLUSION[slug]
    trials = [r for r in rows if r.get('round', '').startswith(slug + '-')]
    out += [f'## {slug}', '', f'- **Direction:** `{direction}` (final status `{state["directions"].get(direction, {}).get("status")}`).',
            f'- **Task outcome:** `{task.get("status")}`; RESULT verdict `{(task.get("result") or {}).get("verdict")}`, gate `{(task.get("result") or {}).get("gate")}`; merge `{(task.get("merge") or {}).get("action")}`.',
            f'- **Candidate:** `{task.get("candidate_commit") or (task.get("result") or {}).get("candidate_commit")}`; base `{task.get("base_commit")}`.',
            f'- **Conclusion:** {concl}']
    snap = sorted(glob.glob(str(C / 'dispatch-snapshots' / f'{slug}-*' / 'TASK.md')))
    if snap:
        out.append(f'- **Method (dispatched contract):** `{snap[-1]}` (sha256 `{sha(snap[-1])[:16]}`); source `campaigns/minimax-h3-native-m5ultra/tasks/{slug}.md`.')
    for r in trials:
        rec = Path(r['evidence']) / 'receipt.json' if r.get('evidence') else None
        rs = sha(rec)[:16] if rec and rec.exists() else 'absent'
        sc = r.get('suite_change')
        cmd = f'python3 orchestrate/minimax_h3_judge.py request --id {r["round"]} --candidate {r.get("candidate_commit")} --tier {r["tier"]} --wait'
        out.append(f'- **Judge trial {r["trial"]}** `{r["round"]}` ({r["tier"]}): {r.get("verdict")}, suite {("%+.2f%%" % (sc*100)) if sc is not None else "-"}, all_exact {r.get("all_exact")}. Command: `{cmd}`. Receipt `{rec}` (sha256 `{rs}`).')
    res = Path('runs') / slug / 'RESULT.md'
    if res.exists():
        out.append(f'- **Archived RESULT:** `{res}` (tracked; sha256 `{sha(res)[:16]}`). Local archive copy: `runs/{slug}/evidence/`.')
    for extra in sorted(glob.glob(str(EV / slug / '*'))) + sorted(glob.glob(str(EV / f'{slug}-RESULT.md'))):
        out.append(f'- **Campaign copy:** `{extra}` (sha256 `{sha(extra)[:16]}`).')
    man = Path('runs') / slug / 'evidence' / 'EXTERNAL-MANIFEST.json'
    if man.exists():
        d = json.load(open(man))
        dst = EV / 'external-manifests' / f'{slug}.json'
        shutil.copyfile(man, dst)
        out.append(f'- **External evidence:** {len(d["files"])} files, {sum(f["bytes"] for f in d["files"])/2**30:.2f} GiB, formerly under `{d["external_root"]}`. Manifest `{dst}` (sha256 `{sha(dst)[:16]}`) lists each file\'s path, bytes and sha256. **Raw files deleted 2026-11-28 (owner decision).**')
    out.append('')
(EV / 'EVIDENCE-INDEX.md').write_text('\n'.join(out) + '\n')
print('written', len(out), 'lines')
