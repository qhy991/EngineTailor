"""Durable round handoff and no-progress detection; never an acceptance authority."""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import re


def read_records(workspace: Path) -> list[dict]:
    root = workspace / 'runs' / 'handoffs'
    return [json.loads(path.read_text()) for path in sorted(root.glob('[0-9]*.json'))]


def summarize(records: list[dict]) -> dict:
    if not records:
        return {'status': 'unreported', 'consecutive_no_progress': 0}
    seen = set()
    stalled = 0
    blocker = None
    for row in records:
        # Explicit stable blocker identity matters, not timestamps in probe logs.
        if row['outcome'] == 'blocked':
            stalled = stalled + 1 if blocker == row['blocker'] else 1
            blocker = row['blocker']
        else:
            identity = (row['candidate_sha256'], row['evidence_sha256'])
            novel = row['outcome'] == 'experiment' and identity not in seen
            stalled = 0 if novel else stalled + 1
            blocker = None
            if row['outcome'] == 'experiment':
                seen.add(identity)
    return {'status': 'blocked' if stalled >= 3 else 'recorded',
            'consecutive_no_progress': stalled, 'blocker': blocker,
            'last_round': records[-1]['round_id'], 'next_action': records[-1]['next_action'],
            'qualification': 'not_established_by_handoff'}


def record(workspace: Path, *, round_id: str, outcome: str, evidence: Path,
           candidate: Path, parent_best: str, next_action: str, blocker: str = '') -> dict:
    workspace = workspace.resolve()
    if not re.fullmatch(r'[A-Za-z0-9][A-Za-z0-9._-]{0,79}', round_id):
        raise ValueError('invalid round id')
    if outcome not in {'experiment', 'blocked', 'status'}:
        raise ValueError('outcome must be experiment, blocked or status')
    if not next_action.strip() or (outcome == 'blocked' and not blocker.strip()):
        raise ValueError('next action and stable blocker identity are required')
    if not re.fullmatch(r'[0-9a-f]{40}', parent_best):
        raise ValueError('parent best must be a full commit')
    hashes = {}
    for name, file in [('candidate', candidate), ('evidence', evidence)]:
        file = (file if file.is_absolute() else workspace / file).resolve()
        if not file.is_relative_to(workspace) or not file.is_file():
            raise ValueError('handoff inputs must be files inside the workspace')
        hashes[name + '_sha256'] = hashlib.sha256(file.read_bytes()).hexdigest()
    value = dict(round_id=round_id, outcome=outcome, parent_best_commit=parent_best,
                 candidate=str((candidate if candidate.is_absolute() else workspace / candidate).resolve().relative_to(workspace)),
                 evidence=str((evidence if evidence.is_absolute() else workspace / evidence).resolve().relative_to(workspace)),
                 next_action=next_action, blocker=blocker.strip(), **hashes)
    root = workspace / 'runs' / 'handoffs'
    root.mkdir(parents=True, exist_ok=True)
    with (root / '.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        records = read_records(workspace)
        previous = [r for r in records if r['round_id'] == round_id]
        if previous:
            if previous != [value]:
                raise ValueError('round handoff is immutable')
            return summarize(records)
        path = root / f'{len(records)+1:06d}.json'
        temporary = path.with_suffix('.tmp')
        temporary.write_text(json.dumps(value, indent=2) + '\n')
        temporary.replace(path)
        return summarize([*records, value])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('action', choices=['record', 'status'])
    parser.add_argument('--workspace', type=Path, default=Path.cwd())
    parser.add_argument('--round')
    parser.add_argument('--outcome', choices=['experiment', 'blocked', 'status'])
    parser.add_argument('--candidate', type=Path)
    parser.add_argument('--evidence', type=Path)
    parser.add_argument('--parent-best')
    parser.add_argument('--next-action')
    parser.add_argument('--blocker', default='')
    args = parser.parse_args()
    if args.action == 'status':
        result = summarize(read_records(args.workspace))
    else:
        if any(v is None for v in (args.round, args.outcome, args.candidate, args.evidence,
                                    args.parent_best, args.next_action)):
            parser.error('record requires round, outcome, candidate, evidence, parent-best and next-action')
        result = record(args.workspace, round_id=args.round, outcome=args.outcome,
                        candidate=args.candidate, evidence=args.evidence,
                        parent_best=args.parent_best, next_action=args.next_action, blocker=args.blocker)
    print(json.dumps(result, indent=2))


if __name__ == '__main__':
    main()
