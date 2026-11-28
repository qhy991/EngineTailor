"""Write the stage-2 judge.json from the current one (owner-delegated infra procedure, 2026-11-28).

    python3 campaigns/minimax-h3-native-m5ultra/infra/deploy_admission_tier.py --lane <branch> --noise-m4 0.01 --noise-p362 0.01 [--write]

Without --write it prints the field diff and the new sha256 only. With --write it keeps a backup next to the
config, writes the new one and prints the sha256 to pin in gate_judge.JUDGE_CONFIG_SHA256. Every pin is
re-computed from the control checkout's files (which must be committed on main: the script refuses a dirty tree).
"""
import argparse, hashlib, json, subprocess, sys, time
from pathlib import Path

CONFIG = Path.home() / ".config/enginetailor/minimax-h3-judge/judge.json"
REPO = Path(__file__).resolve().parents[3]


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lane", required=True)
    ap.add_argument("--noise-m4", type=float, required=True)
    ap.add_argument("--noise-p362", type=float, required=True)
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    dirty = subprocess.run(["git", "-C", str(REPO), "status", "--porcelain", "--untracked-files=no"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        sys.exit(f"refusing: tracked changes in the control checkout:\n{dirty}")
    if subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", f"refs/heads/{args.lane}"],
                      capture_output=True).returncode:
        # Expected at first deployment: campaign init creates the lane at the main commit that pins this config.
        print(f"note: lane branch {args.lane} does not exist yet; the judge refuses trials until it does")
    old = json.loads(CONFIG.read_text())
    new = json.loads(CONFIG.read_text())
    new["lane_branch"] = args.lane
    new["noise"] = dict(old["noise"], m4=args.noise_m4, p362=args.noise_p362)
    new["pins"] = {path: sha(path) for path in old["pins"]}
    new["tools"] = {}
    for name in ("ffmpeg", "ffprobe"):   # real path + sha256; the runner refuses a run if either changes
        real = str(Path(f"/opt/homebrew/bin/{name}").resolve())
        new["tools"][name] = {"path": real, "sha256": sha(real)}
    for key in sorted(set(old) | set(new)):
        if old.get(key) != new.get(key):
            if key == "pins":
                for p in new["pins"]:
                    if old["pins"].get(p) != new["pins"][p]:
                        print(f"pin  {p}: {old['pins'].get(p, '')[:12]} -> {new['pins'][p][:12]}")
            else:
                print(f"{key}: {json.dumps(old.get(key))} -> {json.dumps(new.get(key))}")
    body = (json.dumps(new, indent=1, sort_keys=False) + "\n").encode()
    print("new sha256:", hashlib.sha256(body).hexdigest())
    if args.write:
        backup = CONFIG.with_name(f"judge.json.bak-{time.strftime('%Y%m%d%H%M')}-pre-admission")
        backup.write_bytes(CONFIG.read_bytes())
        archive = REPO / "campaigns/minimax-h3-native-m5ultra/infra/judge.json.20261128-stage1-final"
        if not archive.exists():
            archive.write_bytes(CONFIG.read_bytes())
        CONFIG.write_bytes(body)
        print("backup:", backup)


if __name__ == "__main__":
    main()
