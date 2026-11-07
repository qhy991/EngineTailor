#!/bin/bash
# Round 17 driver: canary gate, then quantify -> aa -> abba -> tiers.
set -u
cd "$(git rev-parse --show-toplevel)"
R=experiments/qwen-image21-text-prefetch-20261107

python3 $R/run_round17.py canary || exit 1
python3 - <<'EOF' || exit 1
import json, sys
ok = all(json.loads(open(f"/tmp/r17/canary-comp-512x512-{k}/receipt.json").read()).get("status") == "complete"
         for k in ["B", "A"])
print("canary gate:", "PASS" if ok else "FAIL")
sys.exit(0 if ok else 1)
EOF

python3 $R/run_round17.py quantify,aa,abba,tiers
python3 $R/analyze_round17.py
