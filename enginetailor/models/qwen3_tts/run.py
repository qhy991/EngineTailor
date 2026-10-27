"""Public real-inference entry for one pinned fixture request or environment check."""
from __future__ import annotations

import argparse
import json

from .collect import collect
from .contract import add_runtime_args
from .loader import inspect_environment


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_runtime_args(parser)
    parser.add_argument("--case", default="zh_short")
    parser.add_argument("--out")
    parser.add_argument("--path", choices=["reference", "candidate"], default="candidate")
    parser.add_argument("--check-environment", action="store_true")
    args = parser.parse_args()
    if args.check_environment:
        print(json.dumps(inspect_environment(args), ensure_ascii=False, indent=2))
    else:
        if not args.out:
            parser.error("real inference requires a new --out directory")
        args.freeze = False
        collect(args)


if __name__ == "__main__":
    main()
