#!/usr/bin/env bash
# Same pinned environment as measurements; governed ongoing source optimization.
set -euo pipefail
exec bash "$(dirname "$0")/experiment_mac.sh" --optimize "$@"
