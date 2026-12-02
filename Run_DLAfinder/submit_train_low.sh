#!/bin/bash
# Run from a login node; this script calls sbatch itself.
set -euo pipefail
if [ "$#" -lt 2 ]; then
  echo "Usage: bash $0 CONFIG.json {low1|low2|mid} [--after JOB_ID]" >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
config=$1
bucket=$2
shift 2
exec python3 "$script_dir/run_workflow.py" "$config" train --bucket "$bucket" --submit "$@"
