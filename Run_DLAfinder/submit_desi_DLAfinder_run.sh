#!/bin/bash
# Run from a login node; this script calls sbatch itself.
set -euo pipefail
if [ "$#" -lt 1 ]; then
  echo "Usage: bash $0 CONFIG.json [--after JOB_ID]" >&2
  exit 2
fi
script_dir=$(cd -- "$(dirname -- "$0")" && pwd)
config=$1
shift
exec python3 "$script_dir/run_workflow.py" "$config" predict --submit "$@"
