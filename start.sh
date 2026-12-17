#!/usr/bin/env bash
# Ubuntu 24.04. Run after installing the system packages listed in README.md.
set -euo pipefail
cd "$(dirname "$0")"
export POLARS_MAX_THREADS="${POLARS_MAX_THREADS:-8}"
export OPENBLAS_NUM_THREADS=1
if [[ ! -x .venv/bin/python ]]; then
    python3 -m venv .venv
fi
source .venv/bin/activate
if [[ ! -f .venv/requirements.done ]] || ! cmp -s requirements.txt .venv/requirements.done; then
    python -m pip install --no-cache-dir -r requirements.txt
    cp requirements.txt .venv/requirements.done
fi
bash build.sh
python -m unittest -v
if [[ "${1:-}" == "test" ]]; then
    exit 0
fi
if [[ ! -f data/history.parquet && " $* " != *" --data "* ]]; then
    python -u prepare.py
fi
python -u run.py "$@"
