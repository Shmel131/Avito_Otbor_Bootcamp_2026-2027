#!/usr/bin/env bash
# Ubuntu 24.04, Python 3.12. Use the --data flag to reuse an existing dataset.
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
torch_wheel=cu124
use_external_data=false
args=("$@")
for ((i=0; i<${#args[@]}; i++)); do
    case "${args[i]}" in
        --device)
            if [[ "${args[i+1]:-}" == "CPU" ]]; then torch_wheel=cpu; fi ;;
        --device=CPU) torch_wheel=cpu ;;
        --data|--data=*) use_external_data=true ;;
    esac
done
if ! python -c 'import sys, torch; sys.exit(torch.__version__ != "2.6.0+" + sys.argv[1])' "$torch_wheel" 2>/dev/null; then
    python -m pip install --no-cache-dir "torch==2.6.0+$torch_wheel" \
        --index-url "https://download.pytorch.org/whl/$torch_wheel"
fi
bash build.sh
if [[ "$use_external_data" == false && ! -f data/history.parquet ]]; then
    python -u prepare.py
fi
python -u neural_run.py "$@"
