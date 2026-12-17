#!/usr/bin/env bash
# Single invocation, including preflight and full inference, <24 hours.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1-}" != "--under-timeout" ]]; then
    exec timeout --kill-after=2m 84600s bash start_day.sh --under-timeout "$@"
fi
shift
exec 9> .training.lock
flock -n 9 || { echo "Another experiment is running"; exit 1; }
export POLARS_MAX_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
base="${AVITO_BASE:-$HOME/Avito_Otbor_Bootcamp_2026-2027-i2i-v100}"
neural="${AVITO_NN:-$HOME/Avito_Neural_V100}"
if [[ -x .venv/bin/python ]]; then
    source .venv/bin/activate
elif [[ -x "$neural/.venv/bin/python" ]]; then
    export PATH="$neural/.venv/bin:$PATH"
else
    echo 'Set AVITO_NN to your neural project or install dependencies in .venv (README.md)'
    exit 1
fi
if [[ -f data/history.parquet ]]; then base="$PWD"; fi
data="${AVITO_DATA:-$base/data}"
cache="${AVITO_CACHE:-$base/work/cache}"
for table in catalog requests requests_extra history; do
    test -s "$data/$table.parquet" || { echo "Missing $data/$table.parquet. Set AVITO_DATA"; exit 1; }
done
if [[ ! -s "$cache/meta.json" ]]; then cache="work/cache"; fi
free_k=$(df -Pk . | awk 'END {print $4}')
if (( free_k < 1048576 )); then echo "Need 1 GiB free for working space"; exit 1; fi
if [[ ! -s "$cache/meta.json" ]] && (( free_k < 4194304 )); then
    echo 'Need 4 GiB free to build a new index'; exit 1
fi
echo "Data $data | cache $cache | Python $(command -v python)"
bash build.sh
python -u experiment.py --data "$data" --index-cache "$cache" \
    --previous "$base/out/answer.csv" --previous "$neural/out_neural/answer.csv" "$@"
