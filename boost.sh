#!/usr/bin/env bash
# No package installs, no system changes, no write access required to other projects.
set -euo pipefail
cd "$(dirname "$0")"
if [[ "${1-}" != "--under-timeout" ]]; then
    exec timeout --kill-after=2m 8h bash boost.sh --under-timeout "$@"
fi
shift
exec 9> .training.lock
flock -n 9 || { echo 'Another run already owns the GPU job lock.'; exit 1; }
if [[ -e "$HOME/Avito_Final/.training.lock" ]] && ! flock -n "$HOME/Avito_Final/.training.lock" true; then
    echo "Avito_Final is still running, check nvidia-smi and ~/Avito_Final/final.log before starting Boost."
    exit 1
fi
export POLARS_MAX_THREADS=8 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=6
base="${AVITO_BASE:-$HOME/Avito_Otbor_Bootcamp_2026-2027-i2i-v100}"
neural="${AVITO_NN:-$HOME/Avito_Neural_V100}"
if [[ -x .venv/bin/python ]]; then
    export PATH="$PWD/.venv/bin:$PATH"
elif [[ -x "$neural/.venv/bin/python" ]]; then
    export PATH="$neural/.venv/bin:$PATH"
else
    echo 'Set AVITO_NN or use a local .venv with requirements.txt and torch.'
    exit 1
fi
if [[ -f data/history.parquet ]]; then base="$PWD"; fi
data="${AVITO_DATA:-$base/data}"
cache="${AVITO_CACHE:-$base/work/cache}"
if [[ ! -s "$cache/meta.json" ]]; then cache="work/cache"; fi
for p in catalog history requests requests_extra; do
    test -s "$data/$p.parquet" || { echo "Missing $data/$p.parquet"; exit 1; }
done
free_k=$(df -Pk . | awk 'END {print $4}')
if (( free_k < 3145728 )); then echo 'Free at least 3 GiB for checkpoints'; exit 1; fi
if [[ ! -s "$cache/meta.json" ]] && (( free_k < 6291456 )); then
    echo "Free at least 6 GiB for a new index and checkpoints"; exit 1
fi
echo "Python $(command -v python) | data $data | index $cache"
bash build.sh
prior=()
if [[ -f "$HOME/Avito_Final/out_final/current/metrics.json" ]]; then
    prior+=(--prior "$HOME/Avito_Final/out_final")
fi
for old in "$HOME"/Avito*/out_day/current/answer.csv "$HOME"/Avito*/out_final/current/answer.csv; do
    if [[ -f "$old" ]]; then
        prior+=(--compare "$old")
        sha256sum "$old"
    fi
done
args=()
if [[ "${1-}" == "--continue" ]]; then
    shift
    last=$(find out_boost -mindepth 2 -maxdepth 2 -name 'pair_*.pt' -type f -printf '%T@ %h\n' | sort -nr | sed -n '1s/^[^ ]* //p')
    [[ -n "$last" ]] || { echo 'No checkpoint. Start without --continue.'; exit 1; }
    args=(--resume "$last")
fi
python -u boost_run.py --data "$data" --index-cache "$cache" "${prior[@]}" "${args[@]}" "$@"
