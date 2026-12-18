#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
target="i2i$(python -c 'import sysconfig; print(sysconfig.get_config_var("EXT_SUFFIX"))')"
if [[ ! -f "$target" || engine.cpp -nt "$target" || boost.hpp -nt "$target" || pulse.hpp -nt "$target" || global.hpp -nt "$target" || graph.hpp -nt "$target" || build.sh -nt "$target" ]]; then
    read -ra includes <<< "$(python -m pybind11 --includes)"
    g++ -O3 -std=c++17 -Wall -fPIC -shared "${includes[@]}" engine.cpp -o "$target.tmp"
    mv "$target.tmp" "$target"
fi
