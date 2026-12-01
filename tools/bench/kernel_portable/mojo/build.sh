#!/usr/bin/env bash
set -euo pipefail
source_dir=$(dirname "$(realpath "$0")")
output=$(realpath -m "${1:?Dossier de sortie requis}")
mkdir -p "$output"
export XDG_CACHE_HOME=${XDG_CACHE_HOME:-"$output/cache"}
export XDG_DATA_HOME=${XDG_DATA_HOME:-"$output/share"}
"${MOJO:-mojo}" build --target-accelerator=nvidia:sm_89 --emit asm "$source_dir/c64.mojo" -o "$output/c64.s"
shopt -s nullglob
modules=("$output"/c64*ptx)
[[ ${#modules[@]} == 1 ]] || { echo 'Un module PTX attendu' >&2; exit 1; }
"${PTXAS:-ptxas}" "${modules[0]}" -arch=sm_89 -v -o "$output/c64.cubin"
"${NVDISASM:-nvdisasm}" "$output/c64.cubin" > "$output/c64.sass"
"${CXX:-c++}" -std=c++20 -O2 -Wall -Wextra -Werror -I"${CUDA_PATH:-/opt/cuda}/include" "$source_dir/driver.cpp" -lcuda -o "$output/driver"
