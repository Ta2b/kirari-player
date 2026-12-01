#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 ]]; then
  echo 'usage : bash build.sh RACINE_KIRARI SORTIE' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
previous="$here/../rife-b4-shared-phases"
root=$1
out=$2
mkdir -p "$out"
nvcc=(/opt/cuda/bin/nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_89 -lineinfo -Xcompiler=-Wall,-Wextra,-Werror -I "$root/src")
/opt/cuda/bin/nvcc --version > "$out/nvcc.version"
/opt/cuda/bin/ptxas --version > "$out/ptxas.version"
sha256sum "$root/src/gpu/cuda/backend/rife_native_finish.cu" "$root/src/gpu/cuda/backend/rife_native_kernels.cuh" \
  "$previous/kernels.cu" "$previous/bench.cu" "$here/kernels.cu" "$here/bench.cu" > "$out/sources.sha256"
python -B "$here/verify_schedule.py" > "$out/schedule.json"
"${nvcc[@]}" -Xptxas=-v,--warn-on-spills,-Werror -c "$here/kernels.cu" -o "$out/kernels.o" > "$out/ptxas.log" 2>&1
"${nvcc[@]}" "$here/bench.cu" "$out/kernels.o" -o "$out/bench"
/opt/cuda/bin/cuobjdump -sass "$out/kernels.o" > "$out/kernels.sass"
sha256sum "$out/bench" > "$out/bench.sha256"
