#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
root=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
cuda=/opt/cuda/bin
src="$root/src/gpu/cuda/backend/span_native_wino_vertical.cuh"
git -C "$root" rev-parse HEAD
git -C "$root" diff --exit-code 45865593 -- src/gpu/cuda/backend/span_native_wino_vertical.cuh src/gpu/cuda/backend/span_native16_kernels.cuh src/gpu/cuda/backend/span_native_conv.cuh src/gpu/cuda/backend/span_native_vertical_cat.cuh
sha256sum "$src"
"$cuda/nvcc" --version
"$cuda/ptxas" --version
g++-14 --version | head -1
python generate.py "$src" vertical_rows.cuh
set -x
"$cuda/nvcc" -ccbin /usr/bin/g++-14 -std=c++20 -arch=sm_89 -O3 -DNDEBUG -Xptxas=-v -I"$root/src" bench.cu -o bench 2>ptxas.log
"$cuda/cuobjdump" --dump-sass bench >sass.txt
"$cuda/cuobjdump" --dump-resource-usage bench >resources.txt
python check_sass.py sass.txt ptxas.log | tee static.log
