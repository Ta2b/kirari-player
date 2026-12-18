#!/usr/bin/env bash
# Compiles the CUDA part without a GPU, like ci.yml's `cuda` job: all targets (.cu kernels, SPAN's native
# kernels, CUDA module, their tests) and the architectures CI ships (sm_75 to sm_120), not only the local
# card. CI cannot run them for lack of an NVIDIA GPU. This script is for local use, before a push that touches
# src/gpu/nvidia, src/kernels or the backend contracts, where the CUDA toolkit is installed; it is only green
# if CI will be. On Windows (windows-rtx), the preset's architectures stay those of CMakeLists.txt: only
# Linux's CI list is passed. Usage: tools/ci/check-cuda.sh [preset] [architectures]
#         (linux-prefix-cuda by default; windows-rtx on the PC; 89-real to go fast with the local card only)
set -euo pipefail

preset=${1:-linux-prefix-cuda}
archs=${2:-75-real;86-real;89-real;120-real;120-virtual}
root=$(git rev-parse --show-toplevel)
cd "$root"
# The development machine's tools (cmake, ninja in ~/kirari-tools), where tools/deps installs them: taken if
# they exist, without changing anything elsewhere.
for dir in "$HOME/kirari-tools/bin" "$HOME/kirari-tools/venv/bin"; do
  [[ -d "$dir" ]] && PATH="$dir:$PATH"
done
export PATH
command -v nvcc >/dev/null || [[ -n "${CUDACXX:-}" ]] || { echo "nvcc missing: the CUDA toolkit is required" >&2; exit 2; }

arch=()
[[ "$preset" == windows-* ]] || arch=("-DKIRARI_CUDA_ARCHITECTURES=$archs")
cmake --preset "$preset" "${arch[@]}" >/dev/null
# Build only: the backend tests need an NVIDIA GPU to run. Without --target: everything CI's `cuda` job builds
# (SPAN's native kernels and their tests included).
cmake --build --preset "$preset"
echo "CUDA: everything compiled ($preset, architectures ${arch[*]:-of the preset})"
