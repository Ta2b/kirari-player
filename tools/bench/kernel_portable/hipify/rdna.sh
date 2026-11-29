#!/usr/bin/env bash
set -euo pipefail
rocm=$(realpath "${1:?Préfixe ROCm requis}")
out=$(realpath -m "${2:?Dossier de sortie requis}")
here=$(cd -- "$(dirname -- "$0")" && pwd)
mkdir -p "$out"
for pixels in 16 32; do
  for unroll in 1 2 4; do
    target="$out/c64-${pixels}x4-k$unroll"
    "$rocm/lib/llvm/bin/clang++" -x hip -O3 -std=c++20 --offload-arch=gfx1152 --offload-device-only \
        --rocm-path="$rocm" -mno-wavefrontsize64 -DKIRARI_PIXELS_PER_WAVE="$pixels" -DKIRARI_UNROLL_K="$unroll" \
        "$here/c64_rdna.hip" -o "$target.bundle"
    architecture=$(clang-offload-bundler -type=o -list -input="$target.bundle" | rg '^hipv4-.*--gfx1152$')
    clang-offload-bundler -type=o -unbundle -targets="$architecture" -input="$target.bundle" -output="$target.hsaco"
    llvm-readelf -h -n "$target.hsaco" > "$target.elf.txt"
    llvm-objdump -d --mcpu=gfx1152 "$target.hsaco" > "$target.isa"
    rg -q 'v_wmma_f16_16x16x16_f16' "$target.isa"
  done
done
