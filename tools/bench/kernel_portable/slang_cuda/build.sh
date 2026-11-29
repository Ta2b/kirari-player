#!/usr/bin/env bash
# Compilation de la source Slang mesurée en Vulkan pour le chemin CUDA natif.
set -euo pipefail
ulimit -c 0
out=$(realpath -m "${1:?Indiquer le répertoire de sortie}")
root=$(dirname "$(dirname "$(realpath "$0")")")
slangc=${SLANGC:-slangc}
padding=${CHANNEL_PAD:-0}
packed=${PACKED_FILTER:-0}
width=${TILE_WIDTH:-16}
[[ "$packed:$width" == 0:16 || "$packed:$width" == 1:32 ]] || { echo "Combinaison filtre/tuile non qualifiée" >&2; exit 1; }
[[ "$padding" == 0 || "$padding" == 8 ]] || { echo 'CHANNEL_PAD doit être 0 ou 8' >&2; exit 1; }
mkdir -p "$out"
common=("$root/c64.slang" -entry main -capability cuda_sm_8_9 -O3 -DMATRIX_M=16 -DMATRIX_N=16 -DMATRIX_K=16 -DLANES=32 -DSTAGE_FILTER=0 -DCHANNEL_PAD="$padding" -DPACKED_FILTER="$packed" -DTILE_WIDTH="$width" -DTILE_HEIGHT=4)
"$slangc" "${common[@]}" -target cuda -o "$out/c64-generated.cu"
"$slangc" "${common[@]}" -target ptx -Xnvrtc "-I${CUDA_PATH:-/opt/cuda}/include" -o "$out/c64.ptx"
# NVRTC termine le texte par NUL. ptxas 13.5 attend un fichier texte sans ce terminateur.
python3 - "$out/c64.ptx" <<'PYTHON'
from pathlib import Path
import sys
p = Path(sys.argv[1])
b = p.read_bytes()
if b.endswith(b'\x00'):
    if b.count(b'\x00') != 1:
        raise ValueError('PTX contient des zéros intérieurs')
    p.write_bytes(b[:-1])
PYTHON
"${PTXAS:-ptxas}" -arch=sm_89 -v "$out/c64.ptx" -o "$out/c64.cubin"
"${NVDISASM:-nvdisasm}" "$out/c64.cubin" > "$out/c64.sass"
"${CXX:-c++}" -std=c++20 -O2 -DKIRARI_C64_TILE_WIDTH="$width" -Wall -Wextra -Werror -I"${CUDA_PATH:-/opt/cuda}/include" "$root/mojo/driver.cpp" -lcuda -o "$out/driver"
sha256sum "$root/c64.slang" "$out/c64.ptx" "$out/c64.cubin" > "$out/SHA256SUMS"
printf '{"tile_width":%s,"tile_height":4,"channel_pad":%s,"packed_filter":%s}\n' "$width" "$padding" "$packed" > "$out/variante.json"
