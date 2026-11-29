#!/usr/bin/env bash
set -euo pipefail
ulimit -c 0
out=${1:?Indiquer le dossier de résultats}
capture=${2:?Indiquer le dossier activations.f16 et poids.bin}
oracle=${3:?Indiquer le dossier des deux sorties CUDA de référence}
scratch=${4:-${TMPDIR:-/tmp}}
here=$(cd -- "$(dirname -- "$0")" && pwd)
compiler=${SLANGC:-slangc}
mkdir -p "$out"
out=$(realpath "$out")

bash "$here/../build.sh" "$out"
raw="$capture/poids.bin"
python3 "$here/pack.py" "$raw" "$out/row.bin"
python3 "$here/pack.py" "$raw" "$out/column.bin" --colonne
python3 "$here/pack.py" "$raw" "$out/winograd.bin" --winograd --colonne

"$compiler" "$here/../c64.slang" -entry main -target spirv -O3 \
    -DCHANNEL_PAD=8 -DPACKED_FILTER=1 -DTILE_WIDTH=32 -DTILE_HEIGHT=4 -o "$out/base.spv"
"$compiler" "$here/c64_tuned.slang" -entry main -target spirv -O3 \
    -DTILE_WIDTH=32 -DTILE_HEIGHT=8 -DROWS_PER_WAVE=2 -DREUSE_HALO=1 -DCOL_MAJOR_FILTER=1 \
    -o "$out/direct.spv"
"$compiler" "$here/c64_winograd.slang" -entry main -target spirv -O3 -DCOLUMN_MAJOR=1 -o "$out/winograd.spv"

printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
    base1 "$out/base.spv" "$out/row.bin" 32 4 9 \
    direct1 "$out/direct.spv" "$out/column.bin" 32 8 9 \
    winograd1 "$out/winograd.spv" "$out/winograd.bin" 32 4 12 \
    winograd2 "$out/winograd.spv" "$out/winograd.bin" 32 4 12 \
    direct2 "$out/direct.spv" "$out/column.bin" 32 8 9 \
    base2 "$out/base.spv" "$out/row.bin" 32 4 9 > "$out/essais.tsv"

python3 "$here/measure.py" "$out/c64" "$capture/activations.f16" "$oracle" "$out" "$out/essais.tsv" \
    --iterations 64 --temp "$scratch"
