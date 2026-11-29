#!/usr/bin/env bash
# Construit les cinq pipelines d'entrée, de sortie et de projection de Balanced b8f64.
set -euo pipefail
ulimit -c 0
out=${1:?Indiquer le répertoire de destination}
package=${2:?Indiquer le répertoire du paquet w*.bin et b*.bin de Balanced}
target=${3:-spirv}
compiler=${SLANGC:-slangc}
here=$(dirname "$(realpath "$0")")
case "$target" in
    spirv) extension=spv; args=(-DMATRIX_DIM=16) ;;
    metal) extension=metal; args=(-DMATRIX_DIM=8) ;;
    cuda) extension=cu; args=(-DMATRIX_DIM=16 -capability cuda_sm_8_9) ;;
    *) echo "Cible inconnue : $target" >&2; exit 1 ;;
esac
mkdir -p "$out"
compile() {
    local name=$1 source=$2
    shift 2
    "$compiler" "$here/$source.slang" -entry main -target "$target" -O3 "${args[@]}" "$@" -o "$out/$name.$extension"
    if [[ $target == spirv ]]; then
        spirv-val --target-env vulkan1.3 "$out/$name.$extension"
    fi
}
compile unshuffle edges -DUNSHUFFLE=1
compile stem edges
compile pixel edges -DPIXEL=1
compile gate point
compile project point -DPROJECT=1
# Les filtres KRSC et 1×1 du paquet utilisent déjà l'ordre chargé par ces cinq shaders.
# Conserver le répertoire des poids bruts distinct des filtres du corps, éventuellement réordonnés.
python3 - "$package" <<'PY'
from pathlib import Path
import sys
package = Path(sys.argv[1])
for i, kernel, ci, co in [(0, 3, 16, 64), *((i, 1, 64, 64) for i in range(4, 33, 4)),
                           (33, 1, 256, 64), (34, 3, 64, 48)]:
    for tag, size in [('w', kernel * kernel * ci * co * 2), ('b', co * 4)]:
        path = package / f'{tag}{i}.bin'
        if path.stat().st_size != size:
            raise ValueError(f'Taille incohérente de {path} (attendu {size!r})')
PY
