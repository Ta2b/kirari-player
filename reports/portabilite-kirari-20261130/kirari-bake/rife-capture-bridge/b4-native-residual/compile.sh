#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo 'usage : bash compile.sh chemin/slangc entêtes_slang répertoire_sortie' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
include=$2
out=$3
mkdir -p -- "$out"
for spec in scalar:0 coop:1; do
  variant=${spec%:*}
  mode=${spec#*:}
  dest="$out/b4-resident-$variant"
  "$slangc" "$here/b4_resident.slang" -target spirv -profile spirv_1_5 -fp-mode precise \
    -DRESIDENT_COOP="$mode" -entry main -o "$dest-raw.spv"
  spirv-val --target-env vulkan1.2 "$dest-raw.spv"
  spirv-dis --raw-id "$dest-raw.spv" -o "$dest-raw.spvasm"
  sed 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    "$dest-raw.spvasm" > "$dest.spvasm"
  if [[ $mode == 0 ]]; then
    sed -i '/^[[:space:]]*OpCapability Float16$/d' "$dest.spvasm"
  fi
  grep -q 'FPRoundingMode RTE$' "$dest.spvasm"
  spirv-as --target-env spv1.5 --preserve-numeric-ids "$dest.spvasm" -o "$dest.spv"
  spirv-val --target-env vulkan1.2 "$dest.spv"
done

"$slangc" "$here/b4_resident.slang" -target cpp -fp-mode precise -DRESIDENT_CPU=1 -entry main \
  -o "$out/b4-resident-cpu.raw.cpp"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

out = Path(sys.argv[1])
source = (out / "b4-resident-cpu.raw.cpp").read_text()
marker = "#ifdef SLANG_PRELUDE_NAMESPACE\nusing namespace SLANG_PRELUDE_NAMESPACE;\n#endif"
if source.count(marker) != 1:
    raise SystemExit("prélude C++ Slang différent")
(out / "b4-resident-cpu.generated.cpp").write_text(
    '#include "slang-cpp-prelude.h"\n' + marker + source.split(marker)[1])
PY
c++ -O3 -std=c++23 -ffp-contract=off -I "$include" -I "$out" "$here/check_cpu.cpp" -o "$out/check_cpu"
