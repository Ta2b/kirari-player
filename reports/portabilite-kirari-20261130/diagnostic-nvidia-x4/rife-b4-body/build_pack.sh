#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo 'usage : bash build_pack.sh chemin/slangc entêtes_slang répertoire_sortie' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
include=$2
out=$3
mkdir -p -- "$out"
"$slangc" "$here/pack_head.slang" -target spirv -profile spirv_1_5 -fp-mode precise -DKIRARI_PACK_CPU=0 -entry main -o "$out/pack_head_raw.spv"
spirv-val --target-env vulkan1.2 "$out/pack_head_raw.spv"
spirv-dis --raw-id "$out/pack_head_raw.spv" -o "$out/pack_head_raw.spvasm"
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Float16$/d' "$out/pack_head_raw.spvasm" > "$out/pack_head.spvasm"
grep -q 'OpCapability StorageBuffer16BitAccess$' "$out/pack_head.spvasm"
grep -q 'FPRoundingMode RTE$' "$out/pack_head.spvasm"
spirv-as --target-env spv1.5 --preserve-numeric-ids "$out/pack_head.spvasm" -o "$out/pack_head.spv"
spirv-val --target-env vulkan1.2 "$out/pack_head.spv"

"$slangc" "$here/pack_head.slang" -target cpp -fp-mode precise -DKIRARI_PACK_CPU=1 -entry main \
  -o "$out/pack_head.raw.cpp"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

out = Path(sys.argv[1])
source = (out / "pack_head.raw.cpp").read_text()
marker = "#ifdef SLANG_PRELUDE_NAMESPACE\nusing namespace SLANG_PRELUDE_NAMESPACE;\n#endif"
if source.count(marker) != 1:
    raise SystemExit("prélude C++ Slang différent")
(out / "pack_head.generated.cpp").write_text('#include "slang-cpp-prelude.h"\n' + marker + source.split(marker)[1])
PY
c++ -O3 -std=c++23 -ffp-contract=off -Wall -Wextra -Wpedantic -Werror \
  -isystem "$include" -I "$out" "$here/check_pack_cpu.cpp" -o "$out/check_pack_cpu"
"$out/check_pack_cpu"
