#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo 'usage : bash build.sh chemin/slangc répertoire_entêtes_slang chemin/python répertoire_sortie' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
include_dir=$2
python=$3
out=$4
sample_loop=${KIRARI_GLUE_SAMPLE_LOOP:-0}

for mode in 0 1; do
  cpu_dir="$out/cpu-$mode"
  mkdir -p -- "$cpu_dir"
  "$slangc" "$here/rife_glue.slang" -target spirv -profile spirv_1_4 -fp-mode precise -entry main \
    "-DKIRARI_NCNN_F32=$mode" "-DKIRARI_GLUE_SAMPLE_LOOP=$sample_loop" -o "$out/glue-$mode.spv"
  spirv-val --target-env vulkan1.2 "$out/glue-$mode.spv"
  spirv-dis "$out/glue-$mode.spv" -o "$out/glue-$mode.spvasm"

  "$slangc" "$here/rife_glue.slang" -target cpp -fp-mode precise -entry main \
    "-DKIRARI_NCNN_F32=$mode" "-DKIRARI_GLUE_SAMPLE_LOOP=$sample_loop" \
    -o "$cpu_dir/glue-raw.cpp" > "$cpu_dir/slang.log" 2>&1
  "$python" - "$cpu_dir" <<'PY'
from pathlib import Path
import sys

folder = Path(sys.argv[1])
source = (folder / "glue-raw.cpp").read_text()
marker = "#ifdef SLANG_PRELUDE_NAMESPACE\nusing namespace SLANG_PRELUDE_NAMESPACE;\n#endif"
if source.count(marker) != 1 or not source.startswith("#ifndef SLANG_CPP_PRELUDE_H\n"):
    raise SystemExit("Prélude C++ Slang différent")
# Les en-têtes système embarqués dans le paquet Slang sont remplacés par
# le prélude installé. Le corps C++ du shader reste celui émis par Slang.
(folder / "glue-cpu.cpp").write_text('#include "slang-cpp-prelude.h"\n' + marker + source.split(marker)[1])
PY
  "${CXX:-clang++}" -O2 -DNDEBUG -ffp-contract=off -std=c++20 -shared -fPIC \
    "-DKIRARI_NCNN_F32=$mode" -I"$cpu_dir" -I"$include_dir" "$here/cpu_entry.cpp" -o "$cpu_dir/glue.so"
done

# La variante NCNN utilise des entiers 16 bits seulement pour lire l'entrée
# StorageBuffer et les étendre en uint32. spirv-val vérifie le profil réduit.
sed -e 's/OpCapability UniformAndStorageBuffer16BitAccess$/OpCapability StorageBuffer16BitAccess/' \
    -e '/^[[:space:]]*OpCapability Int16$/d' "$out/glue-1.spvasm" > "$out/glue-1-storage.spvasm"
spirv-as --target-env spv1.4 "$out/glue-1-storage.spvasm" -o "$out/glue-1-storage.spv"
spirv-val --target-env vulkan1.2 "$out/glue-1-storage.spv"

"$python" - "$out" <<'PY'
from pathlib import Path
import re
import sys

root = Path(sys.argv[1])
for name in ("glue-0.spvasm", "glue-1-storage.spvasm"):
    code = (root / name).read_text()
    bindings = dict(re.findall(r"OpDecorate %(\w+) Binding (\d+)", code))
    expected = ("pair_input", "encode_a", "encode_b", "y0", "y1", "y2", "y3", "output_x")
    offsets = [(int(field), int(offset)) for field, offset in
               re.findall(r"OpMemberDecorate %GlueParams_std430 (\d+) Offset (\d+)", code)]
    if bindings != {value: str(index) for index, value in enumerate(expected)}:
        raise SystemExit(f"Liaisons SPIR-V différentes : {name}")
    if offsets != [(index, 4 * index) for index in range(22)]:
        raise SystemExit(f"Offsets SPIR-V différents : {name}")
    if " NoContraction" not in code:
        raise SystemExit(f"Décorations NoContraction absentes : {name}")
    if name == "glue-1-storage.spvasm":
        caps = set(re.findall(r"OpCapability (\w+)", code))
        if caps != {"Shader", "StorageBuffer16BitAccess"}:
            raise SystemExit(f"Capacités SPIR-V différentes : {caps}")
PY

"$python" -B "$here/check_cpu.py" "$out/cpu-0/glue.so" "$out/cpu-1/glue.so" > "$out/verify-cpu.json"
