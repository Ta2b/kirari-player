#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo 'usage : bash check_cpu.sh chemin/slangc entêtes_slang répertoire_sortie fixture' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
slangc=$1
include=$2
out=$3
fixture=$4
mkdir -p -- "$out"
python3 -B - "$here/b4_native_head.slang" "$out/b4_cpu.slang" <<'PY'
from pathlib import Path
import re
import sys

source = Path(sys.argv[1]).read_text()
for dest, index in (("output_flow", "index"), ("output_mask", "pixel")):
    pattern = rf"    let destination = &{dest}\[{index}\];\n    spirv_asm \{{.*?\n    \}};"
    source, count = re.subn(pattern, f"    {dest}[{index}] = half(value);", source, flags=re.S)
    if count != 1:
        raise SystemExit("stockage SPIR-V différent")
Path(sys.argv[2]).write_text(source)
PY
"$slangc" "$out/b4_cpu.slang" -target cpp -fp-mode precise -DB4_COOP=0 -entry main \
  -o "$out/b4_cpu.raw.cpp" > "$out/slang-cpu.log" 2>&1
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

out = Path(sys.argv[1])
source = (out / "b4_cpu.raw.cpp").read_text()
marker = "#ifdef SLANG_PRELUDE_NAMESPACE\nusing namespace SLANG_PRELUDE_NAMESPACE;\n#endif"
if source.count(marker) != 1:
    raise SystemExit("prélude C++ Slang différent")
(out / "b4_cpu.generated.cpp").write_text('#include "slang-cpp-prelude.h"\n' + marker + source.split(marker)[1])
PY
c++ -O3 -std=c++23 -ffp-contract=off -I "$include" -I "$out" "$here/check_cpu.cpp" -o "$out/check_cpu"
"$out/check_cpu" "$fixture"
