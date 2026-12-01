#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo 'usage : bash check_frontier_cpu.sh chemin/slangc entêtes_slang sdk_ncnn répertoire_sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
slang=$1
slang_include=$2
sdk=$3
out=$4
mkdir -p -- "$out"
"$slang" "$here/verify_frontier.slang" -target cpp -fp-mode precise -entry main -o "$out/verify-frontier.raw.cpp"
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys
out = Path(sys.argv[1])
raw = (out / "verify-frontier.raw.cpp").read_text()
marker = "#ifdef SLANG_PRELUDE_NAMESPACE\nusing namespace SLANG_PRELUDE_NAMESPACE;\n#endif"
if raw.count(marker) != 1:
    raise SystemExit("prélude inattendu")
(out / "verify-frontier.generated.cpp").write_text('#include "slang-cpp-prelude.h"\n' + marker + raw.split(marker)[1])
PY
c++ -O3 -std=c++23 -ffp-contract=off -I "$slang_include" -I "$out" \
  -isystem "$sdk/include" "$here/check_frontier_cpu.cpp" -L "$sdk/lib" -Wl,-rpath,"$sdk/lib" -lncnn \
  -o "$out/check_frontier_cpu"
"$out/check_frontier_cpu" "$out/glue65-ncnn-coop.spv"
