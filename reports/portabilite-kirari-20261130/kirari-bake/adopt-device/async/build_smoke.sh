#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 5 ]]; then
  echo 'usage : bash build_smoke.sh build_privé sdk_ncnn build_kirari dépendances chemin/slangc' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
bake=$(cd -- "$here/../.." && pwd)
root=$(cd -- "$bake/../../.." && pwd)
out=$(cd -- "$1" && pwd)
sdk=$2
kirari=$3/src
deps=$4
slangc=$5

python3 -B - "$bake/zero_copy_probe.cpp" "$out/zero_copy_fixture.inc" <<'PY'
from pathlib import Path
import sys

source = Path(sys.argv[1]).read_text()
prefix, marker, _ = source.partition("\nvoid run(const ncnn::VulkanDevice*")
if not marker:
    raise SystemExit("structure différente de zero_copy_probe.cpp")
Path(sys.argv[2]).write_text(prefix + "\n}  // namespace\n")
PY

"$slangc" "$bake/zero_copy_stage.slang" -target spirv -profile spirv_1_3 -entry main \
  -o "$out/zero_copy_stage.spv"
spirv-val --target-env vulkan1.1 "$out/zero_copy_stage.spv"

c++ -std=c++23 -O2 -Wall -Wextra -Werror -I "$root/src" -isystem "$deps/include" \
  -DVK_NO_PROTOTYPES -DSPDLOG_COMPILED_LIB -DSPDLOG_USE_STD_FORMAT \
  -Wno-missing-field-initializers -c "$bake/kirari_context_probe.cpp" -o "$out/kirari_context_probe.o"
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -I "$root/src" -I "$out" -I "$out/include" -isystem "$sdk/include" -isystem "$sdk/include/ncnn" \
  "$here/smoke_gpu.cpp" "$out/kirari_context_probe.o" \
  "$kirari/gpu/vulkan/compute/libkirari_vk_compute.a" "$kirari/core/libkirari_core_log.a" \
  "$kirari/core/libkirari_core_os.a" "$deps/lib/libspdlog.a" \
  -L "$out" -Wl,-rpath,"$out" -lncnn -ldl -pthread -o "$out/smoke_gpu"
"$out/smoke_gpu" "$out/zero_copy_stage.spv" --verify-spv
