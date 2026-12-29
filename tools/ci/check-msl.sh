#!/usr/bin/env bash
# The Metal sources KosmicKrisp makes of our pipelines, compiled by Apple's Metal compiler: spirv-val does not see
# what only fails in Metal, and the CI machines have no Metal 4 device to create the pipelines on. The driver runs
# on a null device (tools/vk/kosmickrisp_null.sh), with the specialization constants the shipped networks ask for
# and the kernels an M4 Pro takes. macOS only; the models where ctest looks for them (~/kirari/models).
#   tools/ci/check-msl.sh build/macos-release <work folder>
set -euo pipefail
build="${1:?build folder}"
work="${2:?work folder}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
# Xcode 26 ships the Metal compiler separately.
xcrun -sdk macosx metal --version >/dev/null 2>&1 || xcodebuild -downloadComponent MetalToolchain
"$root/tools/vk/kosmickrisp_null.sh" build "$work" >"$work.log" 2>&1 || { tail -60 "$work.log"; exit 1; }
rm -rf "$work/msl"
"$root/tools/vk/kosmickrisp_null.sh" msl "$work" "$build/tests/unit/vk_backend/kirari_vk_backend_tests" "$work/msl"

# The version the driver asks for: Metal 4.
compile_one() {
  xcrun -sdk macosx metal -std=metal4.0 -c "$1" -o "${1%.metal}.air" 2>"${1%.metal}.err" || touch "${1%.metal}.bad"
}
export -f compile_one
find "$work/msl" -name '*.metal' -print0 | xargs -0 -n 1 -P "$(sysctl -n hw.ncpu)" bash -c 'compile_one "$1"' _

status=0
shown=0
while IFS= read -r bad; do
  status=1
  if (( shown < 10 )); then
    echo "::error::$(basename "$bad" .bad): the Metal compiler refuses it"
    head -30 "${bad%.bad}.err"
  fi
  shown=$((shown + 1))
done < <(find "$work/msl" -name '*.bad')
echo "$(find "$work/msl" -name '*.air' | wc -l | tr -d ' ') Metal sources compiled, $shown refused"
exit $status
