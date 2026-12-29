#!/usr/bin/env bash
# KosmicKrisp on a null Metal device: the driver the macOS package ships, with its patches, but every Metal object
# is an empty one and nothing runs. It takes a pipeline as on an "Apple M4 Pro" and writes the Metal source it
# makes of it, on Linux as on a Mac without Metal 4: enough to read what Apple's compiler gets, count the loops
# and the sums left in thread memory, and compile it (tools/ci/check-msl.sh). Results of a dispatch are zeros.
#
#   tools/vk/kosmickrisp_null.sh build <folder>            clones Mesa in <folder> and builds it
#   tools/vk/kosmickrisp_null.sh msl <folder> <tests> <out>  the pipelines of the playback networks and of the
#                                                          fused engines, one file per distinct Metal source
#   <tests>: kirari_vk_backend_tests. The models come from KIRARI_RIFE_MODEL_DIR, as in ctest.
#
# Linux needs LLVM, libclc and the SPIR-V translator (llvm-18-dev, libclang-18-dev, libclc-18-dev,
# libllvmspirvlib-18-dev), meson and Python's mako and yaml; macOS what macos-from-source.sh installs.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
usage() { sed -n '7,10p' "$0" >&2; exit 2; }
action="${1:-}"
folder="${2:-}"
[[ -n "$folder" ]] || usage
mkdir -p "$folder"
folder="$(cd "$folder" && pwd)"

build() {
  local url ref commit
  read -r _ url ref commit < <(sed -n 's/^ *"\(mesa .*\)"$/\1/p' "$ROOT/tools/deps/macos-from-source.sh")
  echo "== $ref, null device"
  if [[ "$(git -C "$folder/mesa" rev-parse HEAD 2>/dev/null)" != "$commit" ]]; then
    rm -rf "$folder/mesa"
    git init -q "$folder/mesa"
    git -C "$folder/mesa" fetch -q --depth 1 "$url" "$commit"
    git -C "$folder/mesa" checkout -q FETCH_HEAD
  fi
  git -C "$folder/mesa" checkout -q .
  rm -f "$folder/mesa/src/kosmickrisp/bridge/stubs/null_object.h"
  git -C "$folder/mesa" apply "$ROOT"/tools/deps/mesa/0*.patch "$ROOT/tools/vk/kosmickrisp_null.patch"
  local options=(--buildtype=release -Dvulkan-drivers=kosmickrisp -Dgallium-drivers= -Dopengl=false
    -Dzstd=disabled -Dllvm=enabled)
  if [[ "$(uname -s)" == Darwin ]]; then
    python3 -m venv "$folder/venv"
    "$folder/venv/bin/pip" install --quiet mako packaging pyyaml
    PATH="$folder/venv/bin:$(brew --prefix llvm)/bin:$(brew --prefix bison)/bin:$PATH"
    export CC=/usr/bin/clang CXX=/usr/bin/clang++ OBJC=/usr/bin/clang
    options+=(-Dplatforms=macos --prefer-static)
  else
    options+=(-Dplatforms= -Dglx=disabled -Degl=disabled -Dgbm=disabled)
  fi
  [[ -f "$folder/build/build.ninja" ]] || meson setup "$folder/build" "$folder/mesa" "${options[@]}"
  meson compile -C "$folder/build"
}

msl() {
  local tests="$1" out="$2" icd
  icd="$(ls "$folder"/build/src/kosmickrisp/vulkan/kosmickrisp_mesa_devenv_icd.*.json)"
  mkdir -p "$out"
  export VK_DRIVER_FILES="$icd" MESA_KK_DEBUG=msl MESA_SHADER_CACHE_DISABLE=true
  export KIRARI_TEST_VULKAN_VALIDATION=off
  # The generic kernels as the networks take them; then the tests that open the fused engines, in four parts.
  # These compare results, which are zeros here: only their pipelines count, not their verdict.
  local fused='~[no_device]~[conv]~[net]~[.]' part pids=()
  # Both outputs in one file: the AUDIT line of a pipeline follows its Metal source, and names it in index.txt.
  "$tests" '[.isa_audit]' >"$out/audit.log" 2>&1 &
  pids+=($!)
  # One order for the four parts, without which they overlap and leave tests out. The duration line of a test
  # follows its sources, and names them in index.txt.
  for part in 0 1 2 3; do
    "$tests" "$fused" --order lex --shard-count 4 --shard-index "$part" --durations yes --out %stderr \
      >"$out/fused$part.txt" 2>"$out/fused$part.log" &
    pids+=($!)
  done
  local pid status
  for pid in "${pids[@]}"; do
    status=0
    wait "$pid" || status=$?
    # Above 128: a signal, hence the driver or the kernel's compilation, not a comparison.
    if (( status > 128 )); then
      echo "a run of $(basename "$tests") ended on signal $((status - 128))" >&2
      return 1
    fi
  done
  if ! grep -q '^AUDIT|' "$out/audit.log"; then
    echo "the audit of the playback networks compiled nothing (models?):" >&2
    tail -20 "$out/audit.log" >&2
    return 1
  fi
  python3 "$ROOT/tools/vk/split_msl.py" "$out" "$out"/*.log
}

case "$action" in
  build) build ;;
  msl) [[ $# -eq 4 ]] || usage; msl "$3" "$4" ;;
  *) usage ;;
esac
