#!/usr/bin/env bash
# The Metal sources KosmicKrisp makes of our pipelines, compiled by Apple's compiler down to the machine code of an
# M1 and of an M4 Pro: spirv-val does not see what only fails in Metal, and the CI machines have no Metal 4 device
# to create the pipelines on. The driver runs on a null device (tools/vk/kosmickrisp_null.sh), with the
# specialization constants the shipped networks ask for and the kernels an M4 Pro takes. The registers and the
# spills of each kernel are left in <work folder>/registers.txt (tools/vk/metal_registers.py). macOS only; the
# models where ctest looks for them (~/kirari/models).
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
status=0
"$root/tools/vk/metal_registers.py" --jobs "$(sysctl -n hw.ncpu)" "$work/msl" >"$work/registers.txt" || status=$?
grep -A 12 '^::error::' "$work/registers.txt" | head -80 || true
# The kernels of playback that send the most to memory, for the eye.
grep '^TT|' "$work/registers.txt" | grep 'AUDIT|' | awk -F'spill=' '{ split($2, n, "|"); print n[1] " " $0 }' \
  | sort -rn | head -40 || true
tail -1 "$work/registers.txt"
exit "$status"
