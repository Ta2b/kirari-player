#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo 'usage : bash stage_loop.sh shaders_originaux glue_boucle_brut.spv shaders_candidats' >&2
  exit 2
fi
original=$(realpath -- "$1")
candidate=$2
out=$3
mkdir -- "$out"
tmp=$(mktemp)
trap 'rm -f -- "$tmp"' EXIT

for name in pair_rgb_to_f32 rife_entry_ncnn_f32 finish-motion-x32-y32; do
  test -f "$original/$name.spv"
  ln -s -- "$original/$name.spv" "$out/$name.spv"
done
test -f "$original/glue-1-storage.spv"
spirv-dis --raw-id "$candidate" -o "$tmp"
test "$(grep -cE 'OpName %[0-9]+ "GlueParams_std430"$' "$tmp")" = 1
grep -q 'OpLoopMerge .* DontUnroll' "$tmp"
sed -i -E 's/(OpName %[0-9]+ )"GlueParams_std430"$/\1"parameter"/' "$tmp"
spirv-as --target-env spv1.4 --preserve-numeric-ids "$tmp" -o "$out/glue-1-storage.spv"
spirv-val --target-env vulkan1.2 "$out/glue-1-storage.spv"
sha256sum "$original/glue-1-storage.spv" "$out/glue-1-storage.spv"
