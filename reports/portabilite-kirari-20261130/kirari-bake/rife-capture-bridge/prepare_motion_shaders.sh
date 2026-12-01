#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 ]]; then
  echo "usage : prepare_motion_shaders.sh SORTIE ENTRY_DIR GLUE_SPV FINISH_SPV" >&2
  exit 2
fi

out=$1
entry=$2
tmp=$(mktemp -d --tmpdir 'kirari-ncnn-push.XXXXXX')
trap 'rm -f -- "$tmp/module.spvasm"; rmdir -- "$tmp"' EXIT
mkdir -- "$out"
cp -- "$entry/pair_rgb_to_f32.spv" "$entry/rife_entry_ncnn_f32.spv" "$out/"

reflect_push() {
  local source=$1 struct_name=$2 destination=$3
  spirv-dis --raw-id "$source" -o "$tmp/module.spvasm"
  # NCNN 20261020 reconnaît le type des push constants par son OpName.
  test "$(grep -cE "OpName %[0-9]+ \"$struct_name\"$" "$tmp/module.spvasm")" = 1
  sed -i -E "s/(OpName %[0-9]+ )\"$struct_name\"$/\1\"parameter\"/" "$tmp/module.spvasm"
  spirv-as --target-env spv1.4 --preserve-numeric-ids "$tmp/module.spvasm" -o "$destination"
  spirv-val --target-env vulkan1.2 "$destination"
}

reflect_push "$3" GlueParams_std430 "$out/glue-1-storage.spv"
reflect_push "$4" Params_std430 "$out/finish-motion-x32-y32.spv"
