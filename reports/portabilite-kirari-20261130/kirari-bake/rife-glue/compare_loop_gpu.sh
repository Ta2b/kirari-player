#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
  echo 'usage : bash compare_loop_gpu.sh rejeu paquet fixture shaders_originaux shaders_candidats motion|tail sortie' >&2
  exit 2
fi
replay=$1
package=$2
fixture=$3
baseline=$4
candidate=$5
mode=$6
out=$7
args=()
if [[ $mode == motion ]]; then
  checks=({both,times,next,times_cold,next_cold}.{flow,mask}.f16)
elif [[ $mode == tail ]]; then
  args+=(--diagnose-tail)
  checks=(both.{flow.f16,mask.f16,x4.f32,y4.f32,encode-a.f32,encode-b.f32})
else
  exit 2
fi

mkdir -- "$out"
mkdir -- "$out/base" "$out/loop"
timeout -k 3s 75s "$replay" "$package" "$baseline" "$fixture" "$out/base" "${args[@]}" \
  > "$out/base.log" 2>&1
timeout -k 3s 75s "$replay" "$package" "$candidate" "$fixture" "$out/loop" "${args[@]}" \
  > "$out/loop.log" 2>&1
for name in "${checks[@]}"; do
  cmp -- "$out/base/$name" "$out/loop/$name"
  sha256sum "$out/loop/$name"
done > "$out/parite-bit-a-bit.sha256"
printf '%d sorties bit à bit identiques, mode %s\n' "${#checks[@]}" "$mode"
