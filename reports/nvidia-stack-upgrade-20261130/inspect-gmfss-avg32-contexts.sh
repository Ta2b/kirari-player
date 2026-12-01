#!/usr/bin/env bash
# Inspecte les plans avg32 par le même format contextualisé que la garde de Kirari.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
base="$root/build/chantier-nvidia/upgrade-11.5-20261130"
runtime="$base/runtime-exact"
inc="$root/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63/include"
source="$root/reports/nvidia-stack-upgrade-20261130/gmfss-inspector/context-inspector.cpp"
out="$base/gmfss-avg32-context-inspector"
[[ $# == 0 ]]

exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for program in kirari trtexec nvcc trt_fusion_run-; do
  code=0; pgrep -x "$program" >/dev/null || code=$?
  [[ $code == 1 ]] || exit 75
done
mkdir -- "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/run.exit"' EXIT
sha256sum --strict -c "$base/gmfss-wheel-fresh-stock-b/runtime.sha256" > "$out/runtime-check.log"
args=(-std=c++20 -O2 -Wall -Wextra -Werror -isystem "$inc" -isystem /opt/cuda/include
      "$source" -L "$runtime" -l:libnvinfer.so.11 "-Wl,-rpath,$runtime" -o "$out/inspect")
printf '%q ' c++ "${args[@]}" > "$out/compile.argv"
printf '\n' >> "$out/compile.argv"
c++ "${args[@]}" > "$out/compile.log" 2>&1
sha256sum "$source" "$out/inspect" > "$out/compile.sha256"

seeded="$base/gmfss-wheel-seeded-strict"
b="$base/gmfss-wheel-cold-avg32-b"
c="$base/gmfss-wheel-cold-avg32-c"
d="$base/gmfss-wheel-cold-avg32-d"
sha256sum --strict -c "$seeded/output.sha256" > "$out/seeded-check.log"
sha256sum --strict -c "$b/diagnostic-parity/output.sha256" > "$out/b-check.log"
sha256sum --strict -c "$c/output.sha256" > "$out/c-check.log"
sha256sum --strict -c "$d/output.sha256" > "$out/d-check.log"
paths=("$seeded" "$b" "$c" "$d")
labels=(certified b c d)
for i in "${!labels[@]}"; do
  tag=${labels[i]}
  LD_LIBRARY_PATH="$runtime:/opt/cuda/lib64" LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-$tag" \
    timeout -k 5s 60s "$out/inspect" "${paths[i]}/final.engine" \
    > "$out/$tag.context.json" 2> "$out/$tag.context.log"
  jq -e '(.Layers | length) > 0' "$out/$tag.context.json" >/dev/null
  rg -q -F "calling init: $runtime/libnvinfer.so.11" "$out"/loader-"$tag".*
done
printf '%s  %s\n' 8220f07aeca185dd1d2d36c348d9b7c911c38e7e36d4f9e281937ae9461993b9 \
  "$out/certified.context.json" | sha256sum --strict -c -
sha256sum "$out"/*.context.json > "$out/context.sha256"
