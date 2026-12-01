#!/usr/bin/env bash
# Diagnostic descriptif sous réservation GPU ; aucune décision de qualité FP16.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
test "${1:-}" = --authorized-gpu || { echo "Créneau GPU réservé requis" >&2; exit 2; }
engine="${2:?runtime ncnn ou mnn}"
stem="${3:?tfix, span ou rife}"
precision="${4:?mode de précision}"
runner="${5:?binaire service compilé}"
case "$stem" in
  tfix) fixture=temporalfix-b2;;
  span) fixture=span-c64-b4;;
  rife) fixture=rife425-b4;;
  *) exit 2;;
esac
args=(--fixture "$fixture" --require-gpu --runner "$runner" --device-index 0 --vendor 0x10de
      --device-name "NVIDIA GeForce RTX 4070 Ti" --warmups 3 --reps 10 --timeout 150)
case "$engine" in
  ncnn)
    case "$precision" in
      fp32) model="$here/artifacts/$stem.ncnn.param"; weights="$here/artifacts/$stem.ncnn.bin"
            prior="$here/logs/$stem.ncnn.vulkan.json";;
      fp16-storage|fp16-arithmetic)
        "$py" -B "$here/verify_fp16_weights.py" "$here/artifacts" "$stem" >/dev/null
        model="$here/artifacts/optimize_f16_trial/$stem.flag1.param"
        weights="$here/artifacts/optimize_f16_trial/$stem.flag1.bin"
        prior="$here/logs/$stem.$precision.ncnn.vulkan.json";;
      *) exit 2;;
    esac
    args+=(--weights "$weights" --precision "$precision")
    command=vulkan-ncnn;;
  mnn)
    test "$precision" = fp32 || exit 2
    lib="${6:?libMNN Buffer upstream attestée}"
    test "$(readelf -W -l "$lib" | awk '/GNU_STACK/{print $7}')" = RW
    model="$here/artifacts/mnn-buffer-source/$stem.mnn"
    prior="$here/logs/$stem.mnn-vulkan.audit.json"
    args+=(--audit-library "$lib" --audit-library-sha d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223)
    command=mnn-vulkan;;
  *) exit 2;;
esac
tag=service-diagnostic
if [ "$engine" = ncnn ] && [ "${6:-}" = --schema-v2 ]; then
  # Exception explicite limitée au seul contrôle de schéma v0, pas un rouge qualité.
  test "$stem" = tfix && test "$precision" = fp32
  grep -F "KeyError: 'device_input_bits'" "$here/logs/tfix.ncnn.fp32.service-diagnostic.stderr" >/dev/null
  tag=service-diagnostic-schema-v2
fi
receipt="$here/logs/$stem.$engine.$precision.$tag.json"
error="$here/logs/$stem.$engine.$precision.$tag.stderr"
test ! -e "$receipt" && test ! -e "$error"
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9 || exit 75
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8 || exit 75
set -o noclobber
timeout 180 "$py" -B "$here/probe.py" "$command" "$here/artifacts/$stem.f32.onnx" "$model" \
  "${args[@]}" --diagnostic-receipt "$prior" >"$receipt" 2>"$error"
