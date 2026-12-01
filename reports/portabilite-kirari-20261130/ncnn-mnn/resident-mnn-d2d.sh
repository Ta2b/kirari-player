#!/usr/bin/env bash
# Nouvelle route : restauration GPU→GPU avant chaque appel. Aucun re-jeu de la
# route résidente fautive ; nouveaux reçus, garde FP32 identique.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
scratch=/dev/shm/kirari-mnn-source.1KvvnM
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
test "${1:-}" = --authorized-gpu || exit 2
mode="${2:?audit ou timing}"
stem="${3:?tfix, span ou rife}"
case "$stem" in
  tfix) fixture=temporalfix-b2;;
  span) fixture=span-c64-b4;;
  rife) fixture=rife425-b4;;
  *) exit 2;;
esac
args=(--fixture "$fixture" --require-gpu --d2d-reset --device-index 0 --vendor 0x10de
      --device-name "NVIDIA GeForce RTX 4070 Ti" --timeout 150)
case "$mode" in
  audit)
    runner="$scratch/mnn_vulkan_d2d_audit"
    runner_sha=65866d885e54759d4ffedc332359e67d169030241ecd3733664ee7293588973d
    lib="$scratch/build/libMNN.so"
    lib_sha=49c4a7d56ecdabf69c61c9a5156d8a5e752580dab15e917e23a3d4eba07f659a;;
  timing)
    runner="$scratch/mnn_vulkan_d2d_timing"
    runner_sha=ab32066e30ab2dd0599741a3a2b3769e19affd686f3d32db705b36b276c5ee0a
    lib="$scratch/attested-buffer/libMNN.so"
    lib_sha=d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223
    args+=(--warmups 3 --reps 10 --diagnostic-receipt "$here/logs/$stem.mnn.d2d-reset.audit.json");;
  *) exit 2;;
esac
test "$(sha256sum "$runner" | cut -d' ' -f1)" = "$runner_sha"
test "$(sha256sum "$lib" | cut -d' ' -f1)" = "$lib_sha"
test "$(readelf -W -l "$runner" | awk '/GNU_STACK/{print $7}')" = RW
test "$(readelf -W -l "$lib" | awk '/GNU_STACK/{print $7}')" = RW
receipt="$here/logs/$stem.mnn.d2d-reset.$mode.json"
error="$here/logs/$stem.mnn.d2d-reset.$mode.stderr"
test ! -e "$receipt" && test ! -e "$error"
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9 || exit 75
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8 || exit 75
set -o noclobber
timeout 180 "$py" -B "$here/probe.py" mnn-vulkan "$here/artifacts/$stem.f32.onnx" \
  "$here/artifacts/mnn-buffer-source/$stem.mnn" --runner "$runner" \
  --audit-library "$lib" --audit-library-sha "$lib_sha" "${args[@]}" >"$receipt" 2>"$error"
if test "$mode" = audit; then
  # Deux exécutions GPU, mêmes couches que la qualification unitaire antérieure.
  "$py" -B -c '
import json,sys
old,new=(json.load(open(path)) for path in sys.argv[1:])
assert new["pass"] and old["runtime"]["model_sha256"]==new["runtime"]["model_sha256"]
assert old["input"]==new["input"] and old["oracle"]==new["oracle"]
r=new["runtime"]
assert r["audited_pipelines"]==2 and r["gpu_dispatch_commands"]==2*old["runtime"]["gpu_dispatch_commands"]
assert r["cpu_fallback"] is False and r["host_constant_inputs_at_dispatch"]==0 and r["active_bridge_copy_commands"]==0
' "$here/logs/$stem.mnn-vulkan.audit.json" "$receipt"
fi
