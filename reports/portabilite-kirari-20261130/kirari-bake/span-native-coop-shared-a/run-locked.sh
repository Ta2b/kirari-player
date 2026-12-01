#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 2 && $# != 6 ]] || [[ $1 != --local-authorized ]]; then
  echo 'usage : bash run-locked.sh --local-authorized query | --local-authorized replay scalaire|n16|sg2|sg4 PROFIL SORTIE MESURES' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(cd -- "$here/../../../.." && pwd)
cd "$repo"
out=build/kirari-bake/span-native-coop-shared-a
test -x "$out/span_coop_shared_a_vulkan"
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
identity=$(nvidia-smi --query-gpu=uuid,driver_version --format=csv,noheader)
test "$identity" = 'GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31, 620.73.04'
if [[ $2 == query && $# == 2 ]]; then
  exec timeout -k 5s 45s "$out/span_coop_shared_a_vulkan" --query-local-authorized
fi
if [[ $2 != replay || $# != 6 ]]; then exit 2; fi
case "$3" in
  scalaire) package=build/kirari-bake/span-native-graph/package-v2 ;;
  n16) package=build/kirari-bake/span-native-coop/package-n16 ;;
  sg2|sg4) package="$out/package-$3" ;;
  *) exit 2 ;;
esac
coactive=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
if [[ -n $coactive ]]; then
  echo 'Contexte CUDA concurrent : mesure refusée.' >&2
  exit 3
fi
nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv
mode=--local-authorized
if [[ $4 == captured ]]; then mode=--captured-local-authorized; fi
exec timeout -k 5s 75s "$out/span_coop_shared_a_vulkan" "$package" "$4" "$mode" "$5" "$6"
