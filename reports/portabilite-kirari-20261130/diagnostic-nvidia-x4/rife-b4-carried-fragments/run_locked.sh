#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 2 || $1 != --local-authorized ]]; then
  echo 'usage : bash run_locked.sh --local-authorized verify|timing-ac|timing-bc|memcheck|synccheck|racecheck|initcheck' >&2
  exit 2
fi

here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(cd "$here/../../../.." && pwd)
cd "$root"
out=build/kirari-bake/rife425-b4-carried-fragments-v1
fixture=build/kirari-bake/rife-motion-runtime/rife-b4-native-cuda-v1-fixture
sha256sum --strict --status -c "$out/bench.sha256"
(
  cd "$fixture"
  printf '%s  %s\n' 88216305695d84c28bc9bc689a1da23bbebe70b71ed0fce5eca611f5802f20e7 SHA256SUMS |
    sha256sum --status -c -
  sha256sum --strict --status -c SHA256SUMS
)
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -nx 9
exec 8<build/chantier-nvidia/rtx.lock
flock -nx 8
identity=$(nvidia-smi --query-gpu=uuid,driver_version --format=csv,noheader)
test "$identity" = 'GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31, 620.73.04'
case "$2" in
  verify)
    timeout -k 5s 60s "$out/bench" "$fixture"
    ;;
  timing-ac|timing-bc)
    coactive=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
    if [[ -n $coactive ]]; then
      echo 'Contexte CUDA concurrent : mesure refusée.' >&2
      exit 3
    fi
    pair=${2#timing-}
    nvidia-smi --query-gpu=temperature.gpu,power.draw,clocks.sm,clocks.mem --format=csv
    timeout -k 5s 60s "$out/bench" "$fixture" "${pair^^}" 64
    ;;
  memcheck|synccheck|racecheck|initcheck)
    timeout -k 5s 110s /opt/cuda/bin/compute-sanitizer --tool "$2" --error-exitcode 7 "$out/bench" "$fixture"
    ;;
  *)
    exit 2
    ;;
esac
