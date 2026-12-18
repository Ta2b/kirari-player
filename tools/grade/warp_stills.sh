#!/usr/bin/env bash
# The 256 × 256 crops of the eighteen shots of data/calibration/calibration.mkv (two per shot: the centre and
# the top left quarter), as raw 8-bit RGB one after the other, for the measurement "grade before the warp on
# the calibration shots" (tests/unit/render/grade_before_warp_test.cpp, [.mesure]).
set -euo pipefail
here="$(cd "$(dirname "$0")/../.." && pwd)"
out="${1:-$(dirname "$(mktemp -u)")/kirari-warp-stills.rgb}"
: >"$out"
for plan in $(seq 0 17); do
  at=$((plan * 6 + 3))
  for crop in "256:256:832:412" "256:256:480:270"; do
    ffmpeg -v error -ss "$at" -i "$here/data/calibration/calibration.mkv" -frames:v 1 \
      -vf "scale=in_range=limited:out_range=full,format=rgb24,crop=$crop" -f rawvideo - >>"$out"
  done
done
echo "$out : $(($(stat -c %s "$out") / 196608)) découpes"
