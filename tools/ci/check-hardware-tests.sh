#!/usr/bin/env bash
# The hidden "nvidia" tests (CUDA ring, SPAN FP8, fused RIFE and DistilDRBA, NVDEC) are registered by the
# configuration (KIRARI_HARDWARE_TESTS), not by the card: a CUDA build without a card can therefore check it.
# Without this guard, a preset that forgets the option leaves "ctest" green on the PC with zero hardware
# tests. Usage: tools/ci/check-hardware-tests.sh <build folder> [minimum]
set -euo pipefail
build="${1:?dossier de construction}"
minimum="${2:-6}"
count="$(ctest --test-dir "$build" -N -L nvidia | sed -n 's/^Total Tests: *//p')"
count="${count:-0}"
if (( count < minimum )); then
  echo "::error::$count test(s) étiqueté(s) nvidia dans $build, au moins $minimum attendus (KIRARI_HARDWARE_TESTS éteint ?)"
  exit 1
fi
echo "tests matériels enregistrés : $count"
