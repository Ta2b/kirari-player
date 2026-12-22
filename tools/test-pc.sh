#!/usr/bin/env bash
# The reproducible verdict on the NVIDIA PC (CachyOS): the whole suite, then the hidden tests on the real card
# and the installed models (labels nvidia|gpu|models), a JUnit report, and a skipped hardware test counts as a
# failure. To run before each tag; the result is attached to the release.
#   tools/test-pc.sh            builds linux-prefix-cuda (sm_89), then tests.
# Prerequisites: KIRARI_DEPS_PREFIX, KIRARI_MODELS_DIR (the rife/ folder tools/release/fetch-models.sh fills).
# KIRARI_MODELS_DIR is a CMake cache variable, not an environment one: it is passed here, with the folders
# derived from it that an already configured build would otherwise keep (TemporalFix and GMFSS follow the
# neighbours).
set -euo pipefail
cd "$(dirname "$0")/.."
models="${KIRARI_MODELS_DIR:?KIRARI_MODELS_DIR: the rife/ folder of tools/release/fetch-models.sh}"
[ -d "$models" ] || { echo "test-pc: $models is not a folder" >&2; exit 1; }
gmfss="$models"
[ -f "$models/gmfss_fortuna_union_pair.onnx" ] || [ ! -d "$(dirname "$models")/gmfss" ] || gmfss="$(dirname "$models")/gmfss"
cmake --preset linux-prefix-cuda -DKIRARI_HARDWARE_TESTS_STRICT=ON -DKIRARI_MODELS_DIR="$models" \
  -DKIRARI_RIFE_MODEL_DIR="$models" -DKIRARI_DRBA_MODEL_DIR="$models" -DKIRARI_GMFSS_MODEL_DIR="$gmfss" \
  -DKIRARI_TFIX_MODEL_DIR="$(dirname "$models")/temporalfix"
cmake --build --preset linux-prefix-cuda
tools/ci/check-hardware-tests.sh --cases build/linux-prefix-cuda
junit="build/linux-prefix-cuda/junit-pc.xml"
status=0
ctest --preset linux-prefix-cuda --output-junit "$PWD/$junit" || status=$?
ctest --preset linux-prefix-cuda-hardware --output-junit "$PWD/build/linux-prefix-cuda/junit-pc-hardware.xml" || status=$?
# No skipped hardware test: a missing driver or a wrong models path does not pass for a success.
hardware_junit="build/linux-prefix-cuda/junit-pc-hardware.xml"
# A report that was not written counts no skip: without it, nothing says the hardware tests ran.
if ! grep -q '<testsuite' "$hardware_junit" 2>/dev/null; then
  echo "test-pc: failed, no hardware JUnit report ($hardware_junit)" >&2
  exit 1
fi
skipped="$(grep -c '<skipped' "$hardware_junit" || true)"
echo "hardware tests skipped: $skipped"
if [ "$skipped" -gt 0 ] || [ "$status" -ne 0 ]; then
  echo "test-pc: failed (ctest status $status, $skipped skipped)" >&2
  exit 1
fi
echo "test-pc: green. JUnit: $junit"
