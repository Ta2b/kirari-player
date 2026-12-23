#!/usr/bin/env bash
# The hidden "nvidia" tests (CUDA ring, SPAN FP8, fused RIFE and DistilDRBA, NVDEC) are registered by the
# configuration (KIRARI_HARDWARE_TESTS), not by the card: a CUDA build without a card can therefore check it.
# Without this guard, a preset that forgets the option leaves "ctest" green on the PC with zero hardware
# tests. The parity is checked down to its Catch2 cases: an empty "[parity]" spec lists zero cases and exits
# 0, so a lost tag would leave "ctest -L parity" registered and judging nothing.
# Usage: tools/ci/check-hardware-tests.sh [--cases] <build folder> [minimum]
#   --cases: also count the [parity] cases (runs the test executables with --list-tests, no card needed).
set -euo pipefail
cases_too=0
if [[ "${1:-}" == "--cases" ]]; then
  cases_too=1
  shift
fi
build="${1:?build folder}"
minimum="${2:-6}"
count="$(ctest --test-dir "$build" -N -L nvidia | sed -n 's/^Total Tests: *//p')"
count="${count:-0}"
if (( count < minimum )); then
  echo "::error::$count test(s) labelled nvidia in $build, at least $minimum expected (KIRARI_HARDWARE_TESTS off?)"
  exit 1
fi
echo "registered hardware tests: $count"

# Floors of the parity: ctest entries, then [parity] cases per executable (hidden ones included). They only go
# up; lowering one needs a reason in the commit. A floor left under 90 % of the count, as in check-skips.sh, no
# longer sees a file of cases go: it is refused too.
parity="$(ctest --test-dir "$build" -N -L parity | sed -n 's/^Total Tests: *//p')"
if (( ${parity:-0} < 2 )); then
  echo "::error::${parity:-0} test(s) labelled parity in $build, at least 2 expected (native nodes, native span)"
  exit 1
fi
(( cases_too )) || exit 0
status=0
while read -r executable floor; do
  path="$build/tests/unit/$executable"
  if [[ ! -x "$path" ]]; then
    echo "::error::$path is missing: the parity cannot be counted"
    status=1
    continue
  fi
  cases="$("$path" "[parity]" --list-tests --verbosity quiet | grep -c . || true)"
  if (( cases < floor )); then
    echo "::error::$executable: $cases [parity] case(s), at least $floor expected (tag lost or case removed)"
    status=1
  elif (( floor * 100 < cases * 90 )); then
    echo "::error::$executable: the floor $floor is under 90 % of its $cases [parity] cases: raise it to $cases (tools/ci/check-hardware-tests.sh)"
    status=1
  else
    echo "parity cases of $executable: $cases (floor $floor)"
  fi
done <<'FLOORS'
backend_cuda/kirari_backend_cuda_tests 47
backend_span_fp16_kernels/kirari_span_native_kernel_tests 9
FLOORS
exit "$status"
