#!/usr/bin/env bash
# Runs every libFuzzer target of a build (tests/fuzz, KIRARI_FUZZ_LIBFUZZER) from the repository's corpus, four at
# a time: the long campaign of watch.yml, and a few inputs per target in ci.yml's clang-player job, without which
# a target that stops before its first input (two sanitizer runtimes in one program) showed up only at the
# campaign. The corpus is read only: new inputs go into <work>/<target>, the logs into <work>/<target>.log and the
# inputs that break a target into <work>/crashes. Usage: tools/ci/run-fuzz-targets.sh <build folder> <work folder>
# <libFuzzer options...>
#   tools/ci/run-fuzz-targets.sh build/fuzz work -max_total_time=600
set -euo pipefail

build="$(realpath "${1:?build folder expected}")"
work="$(realpath -m "${2:?work folder expected}")"
shift 2
cd "$(dirname "$0")/../.."
# The leaks of third-party libraries, as in the test presets: fontconfig, which libass loads, keeps its own.
export LSAN_OPTIONS="suppressions=$PWD/tools/ci/lsan.supp${LSAN_OPTIONS:+:$LSAN_OPTIONS}"
mkdir -p "$work/crashes"
one() {
  local build="$1" work="$2" target="$3"; shift 3
  mkdir -p "$work/$target"
  "$build/tests/fuzz/kirari_fuzz_$target" "$work/$target" "tests/fuzz/corpus/$target" -rss_limit_mb=4096 -timeout=60 \
    -artifact_prefix="$work/crashes/$target-" -print_final_stats=1 "$@" >"$work/$target.log" 2>&1 && return
  echo "::error::target $target: see its log"
  tail -40 "$work/$target.log"
  return 1
}
export -f one
python3 -I tools/ci/fuzz-targets.py | xargs -P 4 -I{} bash -c 'one "$@"' _ "$build" "$work" {} "$@"
echo "fuzz: every target ran"
