#!/usr/bin/env bash
# clang-tidy on the src/ files the given configuration compiles, chosen by compiled-sources.sh (KIRARI_TIDY_BASE,
# KIRARI_TIDY_ONLY, KIRARI_TIDY_SHARD). Usage: tools/ci/clang-tidy-src.sh <build folder> [clang-tidy executable]
set -euo pipefail

build=${1:?build folder expected}
tidy=${2:-clang-tidy-20}
cd "$(git rev-parse --show-toplevel)"

list=$(mktemp)
trap 'rm -f "$list"' EXIT
tools/ci/compiled-sources.sh "$build" src > "$list"

# A Homebrew clang-tidy does not know Xcode's SDK: without it, <cstddef> is missing and each declaration is
# misread (functions taken for variables).
extra=()
if [[ "$(uname -s)" == Darwin ]]; then
  extra=(--extra-arg="-isysroot$(xcrun --show-sdk-path)")
fi
xargs -0 -r -n1 -P"$(getconf _NPROCESSORS_ONLN)" "$tidy" -p "$build" --quiet ${extra[@]+"${extra[@]}"} < "$list"
