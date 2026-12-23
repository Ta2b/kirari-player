#!/usr/bin/env bash
# A local variable of a test that hides a constant of its file or of its namespace: MSVC refuses it (C4459, /W4
# /WX), g++ -Wshadow says nothing about it, so that only the Windows job saw it. clang's -Wshadow does. In src/,
# clang-tidy-src.sh already reports it (clang-diagnostic-shadow). clang-tidy reads compile_commands.json itself;
# every other warning is off, the tests are not held to the rules of .clang-tidy. It refuses to run without a
# check of its own: a semicolon that empties an if or a loop, as wrong in a test as elsewhere.
# The files are chosen by compiled-sources.sh, about 2 s of processor time each: KIRARI_TIDY_BASE=origin/main
# for the changes of a branch alone. Usage: tools/ci/check-shadow.sh <build folder> [clang-tidy executable]
set -euo pipefail

build=${1:?build folder expected}
tidy=${2:-clang-tidy-20}
cd "$(git rev-parse --show-toplevel)"

list=$(mktemp)
trap 'rm -f "$list"' EXIT
tools/ci/compiled-sources.sh "$build" tests > "$list"
xargs -0 -r -n1 -P"$(getconf _NPROCESSORS_ONLN)" "$tidy" -p "$build" --quiet --header-filter='/(src|tests)/' \
  --checks='-*,clang-diagnostic-shadow,bugprone-suspicious-semicolon' --warnings-as-errors='*' \
  --extra-arg=-Wno-everything --extra-arg=-Wshadow < "$list"
