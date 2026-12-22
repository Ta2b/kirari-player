#!/usr/bin/env bash
# path::string(): on Windows, the ANSI code page, and an exception on a Japanese name. A path is written by
# core::to_utf8 and read by core::path_from_utf8 (src/core/utf8_path.h). The remaining calls under src/ can
# only go down: a count under kMax fails too, until kMax is lowered to it (a ceiling left high let 14 calls
# come back unseen).
set -euo pipefail
cd "$(dirname "$0")/../.."
# Calls, not lines (two on a line count as two), through . or ->, and generic_string() with string(): on
# Windows, both go through the ANSI code page. native() stays free: it returns the wstring core/ansi_path.cpp
# converts itself.
readonly kMax=6
readonly pattern='(\.|->)(generic_)?string\(\)'
count="$({ git grep -h -o -E "$pattern" -- 'src/*.cpp' 'src/*.h' || true; } | wc -l)"
if ((count > kMax)); then
  echo "path::string(): $count calls in src/, at most $kMax; write core::to_utf8(path) (src/core/utf8_path.h)" >&2
  git grep -n -E "$pattern" -- 'src/*.cpp' 'src/*.h' | tail -n "$((count - kMax))" >&2
  exit 1
fi
if ((count < kMax)); then
  echo "path::string(): $count calls in src/, fewer than kMax=$kMax: lower kMax to $count in $0" >&2
  exit 1
fi
echo "path::string(): $count calls (at most $kMax)"
