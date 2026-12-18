#!/usr/bin/env bash
# path::string(): on Windows, the ANSI code page, and an exception on a Japanese name. A path is written by
# core::to_utf8 and read by core::path_from_utf8 (src/core/utf8_path.h). The remaining calls under src/ can
# only go down: lower kMax when some are removed.
set -euo pipefail
cd "$(dirname "$0")/../.."
# Calls, not lines (two on a line count as two), and generic_string() with string(): on Windows, both go
# through the ANSI code page. native() stays free: it returns the wstring onnx/utf8.cpp converts itself.
readonly kMax=21
readonly pattern='\.(generic_)?string\(\)'
count="$({ git grep -h -o -E "$pattern" -- 'src/*.cpp' 'src/*.h' || true; } | wc -l)"
if ((count > kMax)); then
  echo "path::string() : $count appels dans src/, $kMax au plus ; écrire core::to_utf8(chemin) (src/core/utf8_path.h)" >&2
  git grep -n -E "$pattern" -- 'src/*.cpp' 'src/*.h' | tail -n "$((count - kMax))" >&2
  exit 1
fi
echo "path::string() : $count appels (au plus $kMax)"
