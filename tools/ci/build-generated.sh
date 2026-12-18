#!/usr/bin/env bash
# Builds in a Ninja build folder only the generated files the compiler reads (headers, .inc, GLSL header of
# the kernels, wayland-scanner code), without compiling or linking the player. clang-tidy only needs them and
# compile_commands.json: its ci.yml job built the whole player (7 min) to analyse a few files. The small tools
# that produce these files (kirari_kernels_glsl) are built with them. Usage: tools/ci/build-generated.sh
# <build folder>
set -euo pipefail

build=${1:?dossier de build attendu}
[[ -f "$build/build.ninja" ]] || { echo "$build/build.ninja absent (générateur Ninja attendu)" >&2; exit 2; }

# The outputs of all the rules of the graph, except objects and links: what the command rules
# (add_custom_command) produce and the sources include.
list=$(mktemp)
trap 'rm -f "$list"' EXIT
ninja -C "$build" -t targets all | cut -d: -f1 \
  | grep -E '\.(h|hpp|inc|glsl|c|cpp)$' | grep -vE '(^|/)CMakeFiles/' > "$list" || true
echo "fichiers générés : $(wc -l < "$list")"
[[ -s "$list" ]] || exit 0
xargs -r ninja -C "$build" < "$list"
