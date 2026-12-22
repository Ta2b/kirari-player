#!/usr/bin/env bash
# Every network of models-production.txt is present in a models folder. The list is that manifest's, never a
# copy: a model retired from the package leaves the check with it, and a test that would skip without a model
# fails here first.
#
#   tools/release/check-shipped-models.sh <models-folder> [subfolder…]
#
# With subfolders (rife, temporalfix…), only the networks under them are required.
set -euo pipefail
dir="${1:?models folder}"
shift
manifest="$(cd "$(dirname "$0")" && pwd)/models-production.txt"
[ -s "$manifest" ] || { echo "production manifest missing: $manifest" >&2; exit 1; }
missing=0
count=0
while IFS= read -r name; do
  name="${name%$'\r'}"
  case "$name" in ''|\#*) continue;; esac
  case "$name" in *.onnx) ;; *) continue;; esac
  if [ $# -gt 0 ]; then
    wanted=0
    for sub in "$@"; do [ "${name%%/*}" = "$sub" ] && wanted=1; done
    [ "$wanted" = 1 ] || continue
  fi
  count=$((count + 1))
  [ -f "$dir/$name" ] || { echo "shipped model missing: $name" >&2; missing=1; }
done < "$manifest"
[ "$count" -gt 0 ] || { echo "no shipped model selected in models-production.txt" >&2; exit 1; }
exit "$missing"
