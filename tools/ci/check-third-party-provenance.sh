#!/usr/bin/env bash
# The fonts embedded in the player (third_party/gandhi-sans, third_party/inter), those and the icons of the interface
# themes (third_party/theme-fonts, third_party/theme-icons), the Wayland protocol copies (third_party/wayland-protocols) and the licences of the AppImage runtime
# (third_party/appimage-runtime) match the SHA-256 their PROVENANCE.md records, licences included: an altered
# file or a line-ending conversion fails here.
set -euo pipefail
cd "$(dirname "$0")/../.."
checked=0
for provenance in third_party/gandhi-sans/PROVENANCE.md third_party/inter/PROVENANCE.md \
  third_party/wayland-protocols/PROVENANCE.md third_party/appimage-runtime/PROVENANCE.md \
  third_party/theme-fonts/PROVENANCE.md third_party/theme-icons/PROVENANCE.md; do
  dir=$(dirname "$provenance")
  while read -r file sum; do
    got=$(sha256sum "$dir/$file" | cut -d' ' -f1)
    [ "$got" = "$sum" ] || { echo "::error::$dir/$file: SHA-256 $got, $provenance records $sum" >&2; exit 1; }
    checked=$((checked + 1))
  done < <(sed -n 's/^  - `\([^`]*\)`: `\([0-9a-f]\{64\}\)`$/\1 \2/p' "$provenance")
done
[ "$checked" -ge 31 ] || { echo "::error::only $checked files found in the PROVENANCE.md files" >&2; exit 1; }
echo "third_party: $checked files match their PROVENANCE.md"
