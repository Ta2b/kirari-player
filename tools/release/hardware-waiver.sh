#!/usr/bin/env bash
# Written waiver of the hardware test reports of a final tag (release-guard.yml). It is given in
# tools/release/hardware-waivers.txt, one line per tag: "<tag> <reference pre-release> <reason>". It only
# holds if nothing the hardware tests judge has moved since the reference pre-release: no difference between
# the two commits in the "judged" paths below. That is all of src/ (the Windows report runs every test, the
# rendering of src/render and src/app included, which the CI skips without a GPU), the build (architectures and
# CUDA flags), the toolkit and dependency versions (versions.env, tools/deps, ports, vcpkg.json: another nvcc
# changes the kernels' registers and rounding), the data the player reads and the shipped models. The
# reference's own hardware reports are then checked by release-guard.yml.
#
#   tools/release/hardware-waiver.sh <tag> [repository]
#   0: waiver accepted (the reason is shown); 3: no waiver for this tag; 1: refused.
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
tag=$1
root="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
here="$(cd "$(dirname "$0")" && pwd)"
waivers="$root/tools/release/hardware-waivers.txt"
[ -f "$waivers" ] || exit 3
line="$(grep -E "^${tag//./\\.}[[:space:]]" "$waivers" | head -n 1 || true)"
[ -n "$line" ] || exit 3
read -r _ reference reason <<<"$line"
if [ -z "${reference:-}" ] || [ -z "${reason:-}" ]; then
  echo "::error::waiver of $tag incomplete: \"<tag> <reference prerelease> <reason>\"" >&2
  exit 1
fi
if [[ "$reference" != *-* ]]; then
  echo "::error::waiver of $tag: the reference $reference is not a prerelease" >&2
  exit 1
fi
if [ "${reference%%-*}" != "$tag" ]; then
  echo "::error::waiver of $tag: the reference $reference is from another version" >&2
  exit 1
fi
git -C "$root" rev-parse -q --verify "refs/tags/$reference^{commit}" >/dev/null \
  || { echo "::error::waiver of $tag: the tag $reference cannot be found" >&2; exit 1; }
# third_party is compiled into the player (Anime4K shaders, fonts, Wayland protocols); tests holds the hardware
# tests themselves; the packaging scripts decide what ships beside the engines.
judged=(src data cmake CMakeLists.txt CMakePresets.json vcpkg.json ports third_party tests tools/deps
        tools/release/versions.env tools/release/fetch-models.sh tools/release/models-production.txt
        tools/release/package-linux.sh tools/release/package-windows.ps1 tools/release/linux tools/release/windows
        tools/upscale/models tools/span/models)
changed="$(git -C "$root" diff --name-only "$reference" HEAD -- "${judged[@]}")"
if [ -n "$changed" ]; then
  echo "::error::waiver of $tag refused: $(wc -l <<<"$changed") files of ${judged[*]} changed since $reference, the hardware tests must be run again" >&2
  exit 1
fi
echo "::warning::$tag without hardware test reports, by waiver: ${judged[*]} identical to $reference. Reason: $reason"
