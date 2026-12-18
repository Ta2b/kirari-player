#!/usr/bin/env bash
# A single version: that of project() in CMakeLists.txt, copied into vcpkg.json, the README badge and the
# first line of CHANGELOG.md.
#
#   tools/ci/check-version.sh            # CMakeLists.txt and vcpkg.json agree
#   tools/ci/check-version.sh v0.11.0    # and a release's tag states the same version:
#                                        # v<VERSION>, or v<VERSION>-<suffix> for a pre-release
set -euo pipefail
cd "$(dirname "$0")/../.."
cmake_version="$(sed -n '/^project(kirari/,/)/s/^ *VERSION \([0-9.]*\).*/\1/p' CMakeLists.txt)"
vcpkg_version="$(sed -n 's/^ *"version-semver": "\([0-9.]*\)".*/\1/p' vcpkg.json)"
if [[ -z "$cmake_version" || "$cmake_version" != "$vcpkg_version" ]]; then
  echo "version : CMakeLists.txt dit « $cmake_version », vcpkg.json « $vcpkg_version »" >&2
  exit 1
fi
if ! grep -q "badge/version-$cmake_version-" README.md; then
  echo "version : le badge de README.md ne dit pas $cmake_version" >&2
  exit 1
fi
if ! grep -q "^| $cmake_version | " CHANGELOG.md; then
  echo "version : CHANGELOG.md n'a pas de ligne pour $cmake_version" >&2
  exit 1
fi
if [ $# -ge 1 ]; then
  tag="$1"
  if [[ "$tag" != "v$cmake_version" && ! "$tag" =~ ^v${cmake_version//./\\.}-[0-9A-Za-z.]+$ ]]; then
    echo "::error::l'étiquette $tag ne dit pas la version de CMakeLists.txt ($cmake_version) : attendu v$cmake_version ou v$cmake_version-<suffixe>" >&2
    exit 1
  fi
fi
echo "version $cmake_version${1:+ (étiquette $1)}"
