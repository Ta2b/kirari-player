#!/usr/bin/env bash
# The test channel of the updates (UpdateChannel::Test, src/app/play/system/updater.h): the release test-channel
# holds no player, only the signed manifest of the newest version published, pre-release or final, at an address
# that does not move. GitHub has none for the newest pre-release: "latest" only designates final releases.
#
#   GH_TOKEN=… tools/release/test-channel.sh REPO VERSION FOLDER   FOLDER: manifest.toml and manifest.toml.sig of
#                                                                 VERSION, signed (sign-manifest.sh)
#
# An older version than the one it holds changes nothing; the same one replaces it (a file added by a new run).
set -euo pipefail
[ $# -eq 3 ] || { sed -n '2,10p' "$0"; exit 2; }
repo=$1 version=$2 dir=$3
here="$(cd "$(dirname "$0")" && pwd)"
tag=test-channel
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT

if ! gh release view "$tag" -R "$repo" --json tagName >/dev/null 2>&1; then
  gh release create "$tag" -R "$repo" --prerelease --latest=false --title "Test channel (update manifest)" \
    --notes "The signed manifest the player reads when Settings > General > Application offers it the test versions. Nothing to download here: the versions are on the releases page."
fi
assets="$(gh release view "$tag" -R "$repo" --json assets -q '.assets[].name')"
if grep -qx manifest.toml <<<"$assets"; then
  gh release download "$tag" -R "$repo" -D "$work" -p manifest.toml
  held="$(sed -n 's/^version = "\(.*\)"$/\1/p' "$work/manifest.toml")"
  # sort -V puts 1.0.0 before 1.0.0-rc.1; "~" comes before the end of the text.
  newest="$(printf '%s\n%s\n' "${held//-/\~}" "${version//-/\~}" | sort -V | tail -1)"
  if [ "$newest" != "${version//-/\~}" ]; then
    echo "::warning::test channel: $version is older than $held, which stays"
    exit 0
  fi
fi
mkdir "$work/staged"
cp "$dir/manifest.toml" "$work/staged/manifest.toml.next"
cp "$dir/manifest.toml.sig" "$work/staged/manifest.toml.sig.next"
gh release upload "$tag" -R "$repo" --clobber "$work/staged/manifest.toml.next" "$work/staged/manifest.toml.sig.next"
"$here/manifest-swap.sh" finish "$repo" "$tag" "$work/staged"
echo "test channel: $version"
