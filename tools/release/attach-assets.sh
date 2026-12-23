#!/usr/bin/env bash
# Attaches files to the release of a player tag, for the platform workflows (release-linux, release-windows;
# release-macos, set aside, can still be run by hand). The release is created as a pre-release if it does not
# exist yet, with the notes of tools/release/notes/<tag>.md (in English: it is the public page); it is never
# made final or "latest" here: release.yml's "publish" job does that, once the platforms and the signed
# manifest are attached.
#
#   GH_TOKEN=… [KIRARI_RELEASE_REPO=…] tools/release/attach-assets.sh <tag> <file>…
#
# An already attached file is only replaced while the release is a pre-release: a published release is not
# rewritten.
set -euo pipefail

[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 2; }
tag=$1; shift
root="$(cd "$(dirname "$0")/../.." && pwd)"
repo="${KIRARI_RELEASE_REPO:-$(sed -n 's/^KIRARI_RELEASE_REPO=//p' "$root/tools/release/versions.env" | tr -d '\r')}"
[ -n "$repo" ] || { echo "release repository unknown" >&2; exit 1; }
notes="$root/tools/release/notes/$tag.md"
if [ ! -s "$notes" ]; then
  # A final release without notes: refused here too, in case release-guard.yml's guard is bypassed.
  [[ "$tag" == *-* ]] || { echo "tools/release/notes/$tag.md is missing: a final release has its notes" >&2; exit 1; }
  notes=/dev/null
fi

# The three platforms can create the release at the same moment: a creation refusal only counts if the release
# still does not exist.
gh release view "$tag" -R "$repo" >/dev/null 2>&1 \
  || gh release create "$tag" -R "$repo" --prerelease --latest=false --title "$tag" --notes-file "$notes" \
  || gh release view "$tag" -R "$repo" >/dev/null

pre="$(gh release view "$tag" -R "$repo" --json isPrerelease -q .isPrerelease)"
# A release created by hand to hold the hardware reports is final and "latest" by default: "latest" would name
# a release without a signed manifest until "publish". Without manifest.toml it goes back to a pre-release,
# which "publish" makes final. The list is read whole first: grep -q closes the pipe at the first match, and
# under pipefail a gh still writing made a published release pass for one without a manifest.
assets="$(gh release view "$tag" -R "$repo" --json assets -q '.assets[].name')"
if [ "$pre" != true ] && ! grep -qx manifest.toml <<<"$assets"; then
  gh release edit "$tag" -R "$repo" --prerelease --latest=false
  pre=true
fi
clobber=()
if [ "$pre" = true ]; then
  clobber=(--clobber)
  # The notes take the repository's, even if the release was created before (by an earlier build).
  [ "$notes" = /dev/null ] || gh release edit "$tag" -R "$repo" --notes-file "$notes"
fi
gh release upload "$tag" -R "$repo" "${clobber[@]}" "$@"
echo "attached to $repo $tag: $*"
