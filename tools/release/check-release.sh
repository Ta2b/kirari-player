#!/usr/bin/env bash
# Checks the files of a player release before publishing it (release.yml's "publish" job):
#   - the Linux and Windows archives are there (macOS's, not a target, is optional);
# - each has the production inventory (check-production-package.py): the player, its models, the Vulkan
#     backend and the native CUDA module (shipped in the archive, no engine package or index any more).
#
#   tools/release/check-release.sh <tag> <folder of downloaded files>
set -euo pipefail

[ $# -eq 2 ] || { sed -n '2,7p' "$0"; exit 2; }
tag=$1 dir=$2
root="$(cd "$(dirname "$0")/../.." && pwd)"
fail=0
error() { echo "::error::$*" >&2; fail=1; }

for f in kirari-linux-x64.tar.gz kirari-windows-x64.zip; do
  [ -s "$dir/$f" ] || error "$tag: $f missing from the release"
done
[ -s "$dir/kirari-macos-arm64.zip" ] || echo "::warning::$tag: no macOS archive (not a target): published without it"
[ "$fail" -eq 0 ] || exit 1
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-linux-x64.tar.gz" linux
python3 "$root/tools/release/check-production-package.py" --archive "$dir/kirari-windows-x64.zip" windows
echo "$tag: release complete"
