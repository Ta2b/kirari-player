#!/usr/bin/env bash
# Checks the Mac package as the user will receive it, before it is attached then signed: the inventory
# (check-production-package.py), the signature, every library found in the app or in the system (the build machine
# has Homebrew, a user's Mac does not), one Vulkan loader, no path of the build machine, and the player answers
# (--version, --help). Nothing plays: the hosted machines have no Metal 4 device.
#
#   tools/release/smoke-macos.sh <kirari-macos-arm64-beta.zip> [kirari-macos-arm64-beta.dmg]
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,8p' "$0"; exit 2; }
archive=$1 image=${2:-}
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'hdiutil detach -quiet "$work/image" 2>/dev/null || true; rm -rf "$work"' EXIT
fail=0
error() { echo "::error::$*" >&2; fail=1; }

python3 "$here/check-production-package.py" --archive "$archive" macos
ditto -x -k "$archive" "$work/zip"
app="$work/zip/Kirari.app"
codesign --verify --deep --strict "$app" || error "the signature of Kirari.app does not verify"

frameworks="$app/Contents/Frameworks"
for bin in "$app/Contents/MacOS/kirari" "$app"/Contents/PlugIns/*.so "$frameworks"/*.dylib; do
  name="$(basename "$bin")"
  while IFS= read -r lib; do
    case "$lib" in
      /usr/lib/* | /System/Library/*) ;;
      @executable_path/../Frameworks/* | @rpath/*)
        [ -e "$frameworks/$(basename "$lib")" ] || error "$name: $lib is not in the app" ;;
      *) error "$name: $lib is not on a user's Mac" ;;
    esac
  done < <(otool -L "$bin" | tail -n +2 | awk '{print $1}')
  while IFS= read -r path; do
    case "$path" in
      @executable_path/* | @loader_path/*) ;;
      *) error "$name: search path $path of the build machine" ;;
    esac
  done < <(otool -l "$bin" | awk '/cmd LC_RPATH/ {found = 1} found && $1 == "path" {print $2; found = 0}')
done
loaders="$(find "$frameworks" -name 'libvulkan.*' | wc -l | tr -d ' ')"
[ "$loaders" = 1 ] || error "$loaders Vulkan loaders in the app, one expected"

# Away from the build machine's settings: a home of its own, no variable of the job.
mkdir "$work/home"
for option in --version --help; do
  env -i HOME="$work/home" PATH=/usr/bin:/bin "$app/Contents/MacOS/kirari" "$option" >"$work/answer" 2>&1 \
    || { cat "$work/answer" >&2; error "kirari $option fails"; }
done

if [ -n "$image" ]; then
  hdiutil attach -quiet -readonly -nobrowse -mountpoint "$work/image" "$image"
  [ -L "$work/image/Applications" ] || error "no shortcut to Applications in the disk image"
  diff -r "$app" "$work/image/Kirari.app" || error "the app of the disk image is not the zip's"
fi
[ "$fail" = 0 ] || exit 1
echo "$(basename "$archive"): conforms, the player answers"
