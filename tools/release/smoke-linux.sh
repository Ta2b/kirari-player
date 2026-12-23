#!/usr/bin/env bash
# Runs the Linux package as the user will receive it, extracted into a clean folder, before it is attached
# then signed: no library missing (ldd, CUDA module included, except the driver's libcuda.so.1), the player
# answers (--help), it plays a clip in software Vulkan up to a snapshot that shows it (xvfb-run kirari
# --software-gpu --snapshot=…, check-test-pattern.py), then the same clip at 64 × 64 with the package's SPAN
# Performance: the Vulkan module loads, the network is read and built (about a minute on lavapipe), and the log
# must name SPAN on Vulkan. The AppImage, if given, answers --help through its AppRun, then goes through the same
# trials via --appimage-extract-and-run, except SPAN (same content as the archive).
#
#   tools/release/smoke-linux.sh <kirari-linux-x64.tar.gz> [kirari-linux-x86_64.AppImage] [--inventory-only]
#
# --inventory-only (the quick release): the inventory, the libraries (ldd) and --help, a few seconds; no clip.
#
# Needs xvfb-run, mesa-vulkan-drivers (lavapipe) and ffmpeg (for the trial clip); without ffmpeg or xvfb-run,
# the snapshot is skipped with a warning (the rest counts).
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,13p' "$0"; exit 2; }
archive=$1 appimage=${2:-}
inventory_only=${3:-}
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
# The built engines and the player's caches stay in the trial's folder.
export XDG_CACHE_HOME="$work/cache" XDG_DATA_HOME="$work/share"
python3 "$here/check-production-package.py" --archive "$archive" linux
tar -xzf "$archive" -C "$work"
root="$work/kirari-linux-x64"
[ -x "$root/kirari" ] || { echo "::error::$archive: no kirari executable in kirari-linux-x64/" >&2; exit 1; }
if [ -n "$appimage" ]; then
  appimage="$(realpath "$appimage")"
  chmod +x "$appimage"
  (cd "$work" && "$appimage" --appimage-extract >/dev/null)
  python3 "$here/check-production-package.py" --stage "$work/squashfs-root/usr/lib/kirari" linux
fi
# 1. No missing dependency, for the player and its two modules. The CUDA module links libcuda.so.1, which the
#    NVIDIA driver installs and the runner does not have: it alone is allowed to be missing.
for bin in "$root/kirari" "$root/kirari_backend_vulkan.so" "$root/kirari_backend_cuda.so"; do
  [ -e "$bin" ] || { echo "::error::$(basename "$bin") missing from the package" >&2; exit 1; }
  if missing="$(ldd "$bin" 2>&1 | grep 'not found' | grep -v '^[[:space:]]*libcuda\.so\.1 ')"; then
    echo "::error::$(basename "$bin"): library not found from the extracted package:" >&2
    echo "$missing" >&2
    exit 1
  fi
done
echo "dependencies: all found"

# 2. The player starts.
"$root/kirari" --help >/dev/null || { echo "::error::kirari --help fails" >&2; exit 1; }
echo "kirari --help: ok"
if [ -n "$appimage" ]; then
  "$work/squashfs-root/AppRun" --help >/dev/null || { echo "::error::AppImage: AppRun --help fails" >&2; exit 1; }
  echo "AppRun --help: ok"
fi
[ "$inventory_only" != --inventory-only ] || exit 0

# 3. A clip, played in software Vulkan up to a snapshot.
# Without interpolation: at the first launch, its engine is still being built at 3 s, and the snapshot shows the
# preparation screen instead of the clip.
shot="$work/shot.ppm"
snapshot() {  # clip launcher…: clean data folder, snapshot at 3 s
  local clip=$1
  shift
  rm -rf "$shot" "$work/data"
  xvfb-run -a "$@" --software-gpu --mute --rife=0 --data-dir="$work/data" --snapshot="$shot" --snapshot-at=3 "$clip"
  [ -s "$shot" ] || { echo "::error::snapshot missing or empty" >&2; exit 1; }
}
shows_clip() {
  python3 -I "$here/check-test-pattern.py" "$shot" 640x360 ||
    { echo "::error::the snapshot does not show the clip" >&2; exit 1; }
}
if command -v ffmpeg >/dev/null && command -v xvfb-run >/dev/null; then
  ffmpeg -loglevel error -f lavfi -i testsrc2=size=640x360:rate=24 -t 6 -c:v libx264 -pix_fmt yuv420p "$work/clip.mkv"
  snapshot "$work/clip.mkv" "$root/kirari" --no-upscale
  shows_clip
  echo "playback and snapshot: ok"
  # 4. SPAN Performance on the Vulkan engine, judged on the log: its network is still being built at 3 s.
  span=2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16
  ffmpeg -loglevel error -f lavfi -i testsrc2=size=64x64:rate=24 -t 6 -c:v libx264 -pix_fmt yuv420p "$work/small.mkv"
  snapshot "$work/small.mkv" "$root/kirari" --model="$span.onnx"
  if ! grep -q "SPAN ×2 · $span .*· vulkan" "$work/data/kirari.log"; then
    echo "::error::SPAN Performance did not run on the Vulkan engine (player log below)" >&2
    tail -n 40 "$work/data/kirari.log" >&2
    exit 1
  fi
  echo "SPAN Performance on Vulkan: ok"
  if [ -n "$appimage" ]; then
    chmod +x "$appimage"
    snapshot "$work/clip.mkv" "$appimage" --appimage-extract-and-run --no-upscale
    shows_clip
    echo "AppImage: ok"
  fi
else
  echo "::warning::ffmpeg or xvfb-run missing: playback and snapshot skipped"
fi
echo "$archive: package launched successfully"
