#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 4 && $# != 5 ]] || [[ $# == 5 && $5 != --rife ]]; then
  printf 'Usage : bash %s BUILD_KIRARI MODELES SORTIE ICD_LAVAPIPE [--rife]\n' "$0" >&2
  exit 2
fi

build=$(realpath -- "$1")
models=$(realpath -- "$2")
out=$(realpath -m -- "$3")
icd=$(realpath -- "$4")
fallback=()
if [[ $# == 5 ]]; then
  fallback=("--rife-model=$models/rife_v4.22_lite.onnx")
fi

mkdir -p -- "$out"/{config,cache,state,data,runtime}
chmod 700 "$out/runtime"
kirari="$build/src/app/kirari"
clip=${KIRARI_GMFSS_READER_CLIP:-"$build/tests/unit/media/clips/shots.mkv"}
sha256sum "$kirari" "$clip" > "$out/input-sha256.txt"

status=0
env -u DISPLAY -u WAYLAND_DISPLAY -u VK_ICD_FILENAMES -u VK_ADD_DRIVER_FILES \
  -u VK_LOADER_DRIVERS_SELECT -u VK_LOADER_DRIVERS_DISABLE \
  SDL_VIDEODRIVER=offscreen SDL_AUDIODRIVER=dummy PULSE_SERVER="unix:$out/no-pulse" \
  CUDA_VISIBLE_DEVICES='' \
  VK_DRIVER_FILES="$icd" VK_LOADER_LAYERS_DISABLE='~implicit~' \
  XDG_RUNTIME_DIR="$out/runtime" XDG_CONFIG_HOME="$out/config" XDG_CACHE_HOME="$out/cache" \
  XDG_STATE_HOME="$out/state" timeout -k 2 30 "$kirari" play "$clip" \
    --software-gpu --mute --sdr --no-upscale --no-resume --motion=gmfss --rife=2 \
    "--gmfss-dir=$models" "${fallback[@]}" --seconds=1 "--data-dir=$out/data" \
    "--stats=$out/frames.tsv" --window=320x180 > "$out/run.log" 2>&1 || status=$?
printf '%s\n' "$status" > "$out/exit"
exit "$status"
