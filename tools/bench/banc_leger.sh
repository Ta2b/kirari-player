#!/usr/bin/env bash
# Bench for small cards (docs/engines.md): what each light upscaler costs and gives, to decide
# kLightSpanInAuto (src/chain/plan/auto_config.h). Five variants, without interpolation, at the same working
# height:
#
#   econome         the source as is, without a network (today's Economy tier)
#   span-fp16       SPAN V3.1 Sharp1 Performance (b5f48) in FP16
#   artcnn-c4f32    ArtCNN C4F32 (32 channels)
#   artcnn-c4f16    ArtCNN C4F16 (16 channels)
#
#   tools/bench/banc_leger.sh --extraits=extracts.tsv --sortie=DIR [--tours=3] [--secondes=60]
#     [--hauteur=540] [--variantes=econome,span-fp16,...] [--reglages=settings.toml] [--kirari=PATH]
#
# extracts.tsv: "file<TAB>start in seconds" per line (tools/bench/extraits.exemple.tsv). Each pass is a new
# process, in variant order rotated from one round to the next, after a warm-up that is not counted (engines,
# caches). Under Vulkan, --profile-dispatches gives each network's GPU time in the log; under TensorRT, the
# .gpu.tsv file next to the stats. One capture per variant and per excerpt serves to judge the image by eye.
# --reglages: a settings.toml to reuse (the chosen engine); otherwise a fresh machine's, assistant passed. The
# summary: tools/bench/banc_leger_resume.py DIR.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EXTRAITS=""; OUT=""; ROUNDS=3; SECONDS_PLAYED=60; HEIGHT=540; SETTINGS=""; Kirari="${Kirari:-kirari}"
VARIANTS="econome,span-fp16,artcnn-c4f32,artcnn-c4f16"
for arg in "$@"; do
  case "$arg" in
    --extraits=*) EXTRAITS="${arg#--extraits=}" ;;
    --sortie=*) OUT="${arg#--sortie=}" ;;
    --tours=*) ROUNDS="${arg#--tours=}" ;;
    --secondes=*) SECONDS_PLAYED="${arg#--secondes=}" ;;
    --hauteur=*) HEIGHT="${arg#--hauteur=}" ;;
    --variantes=*) VARIANTS="${arg#--variantes=}" ;;
    --reglages=*) SETTINGS="${arg#--reglages=}" ;;
    --kirari=*) Kirari="${arg#--kirari=}" ;;
    *) echo "option inconnue : $arg" >&2; exit 2 ;;
  esac
done
[ -n "$EXTRAITS" ] && [ -n "$OUT" ] || { echo "il faut --extraits et --sortie" >&2; exit 2; }
IFS=, read -r -a LABELS <<<"$VARIANTS"
SPAN=2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx

# A variant's "kirari play" options and SPAN precision notch (play.toml).
options_of() {
  case "$1" in
    econome) echo "--no-upscale --work-height=0" ;;
    span-fp16) echo "--model=$SPAN --work-height=$HEIGHT" ;;
    artcnn-c4f32) echo "--model=2x_ArtCNN_C4F32_rgb_fp16.onnx --work-height=$HEIGHT" ;;
    artcnn-c4f16) echo "--model=2x_ArtCNN_C4F16_rgb_fp16.onnx --work-height=$HEIGHT" ;;
    *) echo "variante inconnue : $1" >&2; exit 2 ;;
  esac
}
for label in "${LABELS[@]}"; do options_of "$label" >/dev/null; done

mkdir -p "$OUT"
{
  echo "date : $(date -Is)"
  echo "kirari : $("$Kirari" --version 2>&1 | head -1)"
  echo "noyau : $(uname -sr)"
  command -v nvidia-smi >/dev/null && nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
  command -v vulkaninfo >/dev/null && vulkaninfo --summary 2>/dev/null | grep -m2 -E "deviceName|driverInfo"
  echo "hauteur de travail : $HEIGHT ; variantes : $VARIANTS"
} >"$OUT/contexte.txt"

# A new settings folder per pass: its log only talks about it. Custom preset, so that Auto does not rewrite
# the requested chain.
settings_dir() {  # variant label
  local dir="$OUT/reglages-$1"
  rm -rf "$dir" && mkdir -p "$dir"
  if [ -n "$SETTINGS" ]; then cp "$SETTINGS" "$dir/settings.toml"
  else printf 'version = 1\nfirst_run_done = true\nfirst_run_step = 8\n' >"$dir/settings.toml"; fi
  printf 'version = 2\n\n[video]\npreset = "custom"\n\n[upscaling]\nprecision = "balanced"\n' >"$dir/play.toml"
  echo "$dir"
}

play() {  # variant file start label seconds [capture]
  local label="$1" file="$2" start="$3" tag="$4" seconds="$5" shot="${6:-}"
  local base="$OUT/$tag" dir extra=""
  dir="$(settings_dir "$tag" "$label")"
  [ -n "$shot" ] && extra="--snapshot=$OUT/capture-$shot-$label.ppm --snapshot-at=$((seconds / 2))"
  local smi="" status=0
  # The clocks recorded during playback, one line per second: recorded afterwards, they were idle.
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv,noheader \
      --loop-ms=1000 >"$base.smi" 2>/dev/null &
    smi=$!
  fi
  # shellcheck disable=SC2046,SC2086
  "$Kirari" play "$file" --start="$start" --seconds="$seconds" --fullscreen --mute --no-resume --rife=0 \
    --debug --profile-dispatches --data-dir="$dir" --stats="$base.tsv" $(options_of "$label") $extra \
    </dev/null >"$base.log" 2>&1 || status=$?
  if [ -n "$smi" ]; then kill "$smi" 2>/dev/null || true; wait "$smi" 2>/dev/null || true; fi
  [ -f "$dir/kirari.log" ] && cp "$dir/kirari.log" "$base.kirari.log"
  rm -rf "$dir"
  # A failing pass stops the bench: going on gave a summary made only of the successful passes.
  if [ "$status" -ne 0 ]; then
    echo "échec : $tag (code $status) — voir $base.log" >&2
    exit 1
  fi
}

n=0
while IFS=$'\t' read -r file start; do
  [ -n "$file" ] && [[ "$file" != \#* ]] || continue
  n=$((n + 1))
  for label in "${LABELS[@]}"; do play "$label" "$file" "$start" "prechauffage-$n-$label" 10 "$n"; done
  for round in $(seq 1 "$ROUNDS"); do
    count=${#LABELS[@]}
    for k in $(seq 0 $((count - 1))); do  # the order rotates: no variant always first
      label="${LABELS[$(((k + round) % count))]}"
      play "$label" "$file" "$start" "extrait$n-tour$round-$label" "$SECONDS_PLAYED"
    done
  done
done <"$EXTRAITS"

python3 -I "$HERE/banc_leger_resume.py" "$OUT" | tee "$OUT/resume.txt"
