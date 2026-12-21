#!/usr/bin/env bash
# The player's A/B bench: replays the same excerpt alternating two variants (A, B, A, B then B, A, B, A...) ×
# rounds, a new process at each pass, and summarises with bench_summary.py.
#
#   flock ~/kirari-reports/gpu-bench.lock tools/bench/bench.sh \
#     --a="OPTIONS" --b="OPTIONS" --excerpts=extracts.tsv --output=DIR [--rounds=3] [--seconds=60] [--kirari=PATH]
#     [--a-env="VAR=VALUE ..."] [--b-env="VAR=VALUE ..."] [--data=FOLDER]
#
# --a-env, --b-env: environment of each variant, for the KIRARI_AB_ trials of the registry
# (src/app/play/player/trial_options.h), e.g. --b-env="KIRARI_AB_SPAN_GATE_CAT=0". --data: a settings folder
# (play.toml, settings.toml) copied into both variants' data folders, for the chain and engine to measure.
# extracts.tsv: "file<TAB>start in seconds" per line (tools/bench/excerpts.example.tsv). Run on the NVIDIA
# machine, GPU with no other load; clocks are recorded during each pass (nvidia-smi, <label>.smi), never
# forced.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A=""; B=""; A_ENV=""; B_ENV=""; DATA=""; EXCERPTS=""; OUT=""; ROUNDS=3; SECONDS_PLAYED=60; Kirari="${Kirari:-kirari}"
for arg in "$@"; do
  case "$arg" in
    --a=*) A="${arg#--a=}" ;;
    --b=*) B="${arg#--b=}" ;;
    --a-env=*) A_ENV="${arg#--a-env=}" ;;
    --b-env=*) B_ENV="${arg#--b-env=}" ;;
    --data=*) DATA="${arg#--data=}" ;;
    --excerpts=*) EXCERPTS="${arg#--excerpts=}" ;;
    --output=*) OUT="${arg#--output=}" ;;
    --rounds=*) ROUNDS="${arg#--rounds=}" ;;
    --seconds=*) SECONDS_PLAYED="${arg#--seconds=}" ;;
    --kirari=*) Kirari="${arg#--kirari=}" ;;
    *) echo "unknown option: $arg" >&2; exit 2 ;;
  esac
done
[ -n "$EXCERPTS" ] && [ -n "$OUT" ] || { echo "--excerpts and --output are required" >&2; exit 2; }
mkdir -p "$OUT"
for label in A B; do
  mkdir -p "$OUT/data-$label"
  if [ -n "$DATA" ]; then
    for file in play.toml settings.toml; do
      [ ! -f "$DATA/$file" ] || cp "$DATA/$file" "$OUT/data-$label/$file"
    done
  fi
done
{
  echo "date: $(date -Is)"
  echo "kirari: $("$Kirari" --version 2>&1 | head -1)"
  echo "kernel: $(uname -sr)"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo "NVIDIA telemetry unavailable"
  fi
  echo "A: $A"
  echo "B: $B"
  echo "A env: $A_ENV"
  echo "B env: $B_ENV"
} >"$OUT/context.txt"

play() { # variant options file start label
  local label="$1" options="$2" file="$3" start="$4" tag="$5"
  local base="$OUT/$tag" smi="" status=0 environment="$A_ENV"
  [ "$label" = B ] && environment="$B_ENV"
  # The clocks recorded during playback, one line per second: recorded afterwards, they were idle.
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv,noheader \
      --loop-ms=1000 >"$base.smi" 2>/dev/null &
    smi=$!
  fi
  # shellcheck disable=SC2086
  env $environment "$Kirari" play "$file" --start="$start" --seconds="$SECONDS_PLAYED" --fullscreen --mute --no-resume \
    --data-dir="$OUT/data-$label" --stats="$base.tsv" $options </dev/null >"$base.log" 2>&1 || status=$?
  if [ -n "$smi" ]; then kill "$smi" 2>/dev/null || true; wait "$smi" 2>/dev/null || true; fi
  if [ "$status" -ne 0 ]; then
    echo "failed: $tag, see $base.log" >&2
    return 1
  fi
}

n=0
runs=()
while IFS=$'\t' read -r file start; do
  [ -n "$file" ] && [[ "$file" != \#* ]] || continue
  n=$((n + 1))
  # warm-up: one 10 s pass per variant, not counted (engines, plan caches)
  for label in A B; do
    options="$A"; [ "$label" = B ] && options="$B"
    SECONDS_PLAYED_SAVE=$SECONDS_PLAYED; SECONDS_PLAYED=10
    play "$label" "$options" "$file" "$start" "prechauffage-$n-$label"
    SECONDS_PLAYED=$SECONDS_PLAYED_SAVE
  done
  for round in $(seq 1 "$ROUNDS"); do
    # (A, B, A, B) on odd rounds, (B, A, B, A) on even ones: no variant is always first, a clock or thermal
    # drift does not always weigh against B.
    order=(A B A B); ((round % 2)) || order=(B A B A)
    for label in "${order[@]}"; do
      options="$A"; [ "$label" = B ] && options="$B"
      tag="excerpt$n-round$round-$label-$(date +%s)-${#runs[@]}"
      play "$label" "$options" "$file" "$start" "$tag"
      runs+=("$OUT/$tag.tsv")
    done
  done
done <"$EXCERPTS"

(( ${#runs[@]} )) || { echo "no run requested" >&2; exit 2; }
python3 -I "$HERE/bench_summary.py" "$OUT" "${runs[@]}" | tee "$OUT/summary.txt"
