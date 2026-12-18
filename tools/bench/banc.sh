#!/usr/bin/env bash
# The player's A/B bench: replays the same excerpt alternating two variants (A, B, A, B then B, A, B, A...) ×
# rounds, a new process at each pass, and summarises with banc_resume.py.
#
#   flock ~/kirari-reports/gpu-bench.lock tools/bench/banc.sh \
#     --a="OPTIONS" --b="OPTIONS" --extraits=extracts.tsv --sortie=DIR [--tours=3] [--secondes=60] [--kirari=PATH]
#
# extracts.tsv: "file<TAB>start in seconds" per line (tools/bench/extraits.exemple.tsv). Run on the NVIDIA
# machine, GPU with no other load; clocks are recorded during each pass (nvidia-smi, <label>.smi), never
# forced.
set -euo pipefail
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
A=""; B=""; EXTRAITS=""; OUT=""; ROUNDS=3; SECONDS_PLAYED=60; Kirari="${Kirari:-kirari}"
for arg in "$@"; do
  case "$arg" in
    --a=*) A="${arg#--a=}" ;;
    --b=*) B="${arg#--b=}" ;;
    --extraits=*) EXTRAITS="${arg#--extraits=}" ;;
    --sortie=*) OUT="${arg#--sortie=}" ;;
    --tours=*) ROUNDS="${arg#--tours=}" ;;
    --secondes=*) SECONDS_PLAYED="${arg#--secondes=}" ;;
    --kirari=*) Kirari="${arg#--kirari=}" ;;
    *) echo "option inconnue : $arg" >&2; exit 2 ;;
  esac
done
[ -n "$EXTRAITS" ] && [ -n "$OUT" ] || { echo "il faut --extraits et --sortie" >&2; exit 2; }
mkdir -p "$OUT"
{
  echo "date : $(date -Is)"
  echo "kirari : $("$Kirari" --version 2>&1 | head -1)"
  echo "noyau : $(uname -sr)"
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=name,driver_version --format=csv,noheader 2>/dev/null || echo "télémétrie NVIDIA indisponible"
  fi
  echo "A : $A"
  echo "B : $B"
} >"$OUT/contexte.txt"

play() { # variant options file start label
  local label="$1" options="$2" file="$3" start="$4" tag="$5"
  local base="$OUT/$tag" smi="" status=0
  # The clocks recorded during playback, one line per second: recorded afterwards, they were idle.
  if command -v nvidia-smi >/dev/null; then
    nvidia-smi --query-gpu=timestamp,clocks.sm,clocks.mem,power.draw,utilization.gpu --format=csv,noheader \
      --loop-ms=1000 >"$base.smi" 2>/dev/null &
    smi=$!
  fi
  # shellcheck disable=SC2086
  "$Kirari" play "$file" --start="$start" --seconds="$SECONDS_PLAYED" --fullscreen --mute --no-resume \
    --data-dir="$OUT/data-$label" --stats="$base.tsv" $options </dev/null >"$base.log" 2>&1 || status=$?
  if [ -n "$smi" ]; then kill "$smi" 2>/dev/null || true; wait "$smi" 2>/dev/null || true; fi
  if [ "$status" -ne 0 ]; then
    echo "échec : $tag — voir $base.log" >&2
    return 1
  fi
}

n=0
passages=()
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
      tag="extrait$n-tour$round-$label-$(date +%s)-${#passages[@]}"
      play "$label" "$options" "$file" "$start" "$tag"
      passages+=("$OUT/$tag.tsv")
    done
  done
done <"$EXTRAITS"

(( ${#passages[@]} )) || { echo "aucun passage demandé" >&2; exit 2; }
python3 -I "$HERE/banc_resume.py" "$OUT" "${passages[@]}" | tee "$OUT/resume.txt"
