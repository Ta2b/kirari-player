#!/bin/bash
# The gate of the ring's grade: each shot of shots30.tsv captured twice in 16-bit PQ (real HDR10 output), with
# options A then B, then compared in ΔE_ITP (de_itp.py).
#   compare_shots.sh "A" "B" OUTPUT        e.g. compare_shots.sh "" "--grade-ring" ~/kirari-reports/porte
# Environment: L (the launcher, lancer.sh), CAL (calibration.mkv), STILLS (the excerpts of make_stills.sh),
# BASE (settings folder copied for each capture, the user's grade and looks), WINDOW (size of the snapshots,
# default 1920x1080; the ring's size for "at equal size", 3840x2160 for 4K), SNAP_AT (second of the capture
# after the start of the shot, 4: the adaptive grade has a time constant; the capture stays in the named shot,
# SNAP_AT is brought back to the shot's duration minus 1 s), SHOTS (default: the shots30.tsv next to it). A
# shot whose excerpt is missing is skipped and reported. Criteria: per shot p95 ≤ MAX_P95 (1, 2.5 in 4K) and
# p99.9 ≤ MAX_P999 (3); exit code 1 if a shot exceeds them, if a capture is missing, if the measurement fails
# or returns an empty verdict. WAIT_MAX (seconds, default 600) bounds the wait for another kirari instance.
set -uo pipefail
here=$(cd "$(dirname "$0")" && pwd)
a_opts=${1?options A attendues (chaîne vide possible)}
b_opts=${2?options B attendues}
out=${3:?dossier de sortie attendu}
L=${L:-$HOME/kirari-test/lancer.sh}
CAL=${CAL:-$HOME/kirari-test/kirari-linux-x64/calibration/calibration.mkv}
STILLS=${STILLS:-$HOME/kirari-test/stills}
BASE=${BASE:-}
WINDOW=${WINDOW:-1920x1080}
SNAP_AT=${SNAP_AT:-4}
SHOTS=${SHOTS:-$here/shots30.tsv}
if [[ "$WINDOW" == 3840x2160 ]]; then MAX_P95=${MAX_P95:-2.5}; else MAX_P95=${MAX_P95:-1}; fi
MAX_P999=${MAX_P999:-3}
WAIT_MAX=${WAIT_MAX:-600}
mkdir -p "$out/frames"
summary="$out/resume.tsv"
printf 'plan\tgenre\tmoyenne\tp95\tp99\tp99.9\tmax\tverdict\n' > "$summary"

# Duration of the shot (s): up to the next shot of the same SHOTS file, otherwise up to the end of the file
# (ffprobe).
plan_duration() {  # plan_duration FILE START SOURCE
  local next total
  next=$(awk -F'\t' -v src="$3" -v t="$2" '$0 !~ /^#/ && $2 == src && $3 + 0 > t + 0 { if (m == "" || $3 + 0 < m) m = $3 + 0 } END { print m }' "$SHOTS")
  if [[ -n "$next" ]]; then
    echo $((next - $2))
    return
  fi
  total=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$1" 2> /dev/null | cut -d. -f1)
  [[ "$total" =~ ^[0-9]+$ ]] && echo $((total - $2)) || echo 0
}

capture() {  # capture NAME FILE START OPTIONS OUTPUT
  local d snap=$SNAP_AT
  d=$(mktemp -d)
  # The capture stays in the shot: at most (duration − 1) s after its start (0 if the duration is unknown:
  # SNAP_AT is kept).
  local dur
  dur=$(plan_duration "$2" "$3" "$source")
  if ((dur > 1 && snap > dur - 1)); then snap=$((dur - 1)); fi
  [[ -n "$BASE" ]] && cp "$BASE"/*.toml "$d/" 2>/dev/null
  local waited=0
  while pgrep -x kirari > /dev/null; do  # one instance at a time
    if ((waited >= WAIT_MAX)); then
      rm -rf "$d"
      echo "$1 : une autre instance d'kirari tourne encore après ${WAIT_MAX} s, capture abandonnée" >&2
      return 1
    fi
    sleep 10
    waited=$((waited + 10))
  done
  # shellcheck disable=SC2086
  timeout 180 "$L" "$2" --start="$3" --no-resume --mute --window="$WINDOW" --data-dir="$d" \
    --snapshot="$5" --snapshot-at="$snap" --snapshot-frames=1 --seconds=$((snap + 3)) $4 \
    > "${5%.pq.ppm}.log" 2>&1
  local rc=$?
  rm -rf "$d"
  return $rc
}

failed=0
while IFS=$'\t' read -r name source start kind; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  case $source in
    cal) file=$CAL ;;
    ep:*) file="$STILLS/${source#ep:}.mkv" ;;
    *) file=$source ;;
  esac
  if [[ ! -f "$file" ]]; then
    echo "$name : $file absent, sauté"
    printf '%s\t%s\t\t\t\t\t\tsauté\n' "$name" "$kind" >> "$summary"
    continue
  fi
  fa="$out/frames/$name-A.pq.ppm"
  fb="$out/frames/$name-B.pq.ppm"
  capture "$name" "$file" "$start" "$a_opts" "$fa" || echo "$name : capture A en échec (voir ${fa%.pq.ppm}.log)"
  capture "$name" "$file" "$start" "$b_opts" "$fb" || echo "$name : capture B en échec (voir ${fb%.pq.ppm}.log)"
  if [[ ! -f "$fa" || ! -f "$fb" ]]; then
    printf '%s\t%s\t\t\t\t\t\tpas de capture\n' "$name" "$kind" >> "$summary"
    failed=1
    continue
  fi
  verdict=
  if line=$(python3 "$here/de_itp.py" "$fa" "$fb" --heatmap "$out/frames/$name-carte.ppm" --json); then
    verdict=$(python3 - "$line" "$MAX_P95" "$MAX_P999" <<'PY'
import json, sys
s = json.loads(sys.argv[1])
ok = s["p95"] <= float(sys.argv[2]) and s["p99.9"] <= float(sys.argv[3])
print("\t".join(f"{s[k]:.3f}" for k in ("moyenne", "p95", "p99", "p99.9", "max")) + ("\tpasse" if ok else "\tÉCHEC"))
PY
)
  fi
  if [[ "$verdict" != *passe && "$verdict" != *ÉCHEC ]]; then
    # The measurement returned nothing (truncated PPM, de_itp.py in error): a shot without a verdict is a
    # failure.
    echo "$name : mesure en échec, pas de verdict"
    printf '%s\t%s\t\t\t\t\t\tmesure en échec\n' "$name" "$kind" >> "$summary"
    failed=1
    continue
  fi
  printf '%s\t%s\t%s\n' "$name" "$kind" "$verdict" >> "$summary"
  echo "$name ($kind) : $verdict"
  [[ "$verdict" == *ÉCHEC ]] && failed=1
done < "$SHOTS"
echo "résumé : $summary (p95 ≤ $MAX_P95, p99,9 ≤ $MAX_P999 par plan)"
exit $failed
