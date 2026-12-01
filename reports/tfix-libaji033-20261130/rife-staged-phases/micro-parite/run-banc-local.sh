#!/usr/bin/env bash
# ABBA court ; bureau actif uniquement en mode diagnostic explicite.
set -euo pipefail

if [[ ( $# != 4 && $# != 5 ) || ${1:-} != --local-authorized || ( $# == 5 && ${5:-} != --desktop-diagnostic ) ]]; then
  echo "usage : $0 --local-authorized EXÉCUTABLES SHA_SUMS SORTIE_NEUVE [--desktop-diagnostic]" >&2
  exit 64
fi
here=$(cd -- "$(dirname -- "$0")" && pwd -P)
root=$(git -C "$here" rev-parse --show-toplevel)
campaign="$root/build/chantier-nvidia"
probe=$(realpath -e -- "$2")
receipts=$(realpath -e -- "$3")
out=$(realpath -m -- "$4")
desktop=${5:-}
[[ $out == "$campaign/upgrade-11.5-20261130/"rife-D1-staged-1080-abba-* && ! -e $out && ! -L $out ]]
[[ $(dirname -- "$out") == "$campaign/upgrade-11.5-20261130" ]]
[[ -f $probe/A && -x $probe/A && -f $probe/B && -x $probe/B && ! -L $probe/A && ! -L $probe/B ]]
cmp -- "$receipts" <(sha256sum "$probe/A" "$probe/B")

exec 8</run/user/1000/kirari-banc-zml-1000.lock
exec 9<"$campaign/rtx.lock"
flock -n 8
flock -n 9
for name in kirari trtexec nvcc nsys ncu compute-sanitiz; do
  if pgrep -x "$name" >/dev/null; then
    echo "GPU ou compilation déjà réservé : $name" >&2
    exit 42
  fi
done
mkdir -- "$out"
ulimit -c 0
ulimit -f 4096
cp -- "$receipts" "$out/exe.sha256"
nvidia-smi --query-gpu=name,compute_cap,driver_version --format=csv,noheader > "$out/device.csv"
grep -Fx 'NVIDIA GeForce RTX 4070 Ti, 8.9, 620.70.06' "$out/device.csv" >/dev/null
printf '%s\n' 'Seuil par paire et périmètre : max(1 %, 5 µs), défini avant GPU.' > "$out/critere.txt"
if [[ -n $desktop ]]; then
  [[ $(basename "$out") == *desktop* ]]
  printf '%s\n' 'Bureau actif : diagnostic uniquement. Signal important : max(5 %, 10 µs) dans les quatre paires, p95 <= +3 %.' > "$out/critere.txt"
fi

idle() {
  local label=$1
  # Conserver seulement les compteurs. Les noms des processus peuvent inclure leurs lignes de commande.
  LC_ALL=C nvidia-smi pmon -s u -d 1 -c 3 |
    awk '$1 ~ /^[0-9]+$/ {print $1, $3, $4, $6, $7}' > "$out/$label.pmon" || return 1
  nvidia-smi --query-gpu=utilization.gpu,utilization.decoder,utilization.encoder \
    --format=csv,noheader,nounits > "$out/$label.util.csv" || return 1
  awk 'NF != 5 || ($3+0) > 10 || ($4+0) > 0 || ($5+0) > 0 {bad=1} END {exit (!NR || bad)}' "$out/$label.pmon" &&
    grep -Eq '^([0-9]|10), 0, 0$' "$out/$label.util.csv"
}
desktop_sample() {
  python -B - "$root" <<'PY'
import json,runpy,sys
from pathlib import Path
p=Path(sys.argv[1])/'reports/nvidia-stack-upgrade-20261130/gmfss-ifnet-gridnet-split/run.py'
print(json.dumps(runpy.run_path(str(p))['require_graphics_diagnostic']()))
PY
}
if [[ -n $desktop ]]; then
  desktop_sample > "$out/desktop-before.json"
elif ! idle before; then
  printf '%s\n' 'Refus avant GPU : décodage, encodage, charge GPU >10 %, ou télémétrie indisponible.' |
    tee "$out/refusal.txt" >&2
  exit 42
fi

for arm in A B; do
  rc=0
  timeout 30s "$probe/$arm" --verify > "$out/$arm.sig" 2> "$out/$arm.log" || rc=$?
  printf '%d\n' "$rc" > "$out/$arm.verify.exit"
  [[ $rc == 0 && $(wc -l < "$out/$arm.sig") == 4 ]]
done
cmp -- "$out/A.sig" "$out/B.sig"
sha256sum "$out/A.sig" "$out/B.sig" > "$out/parity.sha256"
order=(A1 B1 B2 A2)
if [[ -n $desktop ]]; then
  # Premier ABBA bureau : A1 commençait à 495 MHz, les trois suivants à ~2830.
  # Les deux bras préchauffent désormais la carte avant de conserver la série inverse.
  for arm in A B; do
    timeout 30s "$probe/$arm" --time > "$out/warmup-$arm.csv" 2> "$out/warmup-$arm.log"
  done
  order=(B1 A1 A2 B2)
fi
printf '%s\n' "${order[@]}" > "$out/order.txt"
for pass in "${order[@]}"; do
  arm=${pass:0:1}
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits > "$out/$pass.before.csv"
  if [[ -n $desktop ]]; then nvidia-smi --query-gpu=utilization.gpu,utilization.decoder,utilization.encoder --format=csv,noheader,nounits > "$out/$pass.background-before.csv"; fi
  rc=0
  timeout 30s "$probe/$arm" --time > "$out/$pass.csv" 2> "$out/$pass.log" || rc=$?
  printf '%d\n' "$rc" > "$out/$pass.exit"
  [[ $rc == 0 ]]
  nvidia-smi --query-gpu=temperature.gpu,clocks.sm,power.draw --format=csv,noheader,nounits > "$out/$pass.after.csv"
  if [[ -n $desktop ]]; then nvidia-smi --query-gpu=utilization.gpu,utilization.decoder,utilization.encoder --format=csv,noheader,nounits > "$out/$pass.background-after.csv"; fi
done
if [[ -n $desktop ]]; then
  desktop_sample > "$out/desktop-after.json"
elif ! idle after; then
  printf '%s\n' 'Résultat inconcluant : charge GPU ou décodage après ABBA ; traces conservées.' |
    tee "$out/refusal.txt" >&2
  exit 42
fi
cmp -- "$receipts" <(sha256sum "$probe/A" "$probe/B")
if [[ -n $desktop ]]; then
  python -B "$here/resume_banc.py" "$out" --desktop-diagnostic | tee "$out/summary.txt"
else
  python -B "$here/resume_banc.py" "$out" | tee "$out/summary.txt"
fi
