#!/usr/bin/env bash
# Tête uniquement, après autorisation explicite d'un créneau GPU.
set -euo pipefail
if [[ ( $# != 2 && $# != 3 ) || ${1:-} != --local-authorized || ( $# == 3 && ${3:-} != --desktop-diagnostic ) ]]; then
  echo 'usage : bash run-under-lock.sh --local-authorized DOSSIER_GPU_NEUF [--desktop-diagnostic]' >&2
  exit 64
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
campaign=$(realpath -e "$here/../../../../build/chantier-nvidia")
out=$(realpath -m -- "$2")
[[ $(dirname -- "$out") == "$campaign" && ! -e $out ]] || exit 64
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$campaign/rtx.lock"
flock -n -x 8
extra=()
if [[ $# == 3 ]]; then extra+=(--desktop-diagnostic); fi
exec timeout --kill-after=5s 180s "$py" -B "$here/compare.py" compare --local-authorized "${extra[@]}" "$out"
