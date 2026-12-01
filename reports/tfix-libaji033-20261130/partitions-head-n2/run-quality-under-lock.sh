#!/usr/bin/env bash
# Parité uniquement, après autorisation explicite d'un créneau GPU.
set -euo pipefail
if [[ $# != 2 || $1 != --local-authorized ]]; then
  echo 'usage : bash run-quality-under-lock.sh --local-authorized DOSSIER_GPU_NEUF' >&2
  exit 64
fi
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
campaign=$(realpath -e "$here/../../../build/chantier-nvidia")
out=$(realpath -m -- "$2")
[[ $(dirname -- "$out") == "$campaign" && ! -e $out ]] || exit 64
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$campaign/rtx.lock"
flock -n -x 8
exec "$py" -B "$here/head_n2.py" quality-only --local-authorized "$out"
