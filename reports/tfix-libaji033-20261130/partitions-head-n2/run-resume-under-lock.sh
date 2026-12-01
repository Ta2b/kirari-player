#!/usr/bin/env bash
set -euo pipefail
if [[ $# != 3 && $# != 4 ]] || [[ $1 != --local-authorized || $# == 4 && $4 != --trace-pair ]]; then
  echo 'usage : bash run-resume-under-lock.sh --local-authorized FIXTURES SORTIE_NEUVE [--trace-pair]' >&2
  exit 64
fi
job=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
campaign=$(realpath -e "$job/../../../build/chantier-nvidia")
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$campaign/rtx.lock"
flock -n -x 8
export CUDA_VISIBLE_DEVICES=GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
extra=()
if [[ $# == 4 ]]; then extra+=(--trace-pair); fi
exec /home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python -B "$job/resume_driver.py" "$2" \
  --local-authorized --output "$3" "${extra[@]}"
