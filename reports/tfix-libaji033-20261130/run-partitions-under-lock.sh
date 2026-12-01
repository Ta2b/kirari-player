#!/usr/bin/env bash
# Ne lancer que sur créneau GPU explicitement autorisé ; aucun build produit ou source modifié.
set -euo pipefail
[[ $# -ge 3 && $# -le 5 && $1 == --local-authorized && (${5:-} == '' || ${5:-} == --quality-only) ]] || {
  echo 'usage: bash run-partitions-under-lock.sh --local-authorized CPU_DIR GPU_DIR [3,2,1 [--quality-only]]' >&2; exit 64;
}
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -e "$here/../..")
cpu=$(realpath -e -- "$2")
out=$(realpath -m -- "$3")
[[ $(dirname "$out") == "$root/build/chantier-nvidia" ]]
if [[ ${4:-} == --time-verified ]]; then
  [[ $# == 4 && -f $out/decision.json ]]
else
  [[ ! -e $out ]]
fi
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
"$py" -B "$here/partition_driver.py" verify-cpu "$cpu"
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
if [[ ${4:-} == --time-verified ]]; then
  exec "$py" -B "$here/partition_driver.py" time-verified "$cpu" "$out"
fi
args=(--batches "${4:-3}")
[[ $# -lt 5 ]] || args+=(--quality-only)
exec "$py" -B "$here/partition_driver.py" run-gpu "$cpu" "$out" "${args[@]}"
