#!/usr/bin/env bash
# Dépendances ORT/ONNX locales réutilisées sans installation.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
py_dirs=/home/ta2b/.cache/uv/archive-v0
package_dirs=(fGsD5C5jyYi8kFme l_3Pi4cCA7cfr3jC 21e5rICDFvujBkeT Apy1j9HeKroQHtGf)
python_paths=()
for package_dir in "${package_dirs[@]}"; do
  [[ -d "$py_dirs/$package_dir" ]] || { echo 'Bibliothèques ONNX/ORT locales indisponibles.' >&2; exit 1; }
  python_paths+=("$py_dirs/$package_dir")
done
paths=$(IFS=:; printf '%s' "${python_paths[*]}")
export PYTHONPATH="$paths${PYTHONPATH:+:$PYTHONPATH}"
if [[ ${1:-} == --prepare ]]; then
  shift
  CUDA_VISIBLE_DEVICES='' exec python3 -B "$here/physical_oracle.py" "$@"
fi
exec python3 -B "$here/replay.py" --oracle /tmp/kirari-rife-shortlist-fp32-v1 "$@"
