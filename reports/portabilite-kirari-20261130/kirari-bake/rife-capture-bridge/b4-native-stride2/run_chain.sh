#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 7 ]]; then
  echo 'usage : bash run_chain.sh capture répertoire_binaire résiduels_binaires fixture_résiduelle fixture_tête tête_spv sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
capture=$1
bin=$2
residual=$3
residual_cuda=$4
head_cuda=$5
head_spv=$6
out=$7
mkdir -- "$out"

device=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
printf '%s\n' "$device" | tee "$out/device.txt"
[[ $device == 'NVIDIA GeForce RTX 4070 Ti, 620.73.04' ]]
nvidia-smi --query-compute-apps=pid --format=csv,noheader > "$out/processes-before.txt"
timeout -k 3s 30s bash "$capture/run.sh" > "$out/cuda.log" 2>&1
native="$capture/nia-b4-native"
timeout -k 3s 25s "$bin/check_gpu" "$bin/b4-stride2-coop.spv" coop "$native" "$out/stride2.f16" \
  > "$out/vulkan-stride2.log" 2>&1
python3 -B "$here/prepare_residual.py" "$native" "$residual_cuda" "$out/stride2.f16" "$out/fixture-residual" \
  > "$out/raccord-residual.log"
timeout -k 3s 25s "$residual/check_gpu" "$residual/b4-resident-coop.spv" coop chain \
  "$out/fixture-residual" "$out/residual.f16" > "$out/vulkan-residual.log" 2>&1
python3 -B "$here/../b4-native-residual/prepare_head.py" "$residual_cuda" "$head_cuda" "$out/residual.f16" "$out/fixture-head" \
  > "$out/raccord-head.log"
timeout -k 3s 25s "$residual/check_head" "$head_spv" --cooperative --full-native "$out/fixture-head" \
  > "$out/vulkan-head.log" 2>&1
cat "$out"/{cuda,vulkan-stride2,raccord-residual,vulkan-residual,raccord-head,vulkan-head}.log

# La sonde de tête et celle des résiduels servent aussi en diagnostic. Imposer
# ici les seuils de la parité B4, après avoir affiché leurs résultats complets.
python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

def lines(name, prefix):
    return [dict(word.split("=", 1) for word in line.split())
            for line in (root / name).read_text().splitlines() if line.startswith(prefix)]

def require(condition, message):
    if not condition:
        raise SystemExit(message)

stride = lines("vulkan-stride2.log", "words=")
require(len(stride) == 1 and stride[0]["words"] == "4177920" and stride[0]["differing"] == "0",
        "Sortie CUDA/Vulkan 66 différente")
layers = lines("vulkan-residual.log", "layer=")
require([int(layer["layer"]) for layer in layers] == list(range(8)) and
        all(layer["words"] == "4177920" and layer["differing"] == "0" for layer in layers),
        "Sortie CUDA/Vulkan résiduelle différente")
head, = lines("vulkan-head.log", "grid=")
require(head["elements"] == "10444800" and head["flow_differing_words"] == "0" and
        head["mask_above_one_ulp"] == "0" and int(head["mask_max_fp16_ulp"]) <= 1 and
        int(head["mask_differing_words"]) <= 30, "Parité de tête au-delà du témoin qualifié")
print("B4 : conv66 et 8 résiduels exacts ; tête conforme au témoin")
PY
