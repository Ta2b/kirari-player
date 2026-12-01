#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 9 ]]; then
  echo 'usage : bash run_chain.sh capture bin65 bin66 cuda66 bin_résiduels cuda_résiduels tête_spv cuda_tête sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
capture=$1
bin=$2
stride=$3
stride_cuda=$4
residual=$5
residual_cuda=$6
head_spv=$7
head_cuda=$8
out=$9
mkdir -- "$out"

device=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
printf '%s\n' "$device" | tee "$out/device.txt"
[[ $device == 'NVIDIA GeForce RTX 4070 Ti, 620.73.04' ]]
timeout -k 3s 30s bash "$capture/run.sh" > "$out/cuda.log" 2>&1
native="$capture/nia-b4-native"
timeout -k 3s 35s "$bin/check_gpu" "$bin/glue65-coop.spv" "$native" "$out/glue" \
  > "$out/vulkan-glue.log" 2>&1
python3 -B "$here/prepare_stride.py" "$native" "$stride_cuda" "$head_cuda" "$out/glue" "$out/fixture-stride" \
  > "$out/raccord-stride.log"
timeout -k 3s 25s "$stride/check_gpu" "$stride/b4-stride2-coop.spv" coop "$out/fixture-stride" "$out/stride2.f16" \
  > "$out/vulkan-stride.log" 2>&1
python3 -B "$here/../b4-native-stride2/prepare_residual.py" "$out/fixture-stride" \
  "$residual_cuda" "$out/stride2.f16" "$out/fixture-residual" > "$out/raccord-residual.log"
timeout -k 3s 25s "$residual/check_gpu" "$residual/b4-resident-coop.spv" coop chain "$out/fixture-residual" \
  "$out/residual.f16" > "$out/vulkan-residual.log" 2>&1
python3 -B "$here/../b4-native-residual/prepare_head.py" "$residual_cuda" "$head_cuda" "$out/residual.f16" \
  "$out/fixture-head" > "$out/raccord-head.log"
ln -sfn -- "$(realpath -- "$out/glue/compact.f16")" "$out/fixture-head/accumulated.f16"
timeout -k 3s 25s "$residual/check_head" "$head_spv" --cooperative --full-native "$out/fixture-head" \
  > "$out/vulkan-head.log" 2>&1
cat "$out"/{cuda,vulkan-glue,raccord-stride,vulkan-stride,raccord-residual,vulkan-residual,raccord-head,vulkan-head}.log

python3 -B - "$out" <<'PY'
from pathlib import Path
import sys

root = Path(sys.argv[1])

def lines(name, prefix):
    return [dict(word.split("=", 1) for word in line.split())
            for line in (root / name).read_text().splitlines() if line.startswith(prefix)]

layers = lines("vulkan-residual.log", "layer=")
if [int(layer["layer"]) for layer in layers] != list(range(8)) or any(
        layer["words"] != "4177920" or layer["differing"] != "0" for layer in layers):
    raise SystemExit("Sortie CUDA/Vulkan résiduelle différente")
head, = lines("vulkan-head.log", "grid=")
if head["elements"] != "10444800" or head["flow_differing_words"] != "0" or (
        head["mask_above_one_ulp"] != "0" or int(head["mask_max_fp16_ulp"]) > 1 or
        int(head["mask_differing_words"]) > 30):
    raise SystemExit("Parité de tête au-delà du témoin qualifié")
print("B4 : colle et convolutions exactes ; tête alimentée par les deux sorties Vulkan")
PY
