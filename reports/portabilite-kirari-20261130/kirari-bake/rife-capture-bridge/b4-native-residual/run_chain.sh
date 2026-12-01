#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 6 ]]; then
  echo 'usage : bash run_chain.sh capture répertoire_binaire tête_spv sonde_tête fixture_tête sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
capture=$1
bin=$2
head_spv=$3
head_probe=$4
head_cuda=$5
out=$6
mkdir -- "$out"

device=$(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader)
printf '%s\n' "$device" | tee "$out/device.txt"
[[ $device == 'NVIDIA GeForce RTX 4070 Ti, 620.73.04' ]]
nvidia-smi --query-compute-apps=pid --format=csv,noheader > "$out/processes-before.txt"

timeout -k 3s 30s bash "$capture/run.sh" > "$out/cuda.log" 2>&1
native="$capture/nia-b4-native"
timeout -k 3s 25s "$bin/check_gpu" "$bin/b4-resident-coop.spv" coop same "$native" "$out/same.f16" \
  > "$out/vulkan-same.log" 2>&1
timeout -k 3s 25s "$bin/check_gpu" "$bin/b4-resident-coop.spv" coop chain "$native" "$out/chain.f16" \
  > "$out/vulkan-chain.log" 2>&1
python3 -B "$here/prepare_head.py" "$native" "$head_cuda" "$out/chain.f16" "$out/fixture-head" > "$out/raccord.log"
timeout -k 3s 25s "$head_probe" "$head_spv" --cooperative --full-native "$out/fixture-head" > "$out/head.log" 2>&1
cat "$out"/{cuda,vulkan-same,vulkan-chain,raccord,head}.log
