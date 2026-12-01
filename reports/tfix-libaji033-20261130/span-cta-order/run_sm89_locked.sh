#!/usr/bin/env bash
# Préparation sur CPU, puis exécution au créneau GPU exclusif autorisé.
set -euo pipefail
mode=${1:-}
if ! [[ ( $# == 1 && ( $mode == --prepare || $mode == --gpu ) ) || ( $# == 2 && $mode == --gpu ) ]]; then
  echo 'Usage : bash run_sm89_locked.sh --prepare | --gpu [dossier-préparé]' >&2
  exit 64
fi
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(realpath -e "$kit/../../..")
stable="$repo/build/chantier-nvidia/upgrade-11.5-20261130/rc115-stack-only-candidate"
archive=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
weights="$archive/span-c64-toits/poids-deux.bin"
activation="$archive/span-zml.caeXaa/mesure-f2-gemm/activations.f16"
base=fb6b1b58d4d3054904bbaff3ec60e23b322b2168
cuda=/opt/cuda/bin

prepare() {
  [[ $(git -C "$stable" rev-parse HEAD) == "$base" ]]
  git -C "$stable" diff --exit-code "$base" -- src
  sha256sum --check --strict "$kit/../../span-rows-c64-20261129/inputs.sha256"
  prepared=$(mktemp -d "$kit/release-sm89.XXXXXX")
  printf 'Banc Release : %s\n' "$prepared"
  local source="$stable/src/gpu/cuda/backend/span_native_wino_vertical.cuh"
  python3 -B "$kit/test_header.py" "$source"
  python3 -B "$kit/header.py" "$source" > "$prepared/span_vertical_reverse.cuh"
  { printf '%s\n' "$base"; "$cuda/nvcc" --version; "$cuda/ptxas" --version; /usr/bin/g++-14 --version; } \
    > "$prepared/versions.log"
  local build=("$cuda/nvcc" -ccbin /usr/bin/g++-14 -std=c++20 -gencode arch=compute_89,code=sm_89
    -O3 -DNDEBUG -lineinfo -Xptxas=--verbose,--warn-on-spills -Werror=all-warnings -Xcompiler=-Wall,-Wextra
    -I"$stable/src" -I"$kit" -I"$prepared" "$kit/bench.cu" -o "$prepared/bench")
  printf '%q ' "${build[@]}" > "$prepared/build.command"
  printf '\n' >> "$prepared/build.command"
  timeout 120s "${build[@]}" 2> "$prepared/ptxas.log"
  "$cuda/cuobjdump" --dump-resource-usage "$prepared/bench" > "$prepared/resources.log"
  "$cuda/cuobjdump" --dump-sass "$prepared/bench" |
    python3 -B "$kit/check_static.py" "$prepared/ptxas.log" | tee "$prepared/static.log"
  sha256sum "$source" "$kit/"{bench.cu,cta_geometry.h,header.py,check_static.py,run_sm89_locked.sh} \
    "$prepared/"{bench,span_vertical_reverse.cuh,ptxas.log,resources.log,static.log,versions.log,build.command} \
    "$weights" "$activation" > "$prepared/manifest.sha256"
}

if [[ $# == 2 ]]; then
  prepared=$(realpath -e -- "$2")
  sha256sum --check --strict "$prepared/manifest.sha256"
else
  prepare
fi
[[ $mode == --gpu ]] || exit 0
ncu=$(command -v ncu)
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$repo/build/chantier-nvidia/rtx.lock"
flock -n -x 8
[[ $(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits) == 8.9 ]]
compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
[[ -z $compute_pids ]] || { printf 'Contextes CUDA actifs, arrêt : %s\n' "$compute_pids" >&2; exit 75; }
export CUDA_VISIBLE_DEVICES=0
export LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
out=$(mktemp -d "$kit/gpu-sm89.XXXXXX")
printf 'Résultats : %s\n' "$out"

{ cat "$prepared/versions.log"; "$ncu" --version; "$cuda/compute-sanitizer" --version; } > "$out/versions.log"
cp -- "$prepared/manifest.sha256" "$out/manifest.sha256"
bench=("$prepared/bench" "$weights" "$activation")

timeout 60s "${bench[@]}" --parity | tee "$out/parity.log"
for tool in memcheck initcheck racecheck synccheck; do
  timeout 90s "$cuda/compute-sanitizer" --tool "$tool" --error-exitcode 9 "${bench[@]}" --odd-only \
    > "$out/$tool.log" 2>&1
done
timeout 90s "$cuda/compute-sanitizer" --tool memcheck --error-exitcode 9 "${bench[@]}" --parity \
  > "$out/memcheck-full.log" 2>&1

for metric in lts__t_sectors_op_read.sum lts__t_sectors_op_read_lookup_hit.sum dram__bytes_read.sum; do
  for repeat in A0 B0 B1 A1; do
    timeout 75s "$ncu" --replay-mode kernel --cache-control none --kernel-name 'regex:convolution' \
      --launch-skip 1 --launch-count 1 --metrics "$metric" --csv --log-file "$out/ncu-$metric-$repeat.csv" \
      "${bench[@]}" "--profile-${repeat:0:1}" > "$out/ncu-$metric-$repeat.log" 2>&1
  done
done
telemetry() {
  nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.sm,power.draw,memory.used --format=csv
}
telemetry > "$out/telemetry-before.csv"
timeout 60s "${bench[@]}" --bench | tee "$out/abba.log"
telemetry > "$out/telemetry-after.csv"
python3 -B "$kit/../gmfss-cta-order/summarize.py" "$out/abba.log" | tee "$out/latency-gate.log"
