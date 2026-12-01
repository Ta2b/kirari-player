#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
archive=/home/ta2b/.codex/worktrees/kirari-165hz/Ultimate-Anime-VideoPlayer/build
weights="$archive/span-c64-toits/poids-deux.bin"
activations="$archive/span-zml.caeXaa/mesure-f2-gemm/activations.f16"
grep -qx 'Contrôle statique: GO' static.log
sha256sum "$weights" "$activations" >inputs.sha256
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw,memory.used --format=csv >gpu-avant.csv
LD_LIBRARY_PATH="/opt/cuda/lib64${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" ./bench "$weights" "$activations" | tee resultats.csv
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,clocks.gr,clocks.mem,power.draw,memory.used --format=csv >gpu-apres.csv
python check_bench.py resultats.csv | tee synthese.log
