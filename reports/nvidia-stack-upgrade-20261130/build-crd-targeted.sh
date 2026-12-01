#!/usr/bin/env bash
# Preuve de compilation CPU ciblée, sans toucher au build stock ni à sa garde de build complet.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
upgrade="$root/build/chantier-nvidia/upgrade-11.5-20261130"
stock="$upgrade/build"
out="$upgrade/crd-targeted-build"
cache="$stock/CMakeCache.txt"
ninja=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[^=]*=//p' "$cache")
prefix=src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt_kernels.dir
mode=${1:---new}
[[ $# -le 1 && -x "$ninja" && ! -L "$out" ]]
[[ $mode == --new || $mode == --continue-net ]]
bash "$root/reports/nvidia-stack-upgrade-20261130/config-build-crd.sh" --plan >/dev/null

# Deux unités CUDA à la fois dans la campagne, une seule compilation à la fois.
# 100 Mio couvrent largement les objets ciblés et leurs fichiers temporaires.
avail=$(df -Pk "$upgrade" | awk 'NR==2 {print $4}')
(( avail >= 100 * 1024 ))
if [[ $mode == --new ]]; then
  [[ ! -e "$out" ]]
  mkdir "$out" "$out/tmp"
else
  [[ -d "$out/tmp" && ! -e "$out/crd-rife_native_net.cmd" ]]
  [[ $(wc -l < "$out/objects.sha256") == 3 ]]
  sha256sum -c --status "$out/objects.sha256"
  sed -n '2,4p' "$out/tools.log" | sha256sum -c --status
fi
export TMPDIR="$out/tmp"
export KIRARI_AB_RIFE_D1_CRD=0

if [[ $mode == --new ]]; then {
  echo 'Base de sources : 6a7fe551b8b9d149272efc0d48335818050f08fb + pile stock 11.5 gelée'
  sha256sum "$cache" "$stock/build.ninja" "$stock/CMakeFiles/rules.ninja"
  /opt/cuda/bin/nvcc --version
  /opt/cuda/bin/ptxas --version
  /usr/bin/c++ --version
} | tee "$out/tools.log"; fi

for stem in rife_native_glue rife_native_net; do
  object="$prefix/$stem.cu.o"
  raw=$("$ninja" -C "$stock" -t commands -s "$object")
  [[ $raw == /opt/cuda/bin/nvcc* && $raw != *$'\n'* && $raw == *" --ptxas-options=--verbose,--warn-on-spills "* && $raw == *'code=[sm_89]'* ]]
  for variant in stock crd; do
    if [[ $mode == --continue-net && $variant-$stem != crd-rife_native_net ]]; then continue; fi
    command=${raw//"$object"/"$out/$variant-$stem.cu.o"}
    command=${command//"$stock"/"$out"}
    if [[ $variant == crd ]]; then command=${command//"$upgrade/src"/"$upgrade/crd-src"}; fi
    printf '%s\n' "$command" | tee "$out/$variant-$stem.cmd"
    (cd "$out"; bash -c "$command") > "$out/$variant-$stem.ptxas.log" 2>&1 || {
      tail -40 "$out/$variant-$stem.ptxas.log" >&2
      exit 1
    }
    sha256sum "$out/$variant-$stem.cu.o" | tee -a "$out/objects.sha256"
    # native_net contient l'orchestration ; ptxas peut n'y imprimer que « 0 bytes gmem ».
    /opt/cuda/bin/cuobjdump --list-elf "$out/$variant-$stem.cu.o" | tee "$out/$variant-$stem.elf.log"
    grep -Fq '.sm_89.cubin' "$out/$variant-$stem.elf.log"
  done
done
printf '%s\n' 'Compilation ciblée stock/CRD : quatre objets, aucune exécution GPU.'
