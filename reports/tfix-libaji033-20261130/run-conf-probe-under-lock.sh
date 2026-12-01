#!/usr/bin/env bash
# Préparation CPU indépendante, puis qualification du seul filtre sur créneau autorisé.
set -euo pipefail
umask 077

usage() {
  echo 'usage: bash run-conf-probe-under-lock.sh {prepare|--local-authorized} DOSSIER_CONF_PROBE' >&2
  exit 64
}

[[ $# == 2 && ( $1 == prepare || $1 == --local-authorized ) ]] || usage
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -e -- "$here/../..")
out=$(realpath -m -- "$2")
[[ $(dirname -- "$out") == "$here" && $(basename -- "$out") == conf-probe-* ]] || usage
nvcc=/opt/cuda/bin/nvcc
sanitizer=/opt/cuda/bin/compute-sanitizer
fixture=(python3 -E -B "$here/conf_probe_fixture.py")
compile=("$nvcc" -O3 -DNDEBUG -std=c++20 -arch=sm_89 -lineinfo
  --ptxas-options=--verbose,--warn-on-spills -Werror=all-warnings
  "$here/conf_filter_probe.cu" -o "$out/probe")

if [[ $1 == prepare ]]; then
  mkdir -- "$out"
  "$nvcc" --version > "$out/nvcc.txt"
  /opt/cuda/bin/ptxas --version > "$out/ptxas-version.txt"
  "$sanitizer" --version > "$out/compute-sanitizer.txt"
  python3 -E -B -c 'import numpy, sys; print(sys.version); print("NumPy", numpy.__version__)' > "$out/python.txt"
  git -C "$root" rev-parse HEAD > "$out/commit.txt"
  printf '%q ' "${compile[@]}" > "$out/compile.command.txt"
  printf '\n' >> "$out/compile.command.txt"
  "${compile[@]}" > "$out/ptxas.log" 2>&1
  "${fixture[@]}" prepare "$out/partial" --case random-34x62 --supports 6
  "${fixture[@]}" prepare "$out/production" --case random-540x960 --supports 6
  cmp "$here/conf_filter_tile.cuh" "$here/conf-product-candidate/src/gpu/cuda/backend/tfix_conf_filter_tile.cuh"
  sha256sum "$out/probe" "$here/conf_filter_probe.cu" "$here/conf_filter_tile.cuh" \
    "$here/conf-product-candidate/src/gpu/cuda/backend/tfix_conf_filter_tile.cuh" \
    "$here/conf_probe_fixture.py" "$here/conf_filter_cpu.py" "$here/test_conf_filter_cpu.py" "$here/${BASH_SOURCE[0]##*/}" \
    "$out/partial/fixture.json" "$out/partial/input.f16" \
    "$out/production/fixture.json" "$out/production/input.f16" > "$out/prepared.sha256"
  echo "Sonde et fixtures prêtes (CPU seul) : $out"
  exit 0
fi

sha256sum --check --quiet "$out/prepared.sha256"
[[ ! -e $out/gpu && ! -L $out/gpu ]]
# Même ordre que les autres bancs du poste ; aucun des deux verrous n'est créé ou remplacé.
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9 || { echo 'Verrou GPU ZML occupé.' >&2; exit 75; }
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8 || { echo 'Verrou GPU RTX occupé.' >&2; exit 75; }
gpu="$out/gpu"
mkdir -- "$gpu" "$gpu/partial" "$gpu/production"
for sample in partial production; do
  ln -s -- "$out/$sample/input.f16" "$out/$sample/fixture.json" "$gpu/$sample/"
done

run() {
  local name=$1 seconds=$2 rc=0
  shift 2
  printf '%q ' "$@" > "$gpu/$name.command.txt"
  printf '\n' >> "$gpu/$name.command.txt"
  timeout --kill-after=5s "$seconds" "$@" > "$gpu/$name.log" 2>&1 || rc=$?
  printf '%s\t%d\n' "$name" "$rc" | tee -a "$gpu/exit-codes.tsv"
  (( rc == 0 )) || { echo "Échec : $gpu/$name.log" >&2; return "$rc"; }
}

run materiel 10s nvidia-smi --query-gpu=name,driver_version --format=csv
run partial-probe 30s "$out/probe" 6 34 62 "$gpu/partial/input.f16" "$gpu/partial/output.f32"
run partial-oracle 20s "${fixture[@]}" verify "$gpu/partial"
for tool in memcheck racecheck synccheck initcheck; do
  flags=()
  case $tool in
    memcheck) flags=(--padding 32) ;;
    racecheck) flags=(--racecheck-detect-level info) ;;
    initcheck) flags=(--initcheck-address-space all) ;;
  esac
  run "$tool" 60s "$sanitizer" --error-exitcode 1 --tool "$tool" "${flags[@]}" "$out/probe" \
    6 34 62 "$gpu/partial/input.f16" "$gpu/partial/$tool.f32"
  # Racecheck publie un résumé distinct. Ne pas accepter un processus sans activité ni résumé.
  if [[ $tool == racecheck ]]; then
    summary='^========= (RACECHECK SUMMARY: 0 hazards displayed|ERROR SUMMARY: 0 errors)'
  else
    summary='^========= ERROR SUMMARY: 0 errors'
  fi
  rg -q "$summary" "$gpu/$tool.log" || { echo "Résumé sanitizer absent ou non nul : $gpu/$tool.log" >&2; exit 1; }
  cmp "$gpu/partial/output.f32" "$gpu/partial/$tool.f32"
done
run production-probe 30s "$out/probe" 6 540 960 "$gpu/production/input.f16" "$gpu/production/output.f32"
run production-oracle 60s "${fixture[@]}" verify "$gpu/production"
sha256sum "$gpu/partial"/*.f32 "$gpu/production/output.f32" \
  "$gpu/partial/verification.json" "$gpu/production/verification.json" > "$gpu/results.sha256"
echo "Parité du filtre isolé et quatre sanitizers validés : $gpu"
