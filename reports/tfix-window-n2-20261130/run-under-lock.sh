#!/usr/bin/env bash
# Qualification uniquement, aucun chrono. --dry-run n'ouvre pas la RTX.
set -euo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(realpath -e "$here/../..")
campaign="$root/build/chantier-nvidia"
upgrade="$campaign/upgrade-11.5-20261130"
stage="$upgrade/cert-exact-stage/stage"
cache="$upgrade/combined-11.5/profil/.cache/kirari/engines"
fixture=/tmp/kirari-tfix-window-n2.lA0mNq/fixtures
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
uuid=GPU-734b8f77-0247-bd1e-82eb-5a94bb031e31
driver=620.70.06
plans=("$cache/aji-v3-87a1f84e4d84800e2f5521e1207172f0593b1f12f9576e52004c22bd6e000ed2.engine"
       "$cache/aji-v3-c73f9a43b5f9cb3da6d1e3e5dfd0c1c930446d452a24afbf630023f30ebd0353.engine"
       "$cache/aji-v3-1e35c68045666a472bea2235266c180be7080690ee7f262ffc7cd559f6a13ace.engine"
       "$cache/aji-v3-d9b83bc11fc21e9ea2c64e71c12c08c40b18babc99d2784c2a6875b1e1524032.engine"
       "$campaign/tfix-partitions-gpu-N3-quality-20261130/plans/conf/N6/final.plan"
       "$campaign/tfix-partitions-head-n2-quality-20261130/plans/conf/N2/final.plan")
extra=(); verify_extra=(); timed=0; stock=0; cold_local=0
if [[ $# == 1 && $1 == --dry-run ]]; then mode=cpu; elif [[ $# == 2 && $1 == --local-authorized ]]; then mode=gpu; elif [[ $# == 3 && $1 == --local-authorized && $3 == --desktop-diagnostic ]]; then mode=gpu; extra=(--desktop-diagnostic); timed=1;
elif [[ $# == 3 && $1 == --local-authorized && $3 == --stock-quality ]]; then mode=gpu; extra=(--stock-quality); verify_extra=(--stock); stock=1;
elif [[ $# == 3 && $1 == --local-authorized && $3 == --stock-desktop-diagnostic ]]; then mode=gpu; extra=(--desktop-diagnostic); timed=1; stock=1;
elif [[ $# == 3 && $1 == --local-authorized && $3 == --local-cold-desktop-diagnostic ]]; then mode=gpu; extra=(--desktop-diagnostic); timed=1; stock=1; cold_local=1;
elif [[ $# == 2 && $1 == --dry-run && $2 == --stock ]]; then mode=cpu; stock=1;
elif [[ $# == 2 && $1 == --dry-run && $2 == --local-cold ]]; then mode=cpu; stock=1; cold_local=1; else
  echo 'Usage: run-under-lock.sh --dry-run [--stock|--local-cold] | --local-authorized DOSSIER_GPU_NEUF [--desktop-diagnostic|--stock-quality|--stock-desktop-diagnostic|--local-cold-desktop-diagnostic]' >&2; exit 64
fi
if [[ $stock == 1 ]]; then plans[4]="$cache/aji-v3-bcaf7814e639987eba482d9d9f24ba649d1db2d859a950118ef3741182e65688.engine"; fi
if [[ $cold_local == 1 ]]; then plans[5]="$here/candidate/gpu-cold-20261130/aji-v3-f9374a0ac5ce8eed6c2e1eb2aa7910397a8947283f3696a246a8ed204042fb3a.engine"; fi

export LD_LIBRARY_PATH="$stage:/opt/cuda/lib64"
"$py" -B - "$campaign" "$here" "$fixture" "$stock" "$cold_local" "${plans[@]}" <<'PY'
import hashlib,json,pathlib,sys
cfg=pathlib.Path(sys.argv[1]);here=pathlib.Path(sys.argv[2]);fixture=pathlib.Path(sys.argv[3]);stock=sys.argv[4]=='1';local=sys.argv[5]=='1';plans=list(map(pathlib.Path,sys.argv[6:]))
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(path,want):
    got=digest(path)
    if got!=want: raise SystemExit(f'SHA divergent : {path}: {got} != {want}')
runtime=json.loads((cfg/'tfix-partitions-head-n2-fixed-n6-desktop-20261130/runtime.json').read_text())
stage=pathlib.Path(runtime['stage'])
for f, want in runtime['files'].items():check(stage/f,want)
check('/opt/cuda/lib64/libcudart.so.13',runtime['cudart_sha'])
check('/opt/cuda/lib64/libnvJitLink.so.13',runtime['nvjitlink_sha'])
for path,want in zip(plans,['7bba9887c722616eab1942e42cc22b95901065038c3effdf53d4f195c8248c81',
 '6598ae5df100747fb10fe70694b152513915069f0eb36d841ef38e29d83d82f7',
 'd872ce071306f36fb6c10e1ed8567f9f6712e84f0f9bae1a8397be79e403972d',
 '123d8500c6f7b6027b79002510b00afdebbe0bde9821c65a7b08796ef94ea966',
 'c7e0a946af407d6da28dd5eaeb3a846ba0e9eeb8554af5855c4f4a889997d06b' if stock else 'ee788dc186f6b0c265f5c0f13c523a38ed53f765c5f2054d2ed80e0f374b69e5',
 'c1ef63345e431e7cc2a9667d2caeb0b78370ecaef5752eb499c087a2c65088c1' if local else 'a0ecae79d60ba037bec5b5aa7e8fb9ff4ed1d8f68ce0b624dd708b6638f2b18f']):check(path,want)
if local:
    r=json.loads((here/'candidate/gpu-cold-20261130/result.json').read_text())
    if not (r['cold_local'] and r['independent_window_exact'] and r['new_plan']==plans[5].name):raise SystemExit('qualification locale absente')
check(fixture/'manifest.json',digest(here/'fixture-manifest.json'))
for w in json.loads((fixture/'manifest.json').read_text())['windows']:
    for file, proof in w['files'].items():check(fixture/file,proof['sha256'])
print('SHA 6 plans, runtime exact et six fichiers fixtures vérifiés')
PY
"$here/window" --layout
if [[ $mode == cpu ]]; then exit 0; fi

out=$(realpath -m -- "$2")
[[ $(dirname -- "$out") == "$here" && ! -e $out ]] || exit 64
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$campaign/rtx.lock"
flock -n -x 8
mkdir "$out"
export CUDA_VISIBLE_DEVICES="$uuid"
snapshot(){ nvidia-smi -i "$uuid" --query-gpu=uuid,name,driver_version,temperature.gpu,power.draw,utilization.gpu,memory.used,memory.total --format=csv; }
[[ $(nvidia-smi -i "$uuid" --query-gpu=driver_version --format=csv,noheader) == "$driver" ]]
snapshot > "$out/gpu-before.csv"
monitor=''
finish(){ if [[ -n $monitor ]]; then kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; fi; snapshot > "$out/gpu-after.csv"; }
trap finish EXIT
if [[ $timed == 1 ]]; then
  nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv > "$out/compute-before.csv"
  nvidia-smi -i "$uuid" --query-gpu=timestamp,uuid,temperature.gpu,power.draw,utilization.gpu,utilization.memory,memory.used,pstate,clocks.sm,clocks.mem,display_active --format=csv --loop-ms=250 > "$out/gpu-during.csv" & monitor=$!
fi
ldd "$here/window" > "$out/loader.txt"
sha256sum "$here/window" "${plans[@]}" > "$out/inputs.sha256"
printf '%q ' "$here/window" "${plans[@]}" "$fixture" "$out/raw" "${extra[@]}" > "$out/command.sh"
timeout --kill-after=5s 150s "$here/window" "${plans[@]}" "$fixture" "$out/raw" "${extra[@]}" > "$out/window.log" 2>&1
CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 "$py" -B "$here/fixtures.py" "$fixture" --verify "$out/raw" "${verify_extra[@]}" > "$out/oracle.json"
if [[ $timed == 0 ]]; then printf 'PASS: stabilité direct/capture et oracle; aucun chrono\n' | tee "$out/status.txt"; else
  kill "$monitor" 2>/dev/null || true; wait "$monitor" 2>/dev/null || true; monitor=''
  nvidia-smi -i "$uuid" --query-compute-apps=gpu_uuid,pid,process_name,used_gpu_memory --format=csv > "$out/compute-after.csv"
  snapshot > "$out/gpu-after.csv"
  CUDA_VISIBLE_DEVICES='' "$py" -B "$here/summarize_timing.py" "$out" > "$out/summary.json"
  printf 'PASS: parité de fenêtre, oracle et chronos diagnostiques bureau actif\n' | tee "$out/status.txt"
fi
