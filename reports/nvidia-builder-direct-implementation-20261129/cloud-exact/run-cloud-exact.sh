#!/usr/bin/env bash
# Qualifie UNIQUEMENT le module de l'artefact cloud exact. GPU sur créneau explicite, jamais en cache utilisateur.
set -euo pipefail
[[ $# -ge 4 && $# -le 5 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
here=$(cd "$(dirname "$0")" && pwd)
archive=$(realpath -- "$2")
lock=$(realpath -- "$3")
out=$(realpath -m -- "$4")
[[ $(dirname "$out") == "$root/build/chantier-nvidia" && ! -e $out ]] || exit 64
[[ $# == 4 || $5 == --motion ]] || exit 64
guard() {
  local name rc
  for name in kirari trtexec nvcc; do
    rc=0; pgrep -x "$name" >/dev/null || rc=$?
    [[ $rc == 1 ]] || return 75
  done
}
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8
guard
python3 "$here/stage.py" "$archive" "$lock" "$out"
verify_on_exit() {
  local status=$?
  python3 "$here/stage.py" --verify "$out" >> "$out/stage-rechecks.log" 2>&1 || status=1
  exit "$status"
}
trap verify_on_exit EXIT
stage="$out/stage"
bin="$stage/kirari"
for module in kirari_backend_tensorrt.so kirari_backend_vulkan.so; do
  objdump -d --disassemble=kirari_backend_abi "$stage/$module" > "$out/$module.abi.txt"
  objdump -d --disassemble=kirari_backend_layout "$stage/$module" > "$out/$module.layout.txt"
  grep -Fq '$0x42,%eax' "$out/$module.abi.txt"
  grep -Fq '$0xb7be1118b57903de,%rax' "$out/$module.layout.txt"
done
env LD_LIBRARY_PATH="$stage" ldd "$stage/kirari_backend_tensorrt.so" > "$out/tensorrt.ldd.txt"
env LD_LIBRARY_PATH="$stage" ldd "$bin" > "$out/player.ldd.txt"
! grep -Fq 'not found' "$out/tensorrt.ldd.txt" "$out/player.ldd.txt"
grep -Fq "libnvinfer.so.11 => $stage/libnvinfer.so.11" "$out/tensorrt.ldd.txt"
env LD_LIBRARY_PATH="$stage" "$stage/trtexec" --help > "$out/trtexec-help.log" 2>&1
grep -Eq 'TensorRT v110300.*b99' "$out/trtexec-help.log"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-before.csv"
profile="$out/profil"
mkdir -p "$profile/tmp"
phases=(empty-cache cold warm)
[[ $# == 4 ]] || phases+=(rife-cold rife-warm drba-cold drba-warm)
for phase in "${phases[@]}"; do
  python3 - "$root" "$out/settings-$phase" <<'PY'
import importlib.util, pathlib, sys
root, settings = map(pathlib.Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('combine', root / 'build/chantier-nvidia/lecture-combinee.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
mod.configure(settings, 'tensorrt', grade=False)
PY
done
source=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv
model="$stage/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
sha256sum "$source" "$model" > "$out/fixtures.sha256"
for phase in "${phases[@]}"; do
  guard
  python3 "$here/stage.py" --verify "$out" >> "$out/stage-rechecks.log"
  extra=()
  case "$phase" in empty-cache|*warm) extra+=(--trt-cache-only);; esac
  case "$phase" in
    rife-*) motion=(--rife=2 --motion=rife "--rife-model=$stage/models/rife/rife_v4.22_lite.onnx");;
    drba-*) motion=(--rife=2 --motion=drba "--rife-model=$stage/models/rife/rife_v4.22_lite.onnx");;
    *) motion=(--rife=0);;
  esac
  argv=("$bin" play "$source" --debug --mute --no-resume --window=1280x720 --present=open --seconds=2 --sdr --work-height=360
        "--model=$model" --no-span-native "${motion[@]}" "--data-dir=$out/settings-$phase" "--stats=$out/$phase.tsv"
        "--bench-out=$out/$phase.toml" --no-scene-map "${extra[@]}")
  printf '%q ' "${argv[@]}" > "$out/$phase.command.sh"
  printf '\n' >> "$out/$phase.command.sh"
  code=0
  env LD_LIBRARY_PATH="$stage" HOME="$profile" TMPDIR="$profile/tmp" TEMP="$profile/tmp" TMP="$profile/tmp" \
    XDG_DATA_HOME="$profile/.local/share" XDG_CONFIG_HOME="$profile/.config" XDG_CACHE_HOME="$profile/.cache" \
    XDG_STATE_HOME="$profile/.local/state" timeout --kill-after=10s 12m "${argv[@]}" > "$out/$phase.log" 2>&1 || code=$?
  printf '%d\n' "$code" > "$out/$phase.exit"
  guard
  if [[ $phase == empty-cache ]]; then
    [[ $code == 1 ]]
    grep -Fq 'plans en cache uniquement, constructeur désactivé' "$out/$phase.log"
    grep -Fq 'plan TensorRT absent ou invalide ; construction locale désactivée' "$out/$phase.log"
    ! grep -q 'construction de' "$out/$phase.log"
  else
    [[ $code == 0 ]] || exit "$code"
    grep -Fq 'TensorRT 110300 sur NVIDIA GeForce RTX 4070 Ti' "$out/$phase.log"
    grep -Eq 'stabilisation temporelle light (fusionnée )?:.*réseau à demi-taille' "$out/$phase.log"
    ! grep -Eqi 'DeviceLost|lecture sans elle|RIFE à la place' "$out/$phase.log"
    case "$phase" in
      rife-*) grep -Fq 'RIFE fusionné chargé' "$out/$phase.log";;
      drba-*)
        grep -Fq 'DistilDRBA fusionné' "$out/$phase.log"
        # Travail forcé 360p, SPAN ×2 720p : ne jamais admettre une construction DRBA 4K.
        ! grep -Eq 'distil_drba.*(3840x2176|2176x3840)' "$out/$phase.log";;
    esac
    python3 - "$out/$phase.toml" <<'PY'
import sys, tomllib
with open(sys.argv[1], 'rb') as f:
    report = tomllib.load(f)
if not (report['engine'] == 'tensorrt' and report['span_variant'] == 'FP16' and report['new_frames'] > 0
        and report['work_height'] == 360 and '4070 Ti' in report['gpu']):
    raise SystemExit('lecture backend/route/présentation inattendue')
PY
  fi
  find "$profile/.cache/kirari" -type f \( -name '*.engine' -o -name '*timing*.cache' \) -print0 \
    | sort -z | xargs -0 -r sha256sum > "$out/$phase.cache.sha256"
  case "$phase" in
    cold) [[ $(grep -c 'construction de' "$out/cold.log") == 6 ]];;
    warm) [[ $(grep -c 'moteur en cache' "$out/warm.log") == 6 ]];;
    *-cold) grep -q 'construction de' "$out/$phase.log";;
  esac
  case "$phase" in
    warm) diff -u "$out/cold.cache.sha256" "$out/warm.cache.sha256";;
    *-warm) diff -u "$out/${phase%-warm}-cold.cache.sha256" "$out/$phase.cache.sha256";;
  esac
  case "$phase" in *warm) ! grep -q 'construction de' "$out/$phase.log";; esac
done
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-after.csv"
