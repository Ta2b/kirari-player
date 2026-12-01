#!/usr/bin/env bash
# Qualification locale, avec constructeur brut NVIDIA exact et cache privé neuf.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
bin="$build/src/app/kirari"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]] || exit 64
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
mkdir -p "$out" "$out/profil/tmp"
[[ $(sha256sum "$build/src/app/trtexec" | cut -d' ' -f1) == d49f72d015be669c1ba584a3ed3bd02b245414f8b13073841c3d625daab56ac2 ]]
sha256sum "$bin" "$build/src/app/trtexec" "$build/src/app/kirari_backend_tensorrt.so" > "$out/binaries.sha256"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-before.csv"
python3 - "$root" "$out" <<'PY'
import importlib.util, pathlib, sys
root, out = map(pathlib.Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('combine', root / 'build/chantier-nvidia/lecture-combinee.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for phase in ('empty-cache', 'cold', 'warm'):
    mod.configure(out / ('settings-' + phase), 'tensorrt', grade=False)
PY
source=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv
model="$build/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
sha256sum "$source" "$model" > "$out/fixtures.sha256"
profile="$out/profil"
for phase in empty-cache cold warm; do
  guard
  extra=()
  [[ $phase == cold ]] || extra+=(--trt-cache-only)
  argv=("$bin" play "$source" --debug --mute --no-resume --window=1280x720 --present=open --seconds=2 --sdr --work-height=360
        "--model=$model" --no-span-native --rife=0 "--data-dir=$out/settings-$phase" "--stats=$out/$phase.tsv"
        "--bench-out=$out/$phase.toml" --no-scene-map "${extra[@]}")
  printf '%q ' "${argv[@]}" > "$out/$phase.command.sh"
  printf '\n' >> "$out/$phase.command.sh"
  code=0
  env HOME="$profile" TMPDIR="$profile/tmp" TEMP="$profile/tmp" TMP="$profile/tmp" \
    XDG_DATA_HOME="$profile/.local/share" XDG_CONFIG_HOME="$profile/.config" XDG_CACHE_HOME="$profile/.cache" \
    XDG_STATE_HOME="$profile/.local/state" timeout --kill-after=10s 12m "${argv[@]}" > "$out/$phase.log" 2>&1 || code=$?
  printf '%d\n' "$code" > "$out/$phase.exit"
  guard
  if [[ $phase == empty-cache ]]; then
    [[ $code == 1 ]]
    grep -Fq 'plans en cache uniquement, constructeur désactivé' "$out/$phase.log"
    grep -Fq 'plan TensorRT absent ou invalide ; construction locale désactivée' "$out/$phase.log"
  else
    [[ $code == 0 ]] || exit "$code"
  fi
  find "$profile/.cache/kirari" -type f \( -name '*.engine' -o -name '*timing*.cache' \) -print0 \
    | sort -z | xargs -0 -r sha256sum > "$out/$phase.cache.sha256"
done
diff -u "$out/cold.cache.sha256" "$out/warm.cache.sha256"
[[ $(grep -c 'construction de' "$out/cold.log") == 6 ]]
[[ $(grep -c 'moteur en cache' "$out/warm.log") == 6 ]]
if grep -q 'construction de' "$out/warm.log"; then exit 1; fi
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-after.csv"
