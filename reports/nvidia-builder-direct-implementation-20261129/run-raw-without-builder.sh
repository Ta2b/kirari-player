#!/usr/bin/env bash
# Vérifie un constructeur manquant sur le scratch uniquement, sans toucher l'installation utilisateur.
set -euo pipefail
[[ $# == 3 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
previous=$(realpath -- "$2")
out=$(realpath -m -- "$3")
[[ $previous == "$root/build/chantier-nvidia/builder-direct-raw-playback-v2-20261129" && -d $previous/profil/.cache/kirari/engines ]]
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?
  [[ $rc == 1 ]] || exit 75
done
app_builder="$build/src/app/trtexec"
backend_builder="$build/src/gpu/cuda/backend/trtexec"
vendor=/tmp/kirari-trtexec-deb-audit.ZKmJLR/usr/bin/trtexec
for path in "$app_builder" "$backend_builder"; do
  [[ -L $path && $(readlink "$path") == "$vendor" && ! -e $path.missing-test && ! -L $path.missing-test ]]
done
restore() {
  for path in "$app_builder" "$backend_builder"; do
    if [[ -L $path.missing-test ]]; then mv -- "$path.missing-test" "$path"; fi
  done
}
trap restore EXIT
mv -- "$app_builder" "$app_builder.missing-test"
mv -- "$backend_builder" "$backend_builder.missing-test"
mkdir -p "$out/profil/tmp"
python3 - "$root" "$out" <<'PY'
import importlib.util, pathlib, sys
root, out = map(pathlib.Path, sys.argv[1:])
spec = importlib.util.spec_from_file_location('combine', root / 'build/chantier-nvidia/lecture-combinee.py')
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)
for phase in ('warm', 'cold'):
    mod.configure(out / ('settings-' + phase), 'tensorrt', grade=False)
PY
source=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv
model="$build/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
for phase in warm cold; do
  profile="$out/profil"
  [[ $phase == cold ]] || profile="$previous/profil"
  args=("$build/src/app/kirari" play "$source" --debug --mute --no-resume --window=1280x720 --present=open --seconds=2 --sdr --work-height=360
        "--model=$model" --no-span-native --rife=0 "--data-dir=$out/settings-$phase" "--stats=$out/$phase.tsv"
        "--bench-out=$out/$phase.toml" --no-scene-map)
  code=0
  env HOME="$profile" TMPDIR="$profile/tmp" TEMP="$profile/tmp" TMP="$profile/tmp" \
    XDG_DATA_HOME="$profile/.local/share" XDG_CONFIG_HOME="$profile/.config" XDG_CACHE_HOME="$profile/.cache" \
    XDG_STATE_HOME="$profile/.local/state" timeout --kill-after=5s 45s "${args[@]}" > "$out/$phase.log" 2>&1 || code=$?
  printf '%d\n' "$code" > "$out/$phase.exit"
  if [[ $phase == warm ]]; then
    [[ $code == 0 && $(grep -c 'moteur en cache' "$out/$phase.log") == 6 ]]
  else
    [[ $code == 1 ]]
    grep -Fq "plan TensorRT indisponible ; trtexec absent du dossier du moteur" "$out/$phase.log"
  fi
  if grep -qE 'construction de|plans en cache uniquement, constructeur désactivé' "$out/$phase.log"; then exit 1; fi
done
