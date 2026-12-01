#!/usr/bin/env bash
# Deux refus du vrai module, sans écrire dans les preuves positives.
set -euo pipefail
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer/build/chantier-nvidia/upgrade-11.5-20261130
d="$root/gmfss-strict-import-cpu"
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
module="$root/cert-exact-stage/stage/kirari_backend_tensorrt.so"
portable=$(sed -n 's/^PORTABLE=//p' "$d/identity-verified.txt")
local_plan=$(sed -n 's/^LOCAL=//p' "$d/identity-verified.txt")
bad="$root/gmfss-wheel-fresh-stock-b/final.engine"
out="$d/negative-real"
test ! -e "$out"
test "$(sha256sum "$module" | cut -d' ' -f1)" = bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4
test "$(jq -r '.valid' "$root/gmfss-wheel-fresh-stock-b/compare.json")" = false
mkdir -p "$out/bundle" "$out/corrupt-cache"
cp --reflink=auto "$bad" "$out/bundle/$portable"
cp --reflink=auto "$local_plan" "$out/corrupt-cache/$(basename "$local_plan")"
touch "$out/corrupt-cache/$(basename "$local_plan").sha256"
bad_sha=$(sha256sum "$bad" | cut -d' ' -f1)
bad_size=$(stat -c %s "$bad")
test "$(sha256sum "$out/bundle/$portable" | cut -d' ' -f1)" = "$bad_sha"
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$(dirname "$root")/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do rc=0; pgrep -x "$name" >/dev/null || rc=$?; [[ $rc == 1 ]] || exit 75; done
run() { env LD_LIBRARY_PATH="$root/runtime-exact" "$d/import" "$module" "$@"; }
rc=0; run "$out/wrong-tactics-cache" "$model" normal "$portable" "$out/bundle/$portable" "$bad_sha" "$bad_size" > "$out/wrong-tactics.log" 2>&1 || rc=$?
[[ $rc == 3 ]]; grep -F 'tactiques' "$out/wrong-tactics.log"; grep -F 'ModelMismatch' "$out/wrong-tactics.log"
rc=0; run "$out/corrupt-cache" "$model" normal > "$out/corrupt.log" 2>&1 || rc=$?
[[ $rc == 3 ]]; grep -F 'construction locale désactivée' "$out/corrupt.log"
for c in "$out/wrong-tactics-cache" "$out/corrupt-cache"; do
  [[ -z $(find "$c" -name '*.cache' -o -name '*.build.log' 2>/dev/null || true) ]]
done
[[ -z $(find "$out/wrong-tactics-cache" -name '*.engine' -o -name '*.sha256' 2>/dev/null || true) ]]
sha256sum "$bad" "$out/bundle/$portable" "$local_plan" > "$out/negative.sha256"
printf 'GMFSS : mauvais plan authentifié et reçu invalide refusés.\n'
