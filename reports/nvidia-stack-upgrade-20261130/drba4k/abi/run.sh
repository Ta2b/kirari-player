#!/usr/bin/env bash
# Préparation privée CPU ou import GPU explicite du vrai module. Ne signe/publie rien.
set -euo pipefail
[[ $# == 4 ]] || { echo "usage: bash run.sh verify|import FIXTURES MODULE OUT (absolus)" >&2; exit 64; }
phase=$1
fixtures=$2
module=$3
out=$4
[[ "$phase" == verify || "$phase" == import ]]
[[ "$fixtures" == /* && "$module" == /* && "$out" == /* && ! -e "$out" && ! -L "$out" ]]
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
scripts="$root/reports/nvidia-stack-upgrade-20261130/drba4k/abi"
upgrade="$root/build/chantier-nvidia/upgrade-11.5-20261130"
runtime="$upgrade/runtime-exact"
model=/tmp/kirari-drba4k-prewarm-20261129/model.onnx
strict="$upgrade/drba4k-raw-compact-wheel-seed-b"
negative="$upgrade/drba4k-raw-compact-wheel-c/candidate.engine"
abba="$upgrade/drba4k-wheel-abba/report.json"
plan="$strict/candidate.engine"
[[ -f "$module" && -x "$fixtures/identity" && -x "$fixtures/import" ]]
[[ $(sha256sum "$module" | cut -d' ' -f1) == bf9eff907b8440cbc9fdc20e1b686a55f6cd0ec3add5735640282288adc41dd4 ]]
mkdir -m 700 "$out"
python3 -B "$scripts/verify.py" --runtime "$runtime" --model "$model" --work "$strict" --abba "$abba" --negative "$negative" | tee "$out/proof.log"
uuid=734b8f770247bd1e82eb5a94bb031e31  # relevé des logs ABBA, pas d'appel GPU
"$fixtures/identity" "$model" "$uuid" | tee "$out/identity.log"
portable=$(sed -n 's/^PORTABLE=//p' "$out/identity.log")
local_name=$(sed -n 's/^LOCAL=//p' "$out/identity.log")
generic=$(sed -n 's/^GENERIC=//p' "$out/identity.log")
classic=$(sed -n 's/^UNCERTIFIED_CLASSIC=//p' "$out/identity.log")
[[ "$portable" =~ ^kirari-prebuilt-v1-[0-9a-f]{64}\.engine$ && "$local_name" =~ ^aji-v3-[0-9a-f]{64}\.engine$ ]]
[[ "$portable" != "$generic" && "$portable" != "$classic" ]]
sha=$(sed -n 's/^STRICT_B=//p' "$out/proof.log")
size=$(sed -n 's/^BYTES=//p' "$out/proof.log")
csha=$(sed -n 's/^NEGATIVE_C=//p' "$out/proof.log")
csize=$(stat -c %s "$negative")
sha256sum "$module" "$fixtures/identity" "$fixtures/import" "$plan" "$negative" > "$out/input.sha256"
[[ "$phase" == import ]] || exit 0

# Le contrat ABI exige un vrai fichier régulier dont le basename est exactement le nom portable.
# Ne jamais renommer la preuve, n'utiliser aucun lien symbolique vers les plans.
mkdir -m 700 "$out/bundle" "$out/negative-bundle"
cp --reflink=auto "$plan" "$out/bundle/$portable"
cp --reflink=auto "$plan" "$out/bundle/$generic"
cp --reflink=auto "$plan" "$out/bundle/$classic"
cp --reflink=auto "$negative" "$out/negative-bundle/$portable"
approved="$out/bundle/$portable"
counterexample="$out/negative-bundle/$portable"
[[ $(sha256sum "$approved" | cut -d' ' -f1) == "$sha" ]]
[[ $(sha256sum "$counterexample" | cut -d' ' -f1) == "$csha" ]]

# GPU, seulement après accord explicite. Verrous identiques aux autres bancs NVIDIA.
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?
  [[ $rc == 1 ]] || exit 75
done
mkdir -m 700 "$out/no-builder" "$out/with-builder"
for dir in no-builder with-builder; do
  cp --reflink=auto "$module" "$out/$dir/kirari_backend_tensorrt.so"
  for lib in "$runtime"/*.so*; do ln -s "$lib" "$out/$dir/$(basename "$lib")"; done
done
ln -s "$runtime/trtexec" "$out/with-builder/trtexec"
[[ ! -e "$out/no-builder/trtexec" && -x "$out/with-builder/trtexec" ]]
run() {
  local label=$1 dir=$2 cache=$3 mode=$4
  shift 4
  env -u LD_PRELOAD LD_LIBRARY_PATH="$runtime" CUDA_VISIBLE_DEVICES=0 timeout --kill-after=5s 90s \
    "$fixtures/import" "$out/$dir/kirari_backend_tensorrt.so" "$out/$cache" "$model" "$mode" "$@" > "$out/$label.log" 2>&1
}
refusal() {
  local label=$1 code=$2 cache=$3 rc=0
  shift 3
  run "$label" with-builder "$cache" normal "$@" || rc=$?
  [[ $rc == 3 ]]
  grep -F "REFUSAL=$code " "$out/$label.log"
  ! grep -q '^ARTIFACT=' "$out/$label.log"
  if [[ -d "$out/$cache" ]]; then
    [[ -z $(find "$out/$cache" -type f \( -name '*.engine' -o -name '*.build.log' -o -name '*.cache' \) -print -quit) ]]
  fi
}
run cold no-builder import-cache normal "$portable" "$approved" "$sha" "$size"
grep -Fx 'REUSED=0' "$out/cold.log"
grep -Fx 'BINDINGS=pair01,pair12->out' "$out/cold.log"
grep -F 'tactiques et deux mires certifiées' "$out/cold.log"
grep -F 'SHA-256 cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268' "$out/cold.log"
artifact=$(sed -n 's/^ARTIFACT=//p' "$out/cold.log")
[[ "$artifact" == "$out/import-cache/$local_name" && -f "$artifact.sha256" ]]
[[ $(sha256sum "$artifact" | cut -d' ' -f1) == "$sha" ]]
run warm no-builder import-cache normal
grep -Fx 'REUSED=1' "$out/warm.log"
grep -Fx 'BINDINGS=pair01,pair12->out' "$out/warm.log"
grep -F 'tactiques et deux mires certifiées' "$out/warm.log"
run explicit-cache-only no-builder import-cache cache-only
grep -Fx 'REUSED=1' "$out/explicit-cache-only.log"
[[ -z $(find "$out/import-cache" -type f \( -name '*.build.log' -o -name '*.cache' \) -print -quit) ]]

# Les négatifs tournent en mode normal AVEC builder présent : ils doivent refuser, pas construire à froid.
refusal absent FieldMissing missing-cache
refusal mauvais-nom FieldMissing generic-cache "$generic" "$out/bundle/$generic" "$sha" "$size"
refusal recette-non-certifiee FieldMissing classic-cache "$classic" "$out/bundle/$classic" "$sha" "$size"
refusal mauvais-sha HashMismatch badsha-cache "$portable" "$approved" "$(printf '%064d' 0)" "$size"
refusal mauvaise-taille HashMismatch badsize-cache "$portable" "$approved" "$sha" "$((size+1))"
refusal plan-C ModelMismatch plan-c-cache "$portable" "$counterexample" "$csha" "$csize"
mkdir "$out/corrupt-cache"
cp --reflink=auto "$artifact" "$artifact.sha256" "$out/corrupt-cache/"
truncate -s "$((size-1))" "$out/corrupt-cache/$local_name"
rc=0; run corruption with-builder corrupt-cache normal || rc=$?
[[ $rc == 3 ]]
grep -F 'REFUSAL=FieldMissing ' "$out/corruption.log"
[[ -z $(find "$out/corrupt-cache" -type f \( -name '*.build.log' -o -name '*.cache' \) -print -quit) ]]
[[ $(sha256sum "$artifact" | cut -d' ' -f1) == "$sha" ]]
sha256sum -c "$out/input.sha256"
echo "ABI_IMPORT=OK (private synthetic trust list; not a release signature)" | tee "$out/result"
# Uniquement si le propriétaire veut une fixture manifeste (non signée), et a choisi le tag réel :
# python3 "$upgrade/src/tools/release/make_prebuilt_bundle.py" create --tag "$TAG" --out "$out/unsigned" "$portable=$artifact"
# Ne jamais signer, stage release, publier, ou transférer le seed avec ce runbook.
