#!/usr/bin/env bash
# Tries the publishing scripts without network or GPU, on fabricated files: each must refuse the defect it
# guards against, and let the healthy case through.
set -euo pipefail
R="$(cd "$(dirname "$0")/../release" && pwd)"
CI="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
fail=0
# A refusal only counts for the expected reason: a script that crashes, lacks a tool or is no longer
# executable also exited with failure and passed for "refused". expect 1 requires the message of the targeted
# defect.
expect() {  # attendu (0|1) description message-attendu commande…   (message vide si attendu 0)
  local want=$1 what=$2 message=$3; shift 3
  local got=0 output
  output="$("$@" 2>&1)" || got=1
  if [ "$got" != "$want" ]; then
    echo "ÉCHEC : $what (code attendu $want)" >&2; printf '%s\n' "$output" >&2; fail=1
  elif [ "$want" = 1 ] && ! grep -qF -- "$message" <<<"$output"; then
    echo "ÉCHEC : $what : refusé, mais pas pour « $message »" >&2; printf '%s\n' "$output" >&2; fail=1
  else
    echo "ok : $what"
  fi
}
# The Windows ZIP receives the shared libraries, but not the modules of a recycled build: Vulkan and CUDA are
# copied in separately.
expect 0 "paquet Windows : exclut les anciens modules de moteur" "" grep -Fq \
  'Copy-Item "$Build/src/app/*.dll" $Stage -Exclude "kirari_backend_*"' "$R/package-windows.ps1"
expect 0 "inventaire des modèles et backends de production" "" python3 "$R/test-production-package.py"

# The downloaded archives are those of the build.
mkdir rel && echo archive > rel/kirari-linux-x64.tar.gz
sum="$(sha256sum rel/kirari-linux-x64.tar.gz | cut -d' ' -f1)"
expect 0 "archive identique à la construction" "" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$sum" "kirari-macos-arm64.zip="
expect 1 "archive remplacée dans la release" "n'est pas celui que le job de construction" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$(printf 'x%.0s' {1..64})"
expect 1 "archive non construite mais présente" "aucun job de construction n'en a donné" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz="

# A complete release: the Linux and Windows archives, each with the player, its models, Vulkan and the CUDA
# module.
public_stage() {  # player folder, module suffix
  mkdir -p "$1"
  touch "$1/kirari_backend_vulkan.$2" "$1/kirari_backend_cuda.$2"
  if [ "$2" = dll ]; then touch "$1/spdlog.dll"; fi
  while IFS= read -r name; do
    case "$name" in ''|\#*) continue;; esac
    mkdir -p "$(dirname "$1/models/$name")"
    touch "$1/models/$name"
  done < "$R/models-production.txt"
}
zip_stage() {
  python3 -I -c 'import pathlib, sys, zipfile; root=pathlib.Path(sys.argv[1]); z=zipfile.ZipFile(sys.argv[2], "w"); [z.write(p, p.relative_to(root.parent).as_posix()) for p in root.rglob("*") if p.is_file()]' "$1" "$2"
}
release_dir() {  # folder of a fake release
  mkdir -p "$1" "$1.stage"
  public_stage "$1.stage/kirari-linux-x64" so
  tar -C "$1.stage" -czf "$1/kirari-linux-x64.tar.gz" kirari-linux-x64
  public_stage "$1.stage/kirari" dll
  zip_stage "$1.stage/kirari" "$1/kirari-windows-x64.zip"
}
release_dir good_rel
expect 0 "release complète, modules CUDA dans les archives" "" "$R/check-release.sh" v1.0.0 good_rel
release_dir stale_model_rel
touch stale_model_rel.stage/kirari-linux-x64/models/rife/obsolete.onnx
tar -C stale_model_rel.stage -czf stale_model_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "release finale : modèle historique interdit" "obsolete.onnx" "$R/check-release.sh" v1.0.0 stale_model_rel
release_dir no_cuda_rel
rm no_cuda_rel.stage/kirari-linux-x64/kirari_backend_cuda.so
tar -C no_cuda_rel.stage -czf no_cuda_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "release sans module CUDA refusée" "kirari_backend_cuda.so" "$R/check-release.sh" v1.0.0 no_cuda_rel
release_dir nvidia_rel
touch nvidia_rel.stage/kirari/cudart64_13.dll
zip_stage nvidia_rel.stage/kirari nvidia_rel/kirari-windows-x64.zip
expect 1 "fichier de NVIDIA dans l'archive Windows refusé" "cudart64_13.dll" "$R/check-release.sh" v1.0.0 nvidia_rel
mkdir missing_rel
expect 1 "archive absente de la release" "absent de la release" "$R/check-release.sh" v1.0.0 missing_rel

# No final release without a compiled backup key.
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" > cmake-vide.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'b%.0s' {1..64})" > cmake-secours.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'A%.0s' {1..64})" > cmake-meme.txt
expect 1 "release finale sans clé de secours" "KIRARI_UPDATE_PUBKEY_BACKUP est vide" "$CI/check-backup-key.sh" v1.0.0 cmake-vide.txt
expect 0 "préversion sans clé de secours" "" "$CI/check-backup-key.sh" v1.0.0-rc.1 cmake-vide.txt
expect 0 "release finale avec clé de secours" "" "$CI/check-backup-key.sh" v1.0.0 cmake-secours.txt
expect 1 "clé de secours égale à la clé active" "la clé de secours est la clé active" "$CI/check-backup-key.sh" v1.0.0 cmake-meme.txt

# A waiver of the hardware tests only holds if the kernels have not moved since its reference.
git init -q waiver && (
  cd waiver && git config user.email ci@example.invalid && git config user.name ci
  mkdir -p src/core tools/release docs && echo a > src/core/a.h && echo d > docs/d.md
  printf 'v1.0.0 v1.0.0-rc.1 rien de neuf\nv2.0.0 v1.0.0-rc.1 autre version\nv1.1.0 v1.1.0 pas une préversion\n' > tools/release/hardware-waivers.txt
  git add -A && git commit -qm base && git tag v1.0.0-rc.1 && echo e > docs/d.md && git commit -qam docs
)
expect 0 "dérogation, noyaux inchangés" "" "$R/hardware-waiver.sh" v1.0.0 waiver
expect 1 "dérogation d'une autre version" "est d'une autre version" "$R/hardware-waiver.sh" v2.0.0 waiver
expect 1 "dérogation sans préversion de référence" "n'est pas une préversion" "$R/hardware-waiver.sh" v1.1.0 waiver
got=0; "$R/hardware-waiver.sh" v1.2.0 waiver >/dev/null 2>&1 || got=$?
[ "$got" = 3 ] && echo "ok : aucune dérogation pour une autre étiquette" || { echo "ÉCHEC : sans dérogation, code $got au lieu de 3" >&2; fail=1; }
(cd waiver && mkdir -p src/onnx && echo s > src/onnx/split.cpp && git add -A && git commit -qm onnx)
expect 1 "dérogation refusée, src/onnx a changé" "les tests matériels sont à refaire" "$R/hardware-waiver.sh" v1.0.0 waiver
(cd waiver && git rm -q src/onnx/split.cpp && echo m > tools/release/fetch-models.sh && git add -A && git commit -qm modeles)
expect 1 "dérogation refusée, les modèles ont changé" "les tests matériels sont à refaire" "$R/hardware-waiver.sh" v1.0.0 waiver
(cd waiver && git rm -q tools/release/fetch-models.sh && echo b > src/core/a.h && git commit -qam core)
expect 1 "dérogation refusée, src/core a changé" "les tests matériels sont à refaire" "$R/hardware-waiver.sh" v1.0.0 waiver
exit "$fail"
