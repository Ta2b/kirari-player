#!/usr/bin/env bash
# Essaie les scripts de publication sans réseau ni GPU, sur des fichiers fabriqués (B51-01, B51-02, B51-04, B51-07,
# B51-10, B51-16) : chacun doit refuser le défaut qu'il garde, et laisser passer le cas sain.
set -euo pipefail
R="$(cd "$(dirname "$0")/../release" && pwd)"
CI="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
fail=0
# Un refus ne vaut que pour la raison attendue (C28-12) : un script qui plante, qui manque d'un outil ou qui n'est plus
# exécutable sortait aussi en échec et passait pour « refusé ». expect 1 exige le message du défaut visé.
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
trt_version="$(sed -n 's/^TENSORRT_LIBS_VERSION=//p' "$R/versions.env")"
engine() { printf '\n[[engine]]\nid = "tensorrt"\nplatform = "%s"\nurl = "https://github.com/o/r/releases/download/%s/m.tar.gz"\nsha256 = "%s"\nsize = %s\nversion = "%s"\n' "$1" "$2" "$3" "$4" "$trt_version"; cat "$R/nvidia-vendor/tensorrt-$1-x64.lock"; }

# B51-01 : l'index du jour nomme les paquets embarqués ; un ancien index joint ne passe plus devant.
{ echo 'version = 1'; engine linux trt-NEW aaa 1; } > linux.lock
{ echo 'version = 1'; engine windows trt-win-NEW bbb 2; } > windows.lock
# Le ZIP de base Windows reçoit les bibliothèques communes, mais pas les moteurs résiduels d'un build recyclé.
expect 0 "paquet Windows : exclut les anciens modules de moteur" "" grep -Fq \
  'Copy-Item "$Build/src/app/*.dll" $Stage -Exclude "kirari_backend_*"' "$R/package-windows.ps1"

{ echo 'version = 1'; engine linux trt-OLD aaa 1; } > joint.lock
KIRARI_RELEASE_TAG=v1.0.0 "$R/nvidia-index.sh" index.lock linux.lock windows.lock >/dev/null
expect 0 "index d'après les paquets embarqués" "" env KIRARI_RELEASE_REPO=o/r "$R/check-nvidia-index.sh" index.lock linux.lock windows.lock
grep -qx 'tag = "v1.0.0"' index.lock && echo "ok : l'index porte son étiquette" || { echo "ÉCHEC : étiquette absente de l'index" >&2; fail=1; }
"$R/nvidia-index.sh" stale.lock joint.lock linux.lock windows.lock >/dev/null
expect 1 "un ancien index joint qui gagnerait est refusé" "ne nomme pas le paquet TensorRT" env KIRARI_RELEASE_REPO=o/r "$R/check-nvidia-index.sh" stale.lock linux.lock windows.lock
sed '0,/packed_size = 903518/s//packed_size = 903519/' index.lock > bad-builder.lock
expect 1 "l'index signé ne peut substituer le constructeur" "constructeur trtexec absent ou différent" env KIRARI_RELEASE_REPO=o/r "$R/check-nvidia-index.sh" bad-builder.lock linux.lock windows.lock

# B51-16 : la lecture par plage des roues de NVIDIA, sans réseau.
expect 0 "surveillance des roues de NVIDIA (essai)" "" python3 -I "$R/check-vendor.py" --selftest
expect 0 "plages HTTP et constructeurs NVIDIA (essais)" "" python3 "$R/test_vendor_builder.py"
expect 0 "inventaire des modèles et backends de production" "" python3 "$R/test-production-package.py"

# B51-10 : liste blanche des archives de moteur.
mkdir good evil
touch good/kirari_backend_tensorrt.so evil/kirari_backend_tensorrt.so evil/trtexec evil/libnvJitLink.so.13
tar -C good -czf good.tar.gz . && tar -C evil -czf evil.tar.gz .
expect 0 "archive de moteur : module seul et constructeur dans le verrou" "" "$R/check-engine-archive.sh" good.tar.gz linux.lock
expect 1 "archive de moteur : un fichier de plus est refusé" "autre chose que notre module" "$R/check-engine-archive.sh" evil.tar.gz linux.lock
expect 1 "archive de moteur : aucun verrou réel fourni" "engines.lock" "$R/check-engine-archive.sh" good.tar.gz

# B51-07 : les archives téléchargées sont celles de la construction.
mkdir rel && echo archive > rel/kirari-linux-x64.tar.gz
sum="$(sha256sum rel/kirari-linux-x64.tar.gz | cut -d' ' -f1)"
expect 0 "archive identique à la construction" "" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$sum" "kirari-macos-arm64.zip="
expect 1 "archive remplacée dans la release" "n'est pas celui que le job de construction" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$(printf 'x%.0s' {1..64})"
expect 1 "archive non construite mais présente" "aucun job de construction n'en a donné" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz="

# B51-02, B51-16 : l'archive de chaque moteur existe avec la taille et le SHA-256 de l'index.
mkdir bin payload-win old
touch payload-win/kirari_backend_tensorrt.dll old/kirari_backend_tensorrt.so old/trtexec
tar -C good -czf payload-linux.tar.gz .; tar -C payload-win -czf payload-win.tar.gz .; tar -C old -czf payload-old.tar.gz .
psha="$(sha256sum payload-linux.tar.gz | cut -d' ' -f1)" psize="$(stat -c %s payload-linux.tar.gz)"
wsha="$(sha256sum payload-win.tar.gz | cut -d' ' -f1)" wsize="$(stat -c %s payload-win.tar.gz)"
osha="$(sha256sum payload-old.tar.gz | cut -d' ' -f1)" osize="$(stat -c %s payload-old.tar.gz)"
printf '#!/bin/bash\nout=""; for arg in "$@"; do case "$arg" in *trt-win-A*) name=win;; *trt-old*) name=old;; *trt-A*) name=linux;; esac; done; while [ $# -gt 0 ]; do [ "$1" = -o ] && out=$2; shift; done; cp "%s/payload-$name.tar.gz" "$out"\n' "$work" > bin/curl
chmod +x bin/curl
public_stage() {  # dossier de lecteur, suffixe du backend
  mkdir -p "$1"
  touch "$1/kirari_backend_vulkan.$2"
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
check_dir() {  # dossier d'une release factice
  mkdir -p "$1" "$1.stage/kirari-linux-x64"
  public_stage "$1.stage/kirari-linux-x64" so
  { echo 'version = 1'; engine linux "${4:-trt-A}" "$2" "$3"; } > "$1/engines.lock"
  cp "$1/engines.lock" "$1.stage/kirari-linux-x64/engines.lock"
  tar -C "$1.stage" -czf "$1/kirari-linux-x64.tar.gz" kirari-linux-x64
  { echo 'version = 1'; engine windows trt-win-A "$wsha" "$wsize"; } > w.lock
  public_stage "$1.stage/kirari" dll
  cp w.lock "$1.stage/kirari/engines.lock"
  zip_stage "$1.stage/kirari" "$1/kirari-windows-x64.zip"
}
check_dir good_rel "$psha" "$psize"
check_dir bad_rel "$(printf 'f%.0s' {1..64})" "$psize"
check_dir old_rel "$osha" "$osize" trt-old
expect 0 "release complète, archives des moteurs vérifiées" "" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 good_rel
check_dir stale_model_rel "$psha" "$psize"
touch stale_model_rel.stage/kirari-linux-x64/models/rife/rife_v4.26.onnx
tar -C stale_model_rel.stage -czf stale_model_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "release finale : modèle historique interdit" "rife_v4.26.onnx" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 stale_model_rel
expect 1 "archive de moteur réécrite après coup" "n'a pas la taille ou le SHA-256" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 bad_rel
expect 1 "ancien paquet contenant le constructeur NVIDIA refusé" "autre chose que notre module" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 old_rel
check_dir foreign_rel "$psha" "$psize"
# Une URL de même hôte que le constructeur ne suffit pas pour une autre entrée.
sed -i '0,/https:\/\/pypi.nvidia.com\//s|https://pypi.nvidia.com/[^\"]*|https://developer.download.nvidia.com/foreign.deb|' foreign_rel/engines.lock
cp foreign_rel/engines.lock foreign_rel.stage/kirari-linux-x64/engines.lock
tar -C foreign_rel.stage -czf foreign_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "URL NVIDIA étrangère au constructeur refusée" "liens hors du dépôt des releases" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 foreign_rel
check_dir wrong_member_rel "$psha" "$psize"
builder_url="$(sed -n 's/^url = "\(https:\/\/developer.download.nvidia.com\/.*\)"$/\1/p' "$R/nvidia-vendor/tensorrt-linux-x64.lock")"
sed -i "0,/https:\/\/pypi.nvidia.com\//s|https://pypi.nvidia.com/[^\"]*|$builder_url|" wrong_member_rel/engines.lock
cp wrong_member_rel/engines.lock wrong_member_rel.stage/kirari-linux-x64/engines.lock
tar -C wrong_member_rel.stage -czf wrong_member_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "URL exacte du constructeur interdite pour une autre bibliothèque" "liens hors du dépôt des releases" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 wrong_member_rel
expect 1 "empaquetage NVIDIA demande explicitement CUDA" "KIRARI_PACKAGE_NVIDIA demande KIRARI_WITH_CUDA=ON" \
  env KIRARI_PACKAGE_NVIDIA=1 KIRARI_WITH_CUDA=OFF "$R/package-linux.sh" "$work/package-no-cuda"
mkdir -p historical-sdk/bin dummy-cuda
printf 'constructeur historique\n' > historical-sdk/bin/trtexec
chmod +x historical-sdk/bin/trtexec
expect 1 "préflight : constructeur explicite non épinglé refusé avant Docker" "empreinte constructeur" \
  env KIRARI_TRT_ROOT="$work/historical-sdk" KIRARI_TRTEXEC="$work/historical-sdk/bin/trtexec" CUDA_DIR="$work/dummy-cuda" \
  "$R/preflight/nvidia-package.sh" "$R/../.." v1.0.0 "$work/preflight-out"
# Petit paquet Debian et SDK de substitution : ni réseau, ni Docker réel, ni dépendances téléchargées.
mkdir -p deb-root/usr/bin historical-sdk/include dummy-cuda/bin preflight-bin preflight-repo/tools/{release/preflight,deps} \
  preflight-repo/ports/{libplacebo,libass}
printf 'constructeur brut de test\n' > deb-root/usr/bin/trtexec
tar -C deb-root -cJf data.tar.xz ./usr/bin/trtexec
ar r preflight.deb data.tar.xz >/dev/null 2>&1
raw_sha="$(sha256sum deb-root/usr/bin/trtexec | cut -d' ' -f1)"
deb_sha="$(sha256sum preflight.deb | cut -d' ' -f1)"
printf 'TENSORRT_LIBS_VERSION=11.5.0.63\nCUDA_REDIST_SERIES=13.5\nTENSORRT_LINUX_BUILDER_URL=https://example.invalid/raw.deb\nTENSORRT_LINUX_BUILDER_ARCHIVE_SIZE=%s\nTENSORRT_LINUX_BUILDER_ARCHIVE_SHA256=%s\nTENSORRT_LINUX_BUILDER_SHA256=%s\n' \
  "$(stat -c %s preflight.deb)" "$deb_sha" "$raw_sha" > preflight-repo/tools/release/versions.env
printf '#define TRT_MAJOR_ENTERPRISE 11\n#define TRT_MINOR_ENTERPRISE 5\n#define TRT_PATCH_ENTERPRISE 0\n' > historical-sdk/include/NvInferVersion.h
printf '#!/bin/bash\necho "Cuda compilation tools, release 13.5, V13.5.37"\n' > dummy-cuda/bin/nvcc
printf '#!/bin/bash\nwhile [ "$#" -gt 0 ]; do if [ "$1" = -o ]; then cp "$PREFLIGHT_DEB" "$2"; exit; fi; shift; done\nexit 1\n' > preflight-bin/curl
printf '#!/bin/bash\nfor arg in "$@"; do case "$arg" in *:/trtexec:ro) raw=${arg%%:/trtexec:ro}; [ "$(sha256sum "$raw" | cut -d\x27 \x27 -f1)" = "$PREFLIGHT_SHA" ] || exit 1; mounted=1;; KIRARI_TRTEXEC=/trtexec) configured=1;; esac; done\nif [ "${mounted:-0}" = 1 ] && [ "${configured:-0}" = 1 ]; then touch "$PREFLIGHT_MARKER"; fi\n' > preflight-bin/docker
chmod +x dummy-cuda/bin/nvcc preflight-bin/{curl,docker}
touch preflight-repo/tools/release/preflight/Dockerfile preflight-repo/tools/deps/linux-from-source.sh \
  preflight-repo/ports/libplacebo/0001-kirari-present-timing.patch preflight-repo/ports/libass/rendu-sur-plusieurs-fils.patch
git -C preflight-repo init -q; git -C preflight-repo add .
git -C preflight-repo -c user.name=fixture -c user.email=fixture@example.invalid commit -qm fixture
preflight_fixture() {
  env -u KIRARI_TRTEXEC PATH="$work/preflight-bin:$PATH" KIRARI_RELEASE_REPO=o/r KIRARI_ALLOW_UNTAGGED=1 \
    KIRARI_TRT_ROOT="$work/historical-sdk" CUDA_DIR="$work/dummy-cuda" PREFLIGHT_DEB="$1" PREFLIGHT_SHA="$raw_sha" \
    PREFLIGHT_MARKER="$work/preflight-mounted" "$R/preflight/nvidia-package.sh" "$work/preflight-repo" trt-fixture "$work/preflight-out"
}
expect 1 "préflight : taille du .deb contrôlée avant Docker" "taille archive constructeur inattendue" preflight_fixture "$work/historical-sdk/bin/trtexec"
expect 0 "préflight : acquisition brute épinglée sans modifier le SDK" "" preflight_fixture "$work/preflight.deb"
expect 0 "préflight : seul le constructeur vérifié est monté en lecture seule" "" test -f preflight-mounted
expect 0 "préflight : ancien constructeur du SDK intact" "" grep -qx 'constructeur historique' historical-sdk/bin/trtexec
# C51-01 : l'engines.lock joint à part n'est pas cru ; celui de l'archive vérifiée prime, et une différence est refusée.
cp -r good_rel swapped_rel
{ echo 'version = 1'; engine linux trt-EVIL "$psha" "$psize"; } > swapped_rel/engines.lock
expect 1 "engines.lock Linux remplacé dans la release" "n'est pas celui de kirari-linux-x64.tar.gz" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 swapped_rel
sed -i '/^\[\[vendor_file\]\]/,$d' good_rel/engines.lock
cp good_rel/engines.lock good_rel.stage/kirari-linux-x64/engines.lock
tar -C good_rel.stage -czf good_rel/kirari-linux-x64.tar.gz kirari-linux-x64
printf 'version = 1\n' > good_rel.stage/kirari/engines.lock
zip_stage good_rel.stage/kirari good_rel/kirari-windows-x64.zip
expect 1 "release finale sans [[vendor_file]] ni TensorRT Windows" "aucun [[vendor_file]]" env PATH="$work/bin:$PATH" KIRARI_RELEASE_REPO=o/r "$R/check-release.sh" v1.0.0 good_rel

# C51-04 : pas de release finale sans clé de secours compilée.
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" > cmake-vide.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'b%.0s' {1..64})" > cmake-secours.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'A%.0s' {1..64})" > cmake-meme.txt
expect 1 "release finale sans clé de secours" "KIRARI_UPDATE_PUBKEY_BACKUP est vide" "$CI/check-backup-key.sh" v1.0.0 cmake-vide.txt
expect 0 "préversion sans clé de secours" "" "$CI/check-backup-key.sh" v1.0.0-rc.1 cmake-vide.txt
expect 0 "release finale avec clé de secours" "" "$CI/check-backup-key.sh" v1.0.0 cmake-secours.txt
expect 1 "clé de secours égale à la clé active" "la clé de secours est la clé active" "$CI/check-backup-key.sh" v1.0.0 cmake-meme.txt

# C28-02 : une dérogation aux tests matériels ne vaut que si l'empreinte TensorRT n'a pas bougé depuis sa référence.
git init -q waiver && (
  cd waiver && git config user.email ci@example.invalid && git config user.name ci
  mkdir -p src/core tools/release docs && echo a > src/core/a.h && echo d > docs/d.md
  printf 'v1.0.0 v1.0.0-rc.1 rien de neuf\nv2.0.0 v1.0.0-rc.1 autre version\nv1.1.0 v1.1.0 pas une préversion\n' > tools/release/hardware-waivers.txt
  git add -A && git commit -qm base && git tag v1.0.0-rc.1 && echo e > docs/d.md && git commit -qam docs
)
expect 0 "dérogation, empreinte inchangée" "" "$R/hardware-waiver.sh" v1.0.0 waiver
expect 1 "dérogation d'une autre version" "est d'une autre version" "$R/hardware-waiver.sh" v2.0.0 waiver
expect 1 "dérogation sans préversion de référence" "n'est pas une préversion" "$R/hardware-waiver.sh" v1.1.0 waiver
got=0; "$R/hardware-waiver.sh" v1.2.0 waiver >/dev/null 2>&1 || got=$?
[ "$got" = 3 ] && echo "ok : aucune dérogation pour une autre étiquette" || { echo "ÉCHEC : sans dérogation, code $got au lieu de 3" >&2; fail=1; }
(cd waiver && echo b > src/core/a.h && git commit -qam core)
expect 1 "dérogation refusée, src/core a changé" "les tests matériels sont à refaire" "$R/hardware-waiver.sh" v1.0.0 waiver

git init -q fingerprint && (
  cd fingerprint
  mkdir -p tools/bench tools/release docs
  printf 'banc\n' > tools/bench/independant.cpp
  printf 'documentation\n' > docs/README.md
  printf 'recette\n' > tools/release/trt-package.sh
  printf 'index Linux\n' > tools/release/attach-nvidia-linux.sh
  printf 'index Windows\n' > tools/release/attach-nvidia-windows.ps1
  git add -A
)
linux_fp="$("$R/trt-fingerprint.sh" fingerprint)"
windows_fp="$("$R/trt-fingerprint.sh" --windows fingerprint)"
expect 0 "empreinte TensorRT Windows explicite avec SPAN FP16" "" "$R/trt-fingerprint.sh" --windows --span-fp16 fingerprint
windows_span_fp="$("$R/trt-fingerprint.sh" --windows --span-fp16 fingerprint)"
expect 0 "empreinte TensorRT Windows distingue SPAN FP16" "" test "$windows_span_fp" != "$windows_fp"
expect 0 "empreinte TensorRT Windows SPAN FP16 stable" "" test "$windows_span_fp" = "$("$R/trt-fingerprint.sh" --windows --span-fp16 fingerprint)"
expect 1 "option SPAN FP16 Windows seulement" "--span-fp16 demande --windows" "$R/trt-fingerprint.sh" --span-fp16 fingerprint
printf 'documentation modifiée\n' > fingerprint/docs/README.md
expect 0 "empreinte TensorRT Linux indépendante de la documentation" "" test "$linux_fp" = "$("$R/trt-fingerprint.sh" fingerprint)"
printf 'recette modifiée\n' > fingerprint/tools/release/trt-package.sh
expect 0 "empreinte TensorRT Linux sensible à sa recette de paquet" "" test "$linux_fp" != "$("$R/trt-fingerprint.sh" fingerprint)"
expect 0 "empreinte TensorRT Windows indépendante de la recette Linux" "" test "$windows_fp" = "$("$R/trt-fingerprint.sh" --windows fingerprint)"
linux_fp="$("$R/trt-fingerprint.sh" fingerprint)"
printf 'banc modifié\n' > fingerprint/tools/bench/independant.cpp
expect 0 "empreinte TensorRT Linux indépendante du banc autonome" "" test "$linux_fp" = "$("$R/trt-fingerprint.sh" fingerprint)"
expect 0 "empreinte TensorRT Windows indépendante du banc autonome" "" test "$windows_fp" = "$("$R/trt-fingerprint.sh" --windows fingerprint)"
linux_fp="$("$R/trt-fingerprint.sh" fingerprint)"
windows_fp="$("$R/trt-fingerprint.sh" --windows fingerprint)"
printf 'index Windows modifié\n' > fingerprint/tools/release/attach-nvidia-windows.ps1
expect 0 "empreinte TensorRT Windows sensible à son index" "" test "$windows_fp" != "$("$R/trt-fingerprint.sh" --windows fingerprint)"
expect 0 "empreinte TensorRT Linux indépendante de l'index Windows" "" test "$linux_fp" = "$("$R/trt-fingerprint.sh" fingerprint)"
windows_fp="$("$R/trt-fingerprint.sh" --windows fingerprint)"
printf 'index Linux modifié\n' > fingerprint/tools/release/attach-nvidia-linux.sh
expect 0 "empreinte TensorRT Linux sensible à son index" "" test "$linux_fp" != "$("$R/trt-fingerprint.sh" fingerprint)"
expect 0 "empreinte TensorRT Windows indépendante de l'index Linux" "" test "$windows_fp" = "$("$R/trt-fingerprint.sh" --windows fingerprint)"
exit "$fail"
