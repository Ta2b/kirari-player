#!/usr/bin/env bash
# Construit le paquet du moteur TensorRT (Linux) dans le conteneur ubuntu:24.04 de préflight, au commit de
# l'étiquette, pour attach-nvidia-linux.sh. Ce que l'on fait à la main pour chaque release depuis la 0.3, écrit une fois.
#
#   git worktree add ~/kirari-work/rel-v0.5.0 v0.5.0
#   tools/release/preflight/nvidia-package.sh ~/kirari-work/rel-v0.5.0 v0.5.0 ~/kirari-work/rel-v0.5.0-nv
#   tools/release/attach-nvidia-linux.sh ~/kirari-work/rel-v0.5.0-nv/package v0.5.0 --publish
#
# Entrées : le dépôt à l'étiquette (monté en lecture seule), l'étiquette, le dossier de sortie.
# Variables : KIRARI_TRT_ROOT (défaut ~/kirari-trt-release : SDK TensorRT épinglé), KIRARI_TRTEXEC (constructeur brut
# officiel déjà acquis, facultatif), KIRARI_RELEASE_REPO (défaut : versions.env), CUDA_DIR (défaut /opt/cuda), CCCL_DIR.
# Si le SDK ne porte pas le constructeur brut exact, seul le petit .deb NVIDIA est acquis ; le SDK reste intact.
#
# L'IMAGE EST RECONSTRUITE d'abord (comme run.sh) : une image plus ancienne que tools/deps/linux-from-source.sh embarque
# un FFmpeg d'avant --disable-bzlib, et le contrôle de portabilité de package-linux.sh (libbz2.so.1.0 n'existe que sous
# Debian et Ubuntu) refuse alors le paquet. Ce contrôle n'est jamais contourné ici.
set -euo pipefail

REPO="${1:?dépôt a la version etiquetee (worktree)}"
TAG="${2:?etiquette, par exemple v0.5.0}"
OUT="$(mkdir -p "${3:?dossier de sortie}" && cd "$3" && pwd)"
REPO="$(cd "$REPO" && pwd)"
TRT="${KIRARI_TRT_ROOT:-$HOME/kirari-trt-release}"
RELEASE_REPO="${KIRARI_RELEASE_REPO:-$(sed -n 's/^KIRARI_RELEASE_REPO=//p' "$REPO/tools/release/versions.env")}"
CUDA="${CUDA_DIR:-/opt/cuda}"
CCCL="${CCCL_DIR:-/usr/include/cccl}"
IMAGE=kirari-preflight
STAGE=deps

[ -d "$CUDA" ] || { echo "$CUDA absent (CUDA_DIR)" >&2; exit 1; }
# Le paquet de ce poste et celui de trt-package.yml partent sous le même nom trt-<empreinte> (A28-10) : le
# TensorRT et la série CUDA d'ici doivent être ceux de versions.env, que les [[vendor_file]] font tirer au client.
. "$REPO/tools/release/versions.env"
: "${TENSORRT_LINUX_BUILDER_URL:?}" "${TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE:?}" "${TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256:?}" "${TENSORRT_LINUX_BUILDER_SHA256:?}"
builder="${KIRARI_TRTEXEC:-$TRT/bin/trtexec}"
if [ ! -x "$builder" ] || [ "$(sha256sum "$builder" | cut -d' ' -f1)" != "$TENSORRT_LINUX_BUILDER_SHA256" ]; then
  [ -z "${KIRARI_TRTEXEC:-}" ] || { echo "empreinte constructeur brut inattendue : $builder" >&2; exit 1; }
  builder=""  # ancien SDK intact : on prendra le petit .deb épinglé, pas le binaire historique
fi
header="$(find "$TRT" -maxdepth 3 -name NvInferVersion.h | head -1)"
[ -n "$header" ] || { echo "NvInferVersion.h introuvable sous $TRT" >&2; exit 1; }
IFS=. read -r want_major want_minor want_patch _ <<<"$TENSORRT_LIBS_VERSION"
for part in "MAJOR $want_major" "MINOR $want_minor" "PATCH $want_patch"; do
  read -r name value <<<"$part"
  grep -Eq "#define TRT_${name}_ENTERPRISE +$value\b" "$header" ||
    { echo "$header n'est pas TensorRT $TENSORRT_LIBS_VERSION (TRT_${name}_ENTERPRISE) : versions.env" >&2; exit 1; }
done
nvcc_series="$("$CUDA/bin/nvcc" --version | sed -n 's/.*release \([0-9]*\.[0-9]*\).*/\1/p')"
[ "$nvcc_series" = "$CUDA_REDIST_SERIES" ] ||
  { echo "nvcc de $CUDA en CUDA ${nvcc_series:-?}, versions.env demande $CUDA_REDIST_SERIES" >&2; exit 1; }
# Une étiquette du lecteur : le dépôt doit être à son commit (le SHA-256 de l'archive en dépend). Une release « trt-<empreinte> »
# (tools/release/trt-package.sh, KIRARI_ALLOW_UNTAGGED=1) n'est pas une étiquette git : le dépôt propre suffit.
if [ -z "${KIRARI_ALLOW_UNTAGGED:-}" ]; then
  [ "$(git -C "$REPO" rev-parse HEAD)" = "$(git -C "$REPO" rev-list -n1 "$TAG")" ] \
    || { echo "$REPO n'est pas à l'étiquette $TAG : le SHA-256 de l'archive en dépend" >&2; exit 1; }
fi
[ -z "$(git -C "$REPO" status --porcelain --untracked-files=no)" ] || { echo "$REPO a des changements locaux" >&2; exit 1; }

# L'image, depuis les fichiers du dépôt à l'étiquette (le contexte de run.sh).
CTX="$(mktemp -d)"
builder_stage=""
cleanup() {
  rm -rf "$CTX"
  if [ -n "$builder_stage" ]; then
    rm -f "$builder_stage/trtexec" "$builder_stage/trtexec.deb"
    rmdir "$builder_stage"
  fi
}
trap cleanup EXIT
if [ -z "$builder" ]; then
  builder_stage="$(mktemp -d)"
  curl -fsSL --proto =https --proto-redir =https --max-filesize "$TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE" \
    "$TENSORRT_LINUX_BUILDER_URL" -o "$builder_stage/trtexec.deb"
  [ "$(stat -c %s "$builder_stage/trtexec.deb")" = "$TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE" ] ||
    { echo "taille archive constructeur inattendue" >&2; exit 1; }
  [ "$(sha256sum "$builder_stage/trtexec.deb" | cut -d' ' -f1)" = "$TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256" ] ||
    { echo "empreinte archive constructeur inattendue" >&2; exit 1; }
  builder="$builder_stage/trtexec"
  ar p "$builder_stage/trtexec.deb" data.tar.xz | tar -xJOf - ./usr/bin/trtexec > "$builder"
  [ "$(sha256sum "$builder" | cut -d' ' -f1)" = "$TENSORRT_LINUX_BUILDER_SHA256" ] ||
    { echo "empreinte constructeur brut inattendue" >&2; exit 1; }
  chmod 755 "$builder"
fi
builder="$(realpath "$builder")"
mkdir -p "$CTX/tools/deps" "$CTX/tools/release"
cp "$REPO/tools/release/preflight/Dockerfile" "$CTX/"
cp "$REPO/tools/deps/linux-from-source.sh" "$CTX/tools/deps/"
cp "$REPO/tools/release/versions.env" "$CTX/tools/release/"
mkdir -p "$CTX/ports/libplacebo" "$CTX/ports/libass"
cp "$REPO/ports/libplacebo/0001-kirari-present-timing.patch" "$CTX/ports/libplacebo/"
cp "$REPO/ports/libass/rendu-sur-plusieurs-fils.patch" "$CTX/ports/libass/"
docker build -q -t "$IMAGE:$STAGE" --target "$STAGE" "$CTX" >/dev/null
echo "image $IMAGE:$STAGE à jour"

docker run --rm -u root -v kirari-preflight-work-cuda:/w -v kirari-preflight-cache:/c "$IMAGE:$STAGE" chown runner:runner /w /c
docker run --rm \
  -v "$REPO:/src:ro" -v "$OUT:/out" \
  -v kirari-preflight-work-cuda:/home/runner/work -v kirari-preflight-cache:/home/runner/.cache \
  -v "$CUDA:/opt/cuda:ro" -v "$CUDA:/usr/local/cuda:ro" -v "$CCCL:/usr/include/cccl:ro" -v "$TRT:/trt:ro" \
  -v "$builder:/trtexec:ro" -e KIRARI_TRTEXEC=/trtexec \
  -e KIRARI_WITH_CUDA=ON -e KIRARI_TENSORRT_ROOT=/trt -e KIRARI_WITHOUT_MODELS=1 -e KIRARI_PACKAGE_NVIDIA=1 \
  -e KIRARI_RELEASE_REPO="$RELEASE_REPO" -e KIRARI_RELEASE_TAG="$TAG" \
  "$IMAGE:$STAGE" bash -c '
    set -uo pipefail
    export PATH=/opt/cuda/bin:$PATH CUDACXX=/opt/cuda/bin/nvcc
    repo=/home/runner/work/repo
    mkdir -p "$repo" || exit 1
    find "$repo" -mindepth 1 -maxdepth 1 ! -name build -exec rm -rf {} +
    tar -C /src --exclude=./build --exclude=./out --exclude=./.git --exclude="./.venv*" -cf - . | tar -C "$repo" -xf -
    cd "$repo" || exit 1
    tools/release/package-linux.sh /out/package 2>&1 | tee /out/package.log
    exit "${PIPESTATUS[0]}"
  '
echo "paquet : $OUT/package ; ensuite : tools/release/attach-nvidia-linux.sh $OUT/package $TAG --publish"
