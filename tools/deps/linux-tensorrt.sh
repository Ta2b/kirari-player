#!/usr/bin/env bash
# Le kit CUDA (nvcc, runtime, en-têtes) et TensorRT pour construire kirari_backend_tensorrt sous Linux,
# aux versions de tools/release/versions.env, dans le dossier donné. Le lancer, c'est accepter la
# licence du kit CUDA (https://docs.nvidia.com/cuda/eula/index.html) et celle de TensorRT
# (https://docs.nvidia.com/deeplearning/tensorrt/latest/reference/sla.html). Rien de ce dossier
# n'entre dans un paquet : la CI compile et jette (P1.17), le paquet ne garde que notre module.
#
# Le kit vient des archives redist de NVIDIA, chacune vérifiée par l'empreinte de son manifeste,
# fusionnées en un seul dossier ; TensorRT, de la roue tensorrt-cu13-libs de pypi.nvidia.com
# (bibliothèques, empreinte épinglée) et des en-têtes de NVIDIA/TensorRT au commit épinglé. Avec
# --trtexec, trtexec en plus, sorti de l'archive Linux de TensorRT (empreinte épinglée, lue en flux
# sans être gardée sur le disque). --raw-vendor choisit le membre brut du petit .deb officiel,
# identique à celui acquis par le lecteur après consentement, pour construire le module de release.
# Sous GitHub Actions, CUDACXX, CUDAToolkit_ROOT et KIRARI_TENSORRT_ROOT passent aux étapes suivantes.
#
#   tools/deps/linux-tensorrt.sh [--trtexec [--raw-vendor]] ~/kirari-nvidia
set -euo pipefail

with_trtexec=0
raw_vendor=0
while [[ "${1:-}" == --* ]]; do
  case "$1" in
    --trtexec) with_trtexec=1 ;;
    --raw-vendor) raw_vendor=1 ;;
    *) echo "option inconnue : $1" >&2; exit 1 ;;
  esac
  shift
done
dir="${1:?usage : linux-tensorrt.sh [--trtexec [--raw-vendor]] <dossier>}"
(( ! raw_vendor || with_trtexec )) || { echo "--raw-vendor exige --trtexec" >&2; exit 1; }
root="$(cd "$(dirname "$0")/../.." && pwd)"
# shellcheck source=/dev/null
source "$root/tools/release/versions.env"
: "${CUDA_REDIST_SERIES:?}" "${CUDA_REDIST_VERSION:?}" "${CUDA_REDIST_MANIFEST_SHA256:?}" "${TENSORRT_LIBS_VERSION:?}" "${TENSORRT_LIBS_SHA256:?}" "${TENSORRT_HEADERS_COMMIT:?}"

mkdir -p "$dir/downloads"
dir="$(cd "$dir" && pwd)"
downloads="$dir/downloads"

# --- Le kit CUDA : le manifeste redistrib_<version>.json épinglé (versions.env), par son empreinte. ---
redist=https://developer.download.nvidia.com/compute/cuda/redist
cuda="$CUDA_REDIST_VERSION"
case "$cuda" in "$CUDA_REDIST_SERIES".*) ;; *) echo "CUDA $cuda hors de la série $CUDA_REDIST_SERIES" >&2; exit 1 ;; esac
manifest="$downloads/redistrib_$cuda.json"
curl -fsSL "$redist/redistrib_$cuda.json" -o "$manifest"
got="$(sha256sum "$manifest" | cut -d' ' -f1)"
[ "$got" = "$CUDA_REDIST_MANIFEST_SHA256" ] ||
  { echo "manifeste CUDA $cuda : empreinte $got, attendue $CUDA_REDIST_MANIFEST_SHA256" >&2; exit 1; }
echo "CUDA $cuda (manifeste redistrib_$cuda.json)"

cuda_root="$dir/cuda"
rm -rf "${cuda_root:?}" && mkdir -p "$cuda_root"
# nvcc et son frontal, le runtime (libcudart_static.a, stubs/libcuda.so), CCCL, NVTX ; un composant
# absent d'une version est passé, un composant renommé garde ses deux noms (cuda_cccl puis cccl).
for names in cuda_nvcc cuda_crt libnvvm cuda_cudart "cuda_cccl cccl" cuda_nvtx; do
  line="$(python3 -I - "$manifest" $names <<'EOF'
import json, sys
manifest = json.load(open(sys.argv[1]))
for name in sys.argv[2:]:
    entry = manifest.get(name, {}).get("linux-x86_64")
    if entry:
        print(name, entry["relative_path"], entry["sha256"])
        break
EOF
)"
  if [ -z "$line" ]; then
    echo "  $names : absent de CUDA $cuda"
    continue
  fi
  read -r component path sha <<<"$line"
  file="$downloads/$(basename "$path")"
  [ -f "$file" ] || curl -fsSL "$redist/$path" -o "$file"
  got="$(sha256sum "$file" | cut -d' ' -f1)"
  [ "$got" = "$sha" ] || { rm -f "${file:?}"; echo "$component : empreinte $got, attendue $sha" >&2; exit 1; }
  tar -xf "$file" -C "$cuda_root" --strip-components=1
  echo "  $component"
done
[ -x "$cuda_root/bin/nvcc" ] || { echo "nvcc absent de $cuda_root" >&2; exit 1; }
# CMake (FindCUDAToolkit) cherche lib64 ; les archives redist posent lib.
[ -e "$cuda_root/lib64" ] || ln -s lib "$cuda_root/lib64"

# --- TensorRT : bibliothèques de la roue, en-têtes du dépôt de NVIDIA. ---
trt_root="$dir/tensorrt"
# Un dossier déjà extrait de cette même roue (marqueur de son empreinte) n'est pas retéléchargé : près de 4 Go.
wheel_marker="$trt_root/.wheel-$TENSORRT_LIBS_SHA256"
if [ -e "$wheel_marker" ] && [ -e "$trt_root/lib/libnvinfer.so" ]; then
  echo "TensorRT $TENSORRT_LIBS_VERSION : bibliothèques déjà extraites"
  rm -rf "${trt_root:?}/include" && mkdir -p "$trt_root/include"
else
  # (le corps de cette branche n'est pas indenté : il contient un document ici en Python)
rm -rf "${trt_root:?}" && mkdir -p "$trt_root/lib" "$trt_root/include"
wheel="$downloads/tensorrt_cu13_libs-$TENSORRT_LIBS_VERSION-py3-none-manylinux_2_28_x86_64.whl"
curl -fsSL "https://pypi.nvidia.com/tensorrt-cu13-libs/$(basename "$wheel")" -o "$wheel"
got="$(sha256sum "$wheel" | cut -d' ' -f1)"
[ "$got" = "$TENSORRT_LIBS_SHA256" ] || { echo "$wheel : empreinte $got, attendue $TENSORRT_LIBS_SHA256" >&2; exit 1; }
# La roue fait près de 4 Go : seulement libnvinfer et libnvonnxparser en sortent, puis elle s'efface.
python3 -I - "$wheel" "$trt_root/lib" <<'EOF'
import os, re, shutil, sys, zipfile
with zipfile.ZipFile(sys.argv[1]) as archive:
    for name in archive.namelist():
        base = os.path.basename(name)
        if re.fullmatch(r"lib(nvinfer|nvonnxparser)\.so\.\d+", base):
            with archive.open(name) as src, open(os.path.join(sys.argv[2], base), "wb") as dst:
                shutil.copyfileobj(src, dst)
            print("  " + base)
EOF
truncate -s 0 "$wheel"
# Le nom sans version que l'éditeur de liens cherche.
for lib in "$trt_root"/lib/lib*.so.*; do
  base="$(basename "$lib")"
  ln -sf "$base" "$trt_root/lib/${base%%.so.*}.so"
done
[ -e "$trt_root/lib/libnvinfer.so" ] || { echo "libnvinfer absent de $wheel" >&2; exit 1; }
: >"$wheel_marker"
fi

headers="$downloads/tensorrt-headers"
rm -rf "${headers:?}"
git init -q "$headers"
git -C "$headers" fetch -q --depth 1 --filter=blob:none https://github.com/NVIDIA/TensorRT "$TENSORRT_HEADERS_COMMIT"
git -C "$headers" sparse-checkout set include
git -C "$headers" checkout -q FETCH_HEAD
[ "$(git -C "$headers" rev-parse HEAD)" = "$TENSORRT_HEADERS_COMMIT" ] || { echo "en-têtes : mauvais commit" >&2; exit 1; }
cp -r "$headers/include/." "$trt_root/include/"
grep -q "TRT_MINOR_ENTERPRISE $(echo "$TENSORRT_LIBS_VERSION" | cut -d. -f2)\b" "$trt_root/include/NvInferVersion.h" ||
  { echo "en-têtes et bibliothèques de TensorRT de versions différentes" >&2; exit 1; }

if (( raw_vendor )); then
  : "${TENSORRT_LINUX_BUILDER_URL:?}" "${TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE:?}" "${TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256:?}" "${TENSORRT_LINUX_BUILDER_SHA256:?}"
  mkdir -p "$trt_root/bin"
  # L'archive est petite : l'authentifier intégralement avant d'en lire le seul membre voulu.
  # Aucun chemin de l'archive n'est extrait, aucun script de paquet n'est exécuté.
  builder_stage="$(mktemp -d "$trt_root/bin/.trtexec.XXXXXX")"
  trap 'rm -f "${builder_stage:?}/trtexec.deb" "$builder_stage/trtexec"; rmdir "$builder_stage"' EXIT
  curl -fsSL --max-filesize "$TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE" "$TENSORRT_LINUX_BUILDER_URL" -o "$builder_stage/trtexec.deb"
  got_size="$(stat -c %s "$builder_stage/trtexec.deb")"
  [ "$got_size" = "$TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE" ] ||
    { echo "archive constructeur TensorRT : taille $got_size, attendue $TENSORRT_LINUX_BUILDER_ARCHIVE_SIZE" >&2; exit 1; }
  got="$(sha256sum "$builder_stage/trtexec.deb" | cut -d' ' -f1)"
  [ "$got" = "$TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256" ] ||
    { echo "archive constructeur TensorRT : empreinte $got, attendue $TENSORRT_LINUX_BUILDER_ARCHIVE_SHA256" >&2; exit 1; }
  ar p "$builder_stage/trtexec.deb" data.tar.xz | tar -xJOf - ./usr/bin/trtexec >"$builder_stage/trtexec"
  got="$(sha256sum "$builder_stage/trtexec" | cut -d' ' -f1)"
  [ "$got" = "$TENSORRT_LINUX_BUILDER_SHA256" ] ||
    { echo "constructeur TensorRT : empreinte $got, attendue $TENSORRT_LINUX_BUILDER_SHA256" >&2; exit 1; }
  chmod 755 "$builder_stage/trtexec"
  mv -fT "$builder_stage/trtexec" "$trt_root/bin/trtexec"
  echo "  trtexec brut ($got)"
elif (( with_trtexec )); then
  : "${TENSORRT_LINUX_URL:?}" "${TENSORRT_LINUX_SHA256:?}"
  # L'archive fait près de 4 Go : lue en flux, seul bin/trtexec en sort ; son empreinte est celle du
  # flux entier, comparée avant de garder trtexec.
  mkdir -p "$trt_root/bin" "$downloads/trtexec"
  rm -f "${downloads:?}/trt.fifo" && mkfifo "$downloads/trt.fifo"
  sha256sum <"$downloads/trt.fifo" | cut -d' ' -f1 >"$downloads/trt.sha" &
  hasher=$!
  curl -fsSL "$TENSORRT_LINUX_URL" | tee "$downloads/trt.fifo" | zstd -dc |
    tar -x -C "$downloads/trtexec" --wildcards '*/bin/trtexec'
  wait "$hasher"
  got="$(cat "$downloads/trt.sha")"
  rm -f "${downloads:?}/trt.fifo" "${downloads:?}/trt.sha"
  found="$(find "$downloads/trtexec" -path '*/bin/trtexec' -type f | head -1)"
  if [ "$got" != "$TENSORRT_LINUX_SHA256" ] || [ -z "$found" ]; then
    rm -rf "${downloads:?}/trtexec"
    echo "archive TensorRT Linux : empreinte $got, attendue $TENSORRT_LINUX_SHA256 (ou trtexec absent)" >&2
    exit 1
  fi
  install -m 755 "$found" "$trt_root/bin/trtexec"
  rm -rf "${downloads:?}/trtexec"
  echo "  trtexec"
fi

if [ -n "${GITHUB_ENV:-}" ]; then
  {
    echo "CUDACXX=$cuda_root/bin/nvcc"
    echo "CUDAToolkit_ROOT=$cuda_root"
    echo "KIRARI_TENSORRT_ROOT=$trt_root"
  } >>"$GITHUB_ENV"
fi
echo "CUDA : $cuda_root ; TensorRT : $trt_root"
