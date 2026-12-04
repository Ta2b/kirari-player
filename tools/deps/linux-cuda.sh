#!/usr/bin/env bash
# Le kit CUDA de construction du module natif (ADR 0018 §2) : nvcc, cudart, CCCL et NVTX des archives
# redistribuables de NVIDIA, à la version épinglée dans tools/release/versions.env, chaque archive vérifiée
# par son empreinte. Rien de TensorRT. Usage : linux-cuda.sh <dossier>.
set -euo pipefail

dir="${1:?usage : linux-cuda.sh <dossier>}"
root="$(cd "$(dirname "$0")/../.." && pwd)"
source "$root/tools/release/versions.env"
: "${CUDA_REDIST_SERIES:?}" "${CUDA_REDIST_VERSION:?}" "${CUDA_REDIST_MANIFEST_SHA256:?}"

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

if [ -n "${GITHUB_ENV:-}" ]; then
  {
    echo "CUDACXX=$cuda_root/bin/nvcc"
    echo "CUDAToolkit_ROOT=$cuda_root"
  } >>"$GITHUB_ENV"
fi
echo "CUDA : $cuda_root"
