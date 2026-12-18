#!/usr/bin/env bash
# Written waiver of the hardware test reports of a final tag (release-guard.yml). It is given in
# tools/release/hardware-waivers.txt, one line per tag: "<tag> <reference pre-release> <reason>". It only
# holds if nothing the hardware tests judge has moved since the reference pre-release: no difference between
# the two commits in the "judged" paths below: the kernels and their backends, the weight readers and splits
# (src/onnx), NVDEC (src/media), the engine choice (src/chain), the build (architectures and CUDA flags) and
# the shipped models.
#
#   tools/release/hardware-waiver.sh <tag> [repository]
#   0: waiver accepted (the reason is shown); 3: no waiver for this tag; 1: refused.
set -euo pipefail

[ $# -ge 1 ] || { sed -n '2,10p' "$0"; exit 2; }
tag=$1
root="${2:-$(cd "$(dirname "$0")/../.." && pwd)}"
here="$(cd "$(dirname "$0")" && pwd)"
waivers="$root/tools/release/hardware-waivers.txt"
[ -f "$waivers" ] || exit 3
line="$(grep -E "^${tag//./\\.}[[:space:]]" "$waivers" | head -n 1 || true)"
[ -n "$line" ] || exit 3
read -r _ reference reason <<<"$line"
if [ -z "${reference:-}" ] || [ -z "${reason:-}" ]; then
  echo "::error::dérogation de $tag incomplète : « <étiquette> <préversion de référence> <raison> »" >&2
  exit 1
fi
if [[ "$reference" != *-* ]]; then
  echo "::error::dérogation de $tag : la référence $reference n'est pas une préversion" >&2
  exit 1
fi
if [ "${reference%%-*}" != "$tag" ]; then
  echo "::error::dérogation de $tag : la référence $reference est d'une autre version" >&2
  exit 1
fi
git -C "$root" rev-parse -q --verify "refs/tags/$reference^{commit}" >/dev/null \
  || { echo "::error::dérogation de $tag : l'étiquette $reference est introuvable" >&2; exit 1; }
judged=(src/gpu src/kernels src/lower src/core src/onnx src/media src/chain cmake CMakeLists.txt CMakePresets.json
        tools/release/fetch-models.sh tools/release/models-production.txt tools/upscale/models tools/span/models)
changed="$(git -C "$root" diff --name-only "$reference" HEAD -- "${judged[@]}")"
if [ -n "$changed" ]; then
  echo "::error::dérogation de $tag refusée : $(wc -l <<<"$changed") fichiers de ${judged[*]} ont changé depuis $reference, les tests matériels sont à refaire" >&2
  exit 1
fi
echo "::warning::$tag sans rapports des tests matériels, par dérogation : ${judged[*]} identiques à $reference. Raison : $reason"
