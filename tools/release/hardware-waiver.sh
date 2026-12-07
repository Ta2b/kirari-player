#!/usr/bin/env bash
# Dérogation écrite aux rapports des tests matériels d'une étiquette finale (release-guard.yml, C28-02). Elle se donne
# dans tools/release/hardware-waivers.txt, une ligne par étiquette : « <étiquette> <préversion de référence> <raison> ».
# Elle ne vaut que si rien de ce que les tests matériels jugent n'a bougé depuis la préversion de référence : aucune
# différence entre les deux commits dans les chemins de « judged » ci-dessous (ADR 0018 §5) : les noyaux et leurs
# backends, les lecteurs de poids et découpes (src/onnx), NVDEC (src/media), le choix des moteurs (src/chain), la
# construction (architectures et drapeaux CUDA) et les modèles livrés.
#
#   tools/release/hardware-waiver.sh <étiquette> [dépôt]
#   0 : dérogation acceptée (la raison est affichée) ; 3 : aucune dérogation pour cette étiquette ; 1 : refusée.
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
