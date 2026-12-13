#!/usr/bin/env bash
# Garde des tables Vulkan (ADR 0018, réponse 3) : une étiquette finale exige au moins une table pré-réglée dans
# src/gpu/vulkan/backend/tune/presets.cpp, relevée sous la version d'abaissement et la version des candidats en
# cours. Une table plus ancienne est ignorée par le lecteur : la livrer reviendrait à n'en livrer aucune.
# Usage : check-vk-presets.sh [racine du dépôt].
set -euo pipefail

root="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
backend="$root/src/gpu/vulkan/backend"
presets="$backend/tune/presets.cpp"
lowering="$(sed -n 's/.*kLoweringVersion = \([0-9]*\);.*/\1/p' "$backend/net/lower.h")"
candidates="$(sed -n 's/.*kCandidateSet = "\([^"]*\)".*/\1/p' "$backend/tune/autotune.cpp")"
[ -n "$lowering" ] && [ -n "$candidates" ] || { echo "::error::version d'abaissement ou des candidats introuvable"; exit 1; }
# Espaces et retours à la ligne ôtés : clang-format coupe l'initialisation d'une table sur plusieurs lignes.
# « m8 » et « q12 » : la même version sur un appareil à tuiles 8 × 16 × 16 ou sans matrices (candidate_set).
current="$(tr -d ' \n' < "$presets" | grep -oE "\.candidates=\"$candidates(m8|q12)?\",\.lowering=$lowering," | wc -l || true)"
if [ "$current" -eq 0 ]; then
  echo "::error::aucune table Vulkan relevée sous l'abaissement $lowering et les candidats $candidates" \
       "(tools/vk/presets_from_cache.py) : une étiquette finale en exige une"
  exit 1
fi
echo "tables Vulkan : $current table(s) sous l'abaissement $lowering, candidats $candidates"
