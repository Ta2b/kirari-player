#!/usr/bin/env bash
# Guard of the Vulkan tables: a final tag requires at least one preset table in
# src/gpu/vulkan/backend/tune/presets.cpp, recorded under the current lowering version and candidate version.
# An older table is ignored by the player: shipping it would amount to shipping none. Usage:
# check-vk-presets.sh [repository root].
set -euo pipefail

root="${1:-$(cd "$(dirname "$0")/../.." && pwd)}"
backend="$root/src/gpu/vulkan/backend"
presets="$backend/tune/presets.cpp"
lowering="$(sed -n 's/.*kLoweringVersion = \([0-9]*\);.*/\1/p' "$backend/net/lower.h")"
candidates="$(sed -n 's/.*kCandidateSet = "\([^"]*\)".*/\1/p' "$backend/tune/autotune.cpp")"
[ -n "$lowering" ] && [ -n "$candidates" ] || { echo "::error::version d'abaissement ou des candidats introuvable"; exit 1; }
# Spaces and line breaks removed: clang-format splits a table's initialisation over several lines. "m8" and
# "q12": the same version on a device with 8 × 16 × 16 tiles or without matrices (candidate_set).
current="$(tr -d ' \n' < "$presets" | grep -oE "\.candidates=\"$candidates(m8|q12)?\",\.lowering=$lowering," | wc -l || true)"
if [ "$current" -eq 0 ]; then
  echo "::error::aucune table Vulkan relevée sous l'abaissement $lowering et les candidats $candidates" \
       "(tools/vk/presets_from_cache.py) : une étiquette finale en exige une"
  exit 1
fi
echo "tables Vulkan : $current table(s) sous l'abaissement $lowering, candidats $candidates"
