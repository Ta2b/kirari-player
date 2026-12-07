#!/usr/bin/env bash
# Le verdict reproductible sur le PC NVIDIA (CachyOS) : toute la suite, puis les tests cachés sur la vraie carte
# et les modèles installés (étiquettes nvidia|gpu|models), un JUnit, et un test matériel sauté compte comme un
# échec (C40-01, C40-04). À lancer avant chaque étiquette ; le résultat se joint à la release.
#   tools/test-pc.sh            construit linux-prefix-cuda (sm_89), puis teste.
# Prérequis : KIRARI_DEPS_PREFIX, KIRARI_MODELS_DIR (le dossier rife/ que remplit tools/release/fetch-models.sh).
# KIRARI_MODELS_DIR est une variable du cache de CMake, pas de l'environnement : elle est passée ici, avec les dossiers
# qui en dérivent et qu'une construction déjà configurée garderait sinon (TemporalFix et GMFSS suivent les voisins).
set -euo pipefail
cd "$(dirname "$0")/.."
models="${KIRARI_MODELS_DIR:?KIRARI_MODELS_DIR : le dossier rife/ de tools/release/fetch-models.sh}"
[ -d "$models" ] || { echo "test-pc : $models n'est pas un dossier" >&2; exit 1; }
gmfss="$models"
[ -f "$models/gmfss_fortuna_union_pair.onnx" ] || [ ! -d "$(dirname "$models")/gmfss" ] || gmfss="$(dirname "$models")/gmfss"
cmake --preset linux-prefix-cuda -DKIRARI_HARDWARE_TESTS_STRICT=ON -DKIRARI_MODELS_DIR="$models" \
  -DKIRARI_RIFE_MODEL_DIR="$models" -DKIRARI_DRBA_MODEL_DIR="$models" -DKIRARI_GMFSS_MODEL_DIR="$gmfss" \
  -DKIRARI_TFIX_MODEL_DIR="$(dirname "$models")/temporalfix"
cmake --build --preset linux-prefix-cuda
tools/ci/check-hardware-tests.sh build/linux-prefix-cuda
junit="build/linux-prefix-cuda/junit-pc.xml"
status=0
ctest --preset linux-prefix-cuda --output-junit "$PWD/$junit" || status=$?
ctest --preset linux-prefix-cuda-hardware --output-junit "$PWD/build/linux-prefix-cuda/junit-pc-hardware.xml" || status=$?
# Aucun test matériel sauté : un pilote absent ou un chemin de modèles faux ne passe pas pour un succès.
skipped="$(grep -c '<skipped' build/linux-prefix-cuda/junit-pc-hardware.xml || true)"
echo "tests matériels sautés : $skipped"
if [ "$skipped" -gt 0 ] || [ "$status" -ne 0 ]; then
  echo "test-pc : échec (statut ctest $status, $skipped sautés)" >&2
  exit 1
fi
echo "test-pc : vert. JUnit : $junit"
