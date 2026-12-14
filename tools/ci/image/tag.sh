#!/usr/bin/env bash
# L'étiquette de l'image de la CI : les 12 premiers caractères de l'empreinte de ses entrées. ci.yml et
# ci-image.yml la nomment ; check-ci-image.sh vérifie qu'elles suivent ces fichiers.
set -euo pipefail
cd "$(dirname "$0")/../../.."
cat tools/ci/image/Dockerfile tools/release/versions.env tools/ci/requirements/meson.txt tools/ci/requirements/cmake.txt |
  sha256sum | cut -c1-12
