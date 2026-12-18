#!/usr/bin/env bash
# ci.yml names the image of its Linux jobs by the fingerprint of its inputs (tools/ci/image/tag.sh): an input
# changed without the new tag would run CI on the old image, without the change.
set -euo pipefail
cd "$(dirname "$0")/../.."
want="$(tools/ci/image/tag.sh)"
bad="$(grep -ho 'ghcr.io/ta2b/kirari-ci:[0-9a-f]*' .github/workflows/ci.yml .github/workflows/rules.yml | sort -u | grep -v ":$want\$" || true)"
if [ -n "$bad" ] || ! grep -q "ghcr.io/ta2b/kirari-ci:$want" .github/workflows/ci.yml; then
  echo "::error::ci.yml doit nommer ghcr.io/ta2b/kirari-ci:$want (tools/ci/image/tag.sh) ; trouvé : ${bad:-rien}"
  echo "Lancer ci-image.yml sur la branche (ou attendre son passage sur main), puis poser l'étiquette dans ci.yml."
  exit 1
fi
echo "image de la CI : $want"
