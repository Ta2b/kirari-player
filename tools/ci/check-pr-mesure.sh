#!/usr/bin/env bash
# Une branche qui touche src/gpu ou src/kernels cite une mesure dans un de ses messages de commit (modèle de PR :
# .github/pull_request_template.md) : un temps, un banc (pr_bench, nsys, ncu), une parité, ou, pour un déplacement
# sans changement de calcul, le témoin (ADR 0017 §7 : empreinte des images identique au bit). Léger exprès : il
# demande qu'une mesure soit dite, pas qu'elle soit bonne. Sur main, ou sans historique de main, rien à faire.
set -euo pipefail
base_ref="${KIRARI_BASE_REF:-origin/main}"
if ! git rev-parse --verify -q "$base_ref" >/dev/null; then
  git fetch -q --no-tags origin main 2>/dev/null || { echo "mesure : pas de $base_ref, contrôle sauté"; exit 0; }
fi
base=$(git merge-base HEAD "$base_ref" 2>/dev/null) || { echo "mesure : historique trop court, contrôle sauté"; exit 0; }
if [[ "$base" == "$(git rev-parse HEAD)" ]]; then
  echo "mesure : rien au-delà de $base_ref"
  exit 0
fi
touched=$(git diff --name-only "$base" HEAD -- src/gpu src/kernels)
if [[ -z "$touched" ]]; then
  echo "mesure : ni src/gpu ni src/kernels touchés"
  exit 0
fi
# Le journal lu en entier d'abord : sous pipefail, grep -q qui sort au premier motif ferme le tube, git log
# meurt de SIGPIPE et le test échouait sur une branche au long historique (mesure pourtant citée).
messages=$(git log --format=%B "$base..HEAD")
if grep -qiE 'mesur|pr_bench|nsys|ncu|banc|parit|t(e|é)moin|[0-9]+([,.][0-9]+)? ?(ms|µs|us|dB|%)' <<<"$messages"; then
  echo "mesure : citée"
  exit 0
fi
printf '%s\n' "$touched"
echo "::error::src/gpu ou src/kernels changé sans mesure citée dans les messages de commit (avant/après, banc, parité, témoin)"
exit 1
