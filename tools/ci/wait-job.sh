#!/usr/bin/env bash
# Attend la fin d'un autre job du même lancement, désigné par la fin de son nom (« TensorRT Windows (x64) » : appelé
# par release.yml, il s'appelle « windows / TensorRT Windows (x64) »). Sort 0 s'il a réussi ou a été sauté, 1 sinon.
# Le lecteur Windows se construit ainsi en même temps que le paquet TensorRT dont il prend l'index (release-windows.yml).
#   tools/ci/wait-job.sh "<fin du nom>"   (GH_TOKEN, GITHUB_REPOSITORY, GITHUB_RUN_ID ; WAIT_JOB_DELAY en secondes)
set -euo pipefail
export WAIT_JOB="$1"
delay="${WAIT_JOB_DELAY:-60}"
missing=0
while :; do
  # La dernière tentative de chaque job (filter=latest, le défaut de l'API).
  state="$(gh api "repos/$GITHUB_REPOSITORY/actions/runs/$GITHUB_RUN_ID/jobs?per_page=100" \
    --jq '[.jobs[] | select(.name | endswith(env.WAIT_JOB))][0] // {} | "\(.status // "") \(.conclusion // "")"')"
  case "$state" in
    "completed success" | "completed skipped")
      echo "« $WAIT_JOB » : ${state#completed }"
      exit 0
      ;;
    completed*)
      echo "::error::« $WAIT_JOB » a fini en ${state#completed } : rien à attendre de lui"
      exit 1
      ;;
    " ")
      missing=$((missing + 1))
      [ "$missing" -lt 5 ] || { echo "::error::aucun job « $WAIT_JOB » dans ce lancement"; exit 1; }
      ;;
  esac
  echo "« $WAIT_JOB » : $state, nouvel essai dans $delay s"
  sleep "$delay"
done
