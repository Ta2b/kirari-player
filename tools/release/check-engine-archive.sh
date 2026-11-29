#!/usr/bin/env bash
# Contrôle de publication commun aux deux plateformes : aucun binaire de NVIDIA dans l'archive.
#   tools/release/check-engine-archive.sh <archive.tar.gz> <engines.lock>
set -euo pipefail

exec python3 "$(dirname "$0")/check-engine-archive.py" "$@"
