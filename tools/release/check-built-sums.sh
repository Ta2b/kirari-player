#!/usr/bin/env bash
# release.yml's "publier" job signs the bytes it downloads from the releases repository: they must be those
# the build jobs produced. Each platform job outputs the SHA-256 of its archive (job output, never read back
# from the release); this script compares them with what was downloaded, before any signature. An archive
# whose expected SHA-256 is empty is not checked if it is also missing from the folder (macOS, optional);
# missing on one side only, it is an error.
#
#   tools/release/check-built-sums.sh <downloaded folder> <archive name>=<built sha256>...
set -euo pipefail

[ $# -ge 2 ] || { sed -n '2,10p' "$0"; exit 2; }
dir=$1; shift
fail=0
for pair in "$@"; do
  name=${pair%%=*} want=${pair#*=}
  file="$dir/$name"
  if [ -z "$want" ]; then
    if [ -e "$file" ]; then
      echo "::error::$name est dans la release mais aucun job de construction n'en a donné l'empreinte" >&2
      fail=1
    else
      echo "$name : non construite, ignorée"
    fi
    continue
  fi
  [ -s "$file" ] || { echo "::error::$name absent de la release" >&2; fail=1; continue; }
  got="$(sha256sum "$file" | cut -d' ' -f1)"
  if [ "$got" != "$want" ]; then
    echo "::error::$name : le SHA-256 téléchargé ($got) n'est pas celui que le job de construction a produit ($want) : archive remplacée dans la release ?" >&2
    fail=1
  else
    echo "$name : identique à la construction"
  fi
done
exit "$fail"
