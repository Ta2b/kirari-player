#!/usr/bin/env bash
# Comments under src/: neither a person's name nor a date. The reason for a choice belongs in the comment or a
# test; who asked for it and when, in the git history. A date is written with its year: "12/11/2026", or a
# month spelled out, in English or in French, followed by a year ("November 2026", "novembre 2026"). "16/10" or
# "30/12" alone are ratios, scales or counters, and a format example ("2027-02-27") is not a writing date. Say
# the effect ("before fix X"), not the moment.
set -euo pipefail
cd "$(dirname "$0")/../.."
months_en='january|february|march|april|may|june|july|august|september|october|november|december'
months_fr='janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre'
months="$months_en|$months_fr"
pattern="(//|#|/\\*).*(Tatoub|\\b[0-3][0-9]/[01][0-9]/20[0-9]{2}\\b|\\b($months) 20[0-9]{2}\\b)"
if found="$(git grep -n -I -i -E "$pattern" -- src)"; then
  echo "commentaire avec un nom ou une date (P5.37) :" >&2
  echo "$found" >&2
  exit 1
fi
echo "commentaires : ni nom ni date"
