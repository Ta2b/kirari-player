#!/usr/bin/env bash
# Comments under src/: neither a person's name nor a date. The reason for a choice belongs in the comment or a
# test; who asked for it and when, in the git history. A date is written with its year: "12/11/2026", a month
# spelled out or abbreviated, in English or in French, followed by a year ("November 2026", "Dec 2026",
# "novembre 2026"), or in ISO ("2026-12-03", "2026-12"). "16/10" or "30/12" alone are ratios, scales or
# counters, and a quoted format example ("2027-02-27", a quote before it in the comment) is not a writing date.
# Say the effect ("before fix X"), not the moment.
set -euo pipefail
cd "$(dirname "$0")/../.."
months_en='january|february|march|april|may|june|july|august|september|october|november|december'
months_fr='janvier|février|fevrier|mars|avril|mai|juin|juillet|août|aout|septembre|octobre|novembre|décembre|decembre'
months_short='jan|feb|mar|apr|jun|jul|aug|sep|sept|oct|nov|dec|janv|févr|fevr|avr|juil|déc'
months="$months_en|$months_fr|($months_short)\\.?"
pattern="(//|#|/\\*).*(Tatoub|\\b[0-3][0-9]/[01][0-9]/20[0-9]{2}\\b|\\b($months) 20[0-9]{2}\\b)"
pattern="$pattern|(//|#|/\\*)[^\"]*\\b20[0-9]{2}-[01][0-9]\\b"
if found="$(git grep -n -I -i -E "$pattern" -- src)"; then
  echo "comment with a name or a date:" >&2
  echo "$found" >&2
  exit 1
fi
echo "comments: no name, no date"
