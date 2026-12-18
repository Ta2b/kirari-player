#!/usr/bin/env bash
# A log does not say where the videos are: kirari.log gets attached to a public report. A log call (info,
# warn, error, critical, debug, trace; via ->, . or ::) under src/ that writes a path through core::to_utf8 or
# utf8_path must go through filename() or stem(). The remaining calls (application folders, export or engine
# paths, already reduced to their name by the report) can only go down: lower kMax.
set -euo pipefail
cd "$(dirname "$0")/../.."
readonly kMax=5
hits="$(git ls-files -z -- 'src/*.cpp' | xargs -0 perl -0777 -ne '
  while (/(?:->|\.|::)(?:info|warn|error|critical|debug|trace)\((?:[^;"]|"(?:\\.|[^"\\])*")*;/g) {
    my $call = $&;
    my $line = 1 + (() = substr($_, 0, $-[0]) =~ /\n/g);
    next unless $call =~ /(?:utf8_path|to_utf8)\(/;
    next if $call =~ /(?:filename|stem)\(\)/;
    print "$ARGV:$line\n";
  }
  ')"
count=0
[[ -n "$hits" ]] && count="$(printf '%s\n' "$hits" | wc -l)"
if ((count > kMax)); then
  echo "journal : $count appels écrivent un chemin complet, $kMax au plus ; journaliser filename() (A39-03)" >&2
  printf '%s\n' "$hits" >&2
  exit 1
fi
echo "journal : $count appels avec un chemin complet (au plus $kMax)"
