#!/usr/bin/env bash
# A log does not say where the videos are: kirari.log gets attached to a public report. A log call (info,
# warn, error, critical, debug, trace; via ->, . or ::) under src/ that writes a path through core::to_utf8 or
# utf8_path must go through filename() or stem(). The remaining calls (application folders, export or engine
# paths, already reduced to their name by the report) can only go down: a count under kMax fails until kMax
# is lowered to it.
set -euo pipefail
cd "$(dirname "$0")/../.."
readonly kMax=4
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
  echo "log: $count calls write a full path, at most $kMax; log filename()" >&2
  printf '%s\n' "$hits" >&2
  exit 1
fi
if ((count < kMax)); then
  echo "log: $count calls write a full path, fewer than kMax=$kMax: lower kMax to $count in $0" >&2
  exit 1
fi
echo "log: $count calls with a full path (at most $kMax)"
