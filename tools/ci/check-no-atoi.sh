#!/usr/bin/env bash
# Numbers are read by from_chars, which reports failure and the end of the text read: atoi and the like return
# 0 on "abc" without saying anything, sscanf reads beyond what one expects. Forbidden under src/, outside
# comments and strings.
set -euo pipefail
cd "$(dirname "$0")/../.."
names='atoi|atol|atoll|atof|sscanf|swscanf|vsscanf|strtod|strtof|strtold|strtol|strtoll|strtoul|strtoull|stoi|stol|stoll|stoul|stoull|stof|stod|stold'
# The stream, wide and Microsoft variants too.
names+='|scanf|fscanf|vscanf|vfscanf|wscanf|fwscanf|strtoimax|strtoumax|wcstol|wcstoll|wcstoul|wcstoull|wcstod|wcstof'
names+='|_wtoi|_wtol|_wtof|_atoi64|_wtoi64|_strtoi64|_strtoui64'
hits=$(git ls-files -z -- 'src/*' | KIRARI_NAMES="$names" xargs -0 perl -ne '
  BEGIN { $re = qr/\b(?:$ENV{KIRARI_NAMES})\s*\(/ }
  (my $code = $_) =~ s{\x27(?:\\.|[^\x27\\])\x27}{}g;
  $code =~ s{"(?:\\.|[^"\\])*"}{""}g;
  $code =~ s{//.*}{};
  print "$ARGV:$.: $_" if $code =~ $re;
  close ARGV if eof;')
if [[ -n "$hits" ]]; then
  printf '%s\n' "$hits"
  echo "::error::a number is read with from_chars in src/ (atoi, atof and sscanf are forbidden)"
  exit 1
fi
