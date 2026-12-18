#!/usr/bin/env bash
# No option comes from the environment: play.toml or the command line only. Forbidden under src/, outside
# comments and strings: reading a variable (getenv and its POSIX, Windows and SDL variants, called, taken by
# address or imported by using) or the whole block (environ, _wenviron, GetEnvironmentStrings, _NSGetEnviron).
# Exceptions, each limited to what it names (a marker does not exempt another variable read on the same line):
# - "env: hérité": the block (environ, _NSGetEnviron…) passed as is to a child process, no value read;
# - "env: lanceur": getenv("APPIMAGE"), the fact set by a package's launcher;
# - "env: système": getenv("XDG_…"), a variable of the XDG standard the session or the launcher sets
#   (XDG_CACHE_HOME; XDG_ACTIVATION_TOKEN), or the language in gettext's order (LANGUAGE, LC_ALL, LC_MESSAGES,
#   LANG);
# - "env: banc": getenv("KIRARI_AB_…"), the documented A/B trials (trial registry).
set -euo pipefail
names='secure_getenv|getenv|_wgetenv|getenv_s|_wgetenv_s|_dupenv_s|_wdupenv_s|SDL_getenv|SDL_getenv_unsafe'
names+='|SDL_GetEnvironment\w*|GetEnvironmentVariable[AW]?|GetEnvironmentStrings[AW]?|ExpandEnvironmentStrings[AW]?|_NSGetEnviron'
names+='|environ|_environ|__environ|_wenviron'
hits=$(git ls-files -z -- 'src/*' | KIRARI_ENV_NAMES="$names" xargs -0 perl -ne '
  BEGIN { $re = qr/\b(?:$ENV{KIRARI_ENV_NAMES})\b/ }
  my $scan = $_;
  my %allowed = (
    "banc"    => qr/\b(?:std::)?getenv\(\s*"KIRARI_AB_[A-Z0-9_]+"\s*\)/,
    "lanceur" => qr/\b(?:std::)?getenv\(\s*"APPIMAGE"\s*\)/,
    "système" => qr/\b(?:std::)?getenv\(\s*"(?:XDG_[A-Z_]+|LANGUAGE|LANG|LC_ALL|LC_MESSAGES)"\s*\)/,
    "hérité"  => qr/\b(?:environ|_environ|__environ|_wenviron|_NSGetEnviron|GetEnvironmentStrings[AW]?)\b/,
  );
  if (/\/\/.*\benv: (banc|lanceur|système|hérité)/) {
    my $mark = $1;
    $scan =~ s{$allowed{$mark}}{""}g;
  }
  (my $code = $scan) =~ s{\x27(?:\\.|[^\x27\\])\x27}{}g;
  $code =~ s{"(?:\\.|[^"\\])*"}{""}g;
  $code =~ s{//.*}{};
  print "$ARGV:$.: $_" if $code =~ $re;
  close ARGV if eof;')
if [[ -n "$hits" ]]; then
  printf '%s\n' "$hits"
  echo "::error::l'environnement ne se lit pas dans src/ (règle « aucune bascule cachée »)"
  exit 1
fi
