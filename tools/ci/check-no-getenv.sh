#!/usr/bin/env bash
# Aucune option ne vient de l'environnement : play.toml ou la ligne de commande seulement. Interdit dans src/,
# hors commentaires et chaînes : lire une variable (getenv et ses variantes POSIX, Windows et SDL, appelées,
# prises par adresse ou importées par using) ou tout le bloc (environ, _wenviron,
# GetEnvironmentStrings, _NSGetEnviron). Exceptions, chacune limitée à ce qu'elle nomme (une marque n'exempte pas
# une autre variable lue sur la même ligne) :
# - « env: hérité » : le bloc (environ, _NSGetEnviron…) transmis tel quel à un processus enfant, aucune valeur lue ;
# - « env: lanceur » : getenv("APPIMAGE"), le fait posé par le lanceur d'un paquet ;
# - « env: système » : getenv("XDG_…"), une variable de la norme XDG que la session ou le lanceur pose
#   (XDG_CACHE_HOME, C34-13 ; XDG_ACTIVATION_TOKEN, C34-15), ou la langue dans l'ordre de gettext
#   (LANGUAGE, LC_ALL, LC_MESSAGES, LANG ; Q15) ;
# - « env: banc » : getenv("KIRARI_AB_…"), les essais A/B documentés (registre des essais).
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
