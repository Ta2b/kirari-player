#!/usr/bin/env bash
# Un fil de src/ part par start_thread (core/thread.h) : nommé pour les outils, à la priorité de base, sans
# exception qui finisse dans std::terminate ni refus du système qui arrête le lecteur. Le lecteur passe par
# background_thread (app/play/system/background_thread.h), qui journalise. Refusé hors de core/thread.h : la
# construction d'un std::thread ou d'un std::jthread, temporaire ou nommé (« std::jthread t([…] {…}) »,
# « std::thread t{&Classe::f, this} ») ; déclarer un membre reste permis.
set -euo pipefail
hits=$(git ls-files -z -- 'src/*.cpp' 'src/*.h' ':!src/core/thread.h' | xargs -0 perl -ne '
  (my $code = $_) =~ s{"(?:\\.|[^"\\])*"}{""}g;
  $code =~ s{//.*}{};
  print "$ARGV:$.: $_" if $code =~ /\bstd::j?thread\s*[({]|\bstd::j?thread\s+\w+\s*[({]\s*[\[&]|\bnew\s+std::j?thread\b|<std::j?thread>\s*\(/;
  close ARGV if eof;')
if [[ -n "$hits" ]]; then
  printf '%s\n' "$hits"
  echo "::error::un fil de src/ part par start_thread ou background_thread, pas par std::thread"
  exit 1
fi
