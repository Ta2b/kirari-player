#!/usr/bin/env bash
# A thread under src/ starts through start_thread (core/thread.h): named for the tools, at base priority, with
# no exception ending in std::terminate nor a system refusal that stops the player. The player goes through
# background_thread (app/play/system/background_thread.h), which logs. Refused outside core/thread.h:
# constructing a std::thread or a std::jthread, temporary or named ("std::jthread t([…] {…})", "std::thread
# t{&Class::f, this}"), and std::async, whose refused thread throws std::system_error (start_task returns a
# refusal instead); declaring a member stays allowed.
set -euo pipefail
hits=$(git ls-files -z -- 'src/*.cpp' 'src/*.h' ':!src/core/thread.h' | xargs -0 perl -ne '
  (my $code = $_) =~ s{"(?:\\.|[^"\\])*"}{""}g;
  $code =~ s{//.*}{};
  print "$ARGV:$.: $_" if $code =~ /\bstd::j?thread\s*[({]|\bstd::j?thread\s+\w+\s*[({]\s*[\[&]|\bnew\s+std::j?thread\b|<std::j?thread>\s*\(|\bstd::async\s*\(/;
  close ARGV if eof;')
if [[ -n "$hits" ]]; then
  printf '%s\n' "$hits"
  echo "::error::a thread of src/ starts with start_thread, background_thread or start_task, not with std::thread or std::async"
  exit 1
fi
