#!/usr/bin/env bash
# A thread under src/ starts through start_thread (core/thread.h): named for the tools, at base priority, with
# no exception ending in std::terminate nor a system refusal that stops the player. The player goes through
# background_thread (app/play/system/background_thread.h), which logs. Refused outside core/thread.h:
# constructing a std::thread or a std::jthread, temporary or named ("std::jthread t([…] {…})", "std::thread
# t{&Class::f, this}"), and std::async, whose refused thread throws std::system_error (start_task returns a
# refusal instead); declaring a member stays allowed, constructing it in a member initializer list
# ("thread_([this] {…})") or by emplace / emplace_back does not.
set -euo pipefail
cd "$(dirname "$0")/../.."
hits=$(git ls-files -z -- 'src/*.cpp' 'src/*.h' ':!src/core/thread.h' | xargs -0 perl -e '
  my (%files, %names);
  for my $file (@ARGV) {
    open(my $in, "<", $file) or die "$file: $!";
    while (my $line = <$in>) {
      (my $code = $line) =~ s{"(?:\\.|[^"\\])*"}{""}g;
      $code =~ s{//.*}{};
      push @{$files{$file}}, [$line, $code];
      # The threads declared (members, variables, in an optional or a vector), in a header or not:
      # constructing them in a member initializer list, or by emplace, is constructing a std::thread too.
      $names{$1} = 1 while $code =~ /\bstd::j?thread\s+(\w+)\s*(?:;|=|\{\s*\})/g;
      $names{$1} = 1 while $code =~ /<\s*std::j?thread\s*>\s+(\w+)\s*(?:;|=|\{)/g;
    }
    close $in;
  }
  my $named = join("|", map { quotemeta } sort keys %names);
  for my $file (sort keys %files) {
    my @code = @{$files{$file}};
    for my $i (0 .. $#code) {
      my $c = $code[$i][1];
      my $hit = $c =~ /\bstd::j?thread\s*[({]|\bstd::j?thread\s+\w+\s*[({]\s*[\[&]|\bnew\s+std::j?thread\b|<std::j?thread>\s*\(|\bstd::async\s*\(/
        || $c =~ /\bstd::j?thread\s+\w+\s*[({]\s*[\w:]+\s*,/;
      $hit ||= $c =~ /\b(?:$named)\s*[({]\s*[\[&]|\b(?:$named)\s*(?:\.|->)\s*emplace(?:_back)?\s*\(/ if $named;
      print "$file:" . ($i + 1) . ": $code[$i][0]" if $hit;
    }
  }')
if [[ -n "$hits" ]]; then
  printf '%s\n' "$hits"
  echo "::error::a thread of src/ starts with start_thread, background_thread or start_task, not with std::thread or std::async"
  exit 1
fi
