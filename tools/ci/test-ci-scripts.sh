#!/usr/bin/env bash
# Tries the checks of tools/ci/ on throwaway repositories: each must refuse the defect it guards against, for
# its reason, and let the healthy case through. A check that never fails guards nothing.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail=0
expect() {  # expected-code (0|1) description expected-message command…
  local want=$1 what=$2 message=$3; shift 3
  local got=0 output
  output="$("$@" 2>&1)" || got=1
  if [ "$got" != "$want" ]; then
    echo "FAIL: $what (expected code $want)" >&2; printf '%s\n' "$output" >&2; fail=1
  elif [ "$want" = 1 ] && ! grep -qF -- "$message" <<<"$output"; then
    echo "FAIL: $what: refused, but not for \"$message\"" >&2; printf '%s\n' "$output" >&2; fail=1
  else
    echo "ok: $what"
  fi
}
# A fake repository that receives a copy of the script and a src/ of the wanted shape.
repo() {  # name script content-of-src/x.cpp
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src"
  cp "$here/$2" "$dir/tools/ci/$2"
  printf '%s\n' "$3" > "$dir/src/x.cpp"
  git -C "$dir" init -q
  git -C "$dir" add -A
  echo "$dir/tools/ci/$2"
}

# A missing or empty JUnit report is not a success.
expect 1 "check-skips: report missing" "missing or empty" "$here/check-skips.sh" "$work/nul.xml" core-tsan
: > "$work/vide.xml"
expect 1 "check-skips: empty report" "missing or empty" "$here/check-skips.sh" "$work/vide.xml" core-tsan
{ echo '<testsuite>'; for i in $(seq 1 20); do echo "<testcase name=\"t$i\" status=\"run\"/>"; done; echo '</testsuite>'; } > "$work/ok.xml"
expect 0 "check-skips: complete report" "" "$here/check-skips.sh" "$work/ok.xml" core-tsan
printf '<testsuite><testcase name="a" status="run"/></testsuite>' > "$work/court.xml"
expect 1 "check-skips: truncated report" "fewer than the floor" "$here/check-skips.sh" "$work/court.xml" core-tsan

# generic_string() and two calls on the same line count.
script="$(repo ps check-path-string.sh 'auto a = p.string(); auto b = q.string();')"
expect 1 "check-path-string: two calls on one line count as two" "calls in src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=1/' '$script' && '$script'"
script="$(repo pg check-path-string.sh 'auto a = p.generic_string();')"
expect 1 "check-path-string: generic_string() counts" "calls in src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"
script="$(repo pn check-path-string.sh 'auto a = core::to_utf8(p);')"
expect 0 "check-path-string: to_utf8 passes" "" bash -c "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"

# A month spelled out followed by a year is a date.
script="$(repo cm check-comments.sh '// exporté avant novembre 2026')"
expect 1 "check-comments: \"novembre 2026\" refused" "comment with a name or a date" "$script"
script="$(repo ce check-comments.sh '// exported before November 2026')"
expect 1 "check-comments: \"November 2026\" refused" "comment with a name or a date" "$script"
script="$(repo cd check-comments.sh '// le 12/11/2026')"
expect 1 "check-comments: dd/mm/yyyy refused" "comment with a name or a date" "$script"
script="$(repo cn check-comments.sh '// format example: 2027-02-27')"
expect 0 "check-comments: a format example passes" "" "$script"
# A comment in French is refused; a quoted French string is not.
script="$(repo lf check-comment-language.py 'int x;  // la valeur est lue dans les réglages')"
expect 1 "check-comment-language: a French comment refused" "comments or documents in French" python3 -I "$script"
script="$(repo lq check-comment-language.py '// The log says "la chaîne passe sur Vulkan" when the verdict refuses.')"
expect 0 "check-comment-language: a quoted French string passes" "" python3 -I "$script"
script="$(repo le check-comment-language.py 'auto s = "les réglages dans la liste";  // read from the settings')"
expect 0 "check-comment-language: a French literal outside a comment passes" "" python3 -I "$script"
# A branch that touches src/gpu cites a measurement in a commit message.
pr_repo() {  # name branch-commit-message
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/gpu"
  cp "$here/check-pr-measurement.sh" "$dir/tools/ci/"
  git -C "$dir" init -q -b main
  printf 'int a;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" add -A && git -C "$dir" -c user.name=t -c user.email=t@t commit -q -m base
  git -C "$dir" checkout -q -b essai
  printf 'int b;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" -c user.name=t -c user.email=t@t commit -q -am "$2"
  echo "$dir"
}
dir="$(pr_repo ms "Speed up the kernel")"
expect 1 "check-pr-measurement: src/gpu without a measurement refused" "without a measurement cited" \
  bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-measurement.sh"
dir="$(pr_repo mo "Speed up the kernel: 1.42 → 1.15 ms on the bench")"
expect 0 "check-pr-measurement: a cited measurement passes" "" bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-measurement.sh"
dir="$(pr_repo mt "Move the kernel: bit-identical witness on two clips")"
expect 0 "check-pr-measurement: a cited witness passes" "" bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-measurement.sh"
# The trial registry: a past date fails, a future date passes, a forgotten menu box fails, a document that does
# not name its entry fails, an Essai on by default fails, an unregistered trial setting, gate or bit fails.
trials_repo() {  # name date ExperimentalSettings-field
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/app/play/player" "$dir/src/app/play/settings" "$dir/src/chain/plan" \
    "$dir/src/render" "$dir/src/gpu" "$dir/docs"
  cp "$here/check-trial-options.py" "$dir/tools/ci/"
  printf -- '--trial, experimental.trial_box, interpolation.trial_setting, kTrialBit\n' > "$dir/docs/a.md"
  printf '{"--trial", Trial::Essai, "%s", "docs/a.md"},\n{"experimental.trial_box", Trial::Essai, "%s", "docs/a.md"},\n' \
    "$2" "$2" > "$dir/src/app/play/player/trial_options.h"
  printf '{"kTrialBit", "--trial", "docs/a.md"},\n' >> "$dir/src/app/play/player/trial_options.h"
  printf 'struct ExperimentalSettings {\n  bool %s = true;\n};\n' "$3" > "$dir/src/chain/plan/chain_settings.h"
  printf 'inline constexpr std::uint32_t kTrialBit = 1U << 3U;\n' > "$dir/src/gpu/trials.h"
  printf 'value("interpolation", "trial_setting", A::Live, field(&C::trial_setting)),\n' \
    > "$dir/src/app/play/settings/settings_schema.cpp"
  : > "$dir/src/app/play/settings/settings.h"
  : > "$dir/src/render/grade_params.h"
  echo "$dir/tools/ci/check-trial-options.py"
}
expect 1 "check-trial-options: past date refused" "decision due" \
  python3 -I "$(trials_repo tp 2026-12-01 trial_box)" --today=2026-12-02
expect 0 "check-trial-options: future date accepted" "" \
  python3 -I "$(trials_repo tf 2026-12-31 trial_box)" --today=2026-12-02
expect 1 "check-trial-options: menu box outside the registry refused" "missing from the registry" \
  python3 -I "$(trials_repo tc 2026-12-31 new_trial)" --today=2026-12-02
bench="$(trials_repo tb 2026-12-31 trial_box)"
printf 'const char* v = std::getenv("KIRARI_AB_NEW");  // env: bench\n' > "$work/tb/src/bench.cpp"
expect 1 "check-trial-options: bench variable outside the registry refused" "bench variable missing" \
  python3 -I "$bench" --today=2026-12-02
unnamed="$(trials_repo tn 2026-12-31 trial_box)"
printf 'kTrialBit\n' > "$work/tn/docs/a.md"
expect 1 "check-trial-options: entry its document does not name refused" "not named in docs/a.md" \
  python3 -I "$unnamed" --today=2026-12-02
active="$(trials_repo ta 2026-12-31 trial_box)"
printf '{"KIRARI_AB_ON", Trial::Essai, "2026-12-31", "docs/a.md"},\n' >> "$work/ta/src/app/play/player/trial_options.h"
printf 'KIRARI_AB_ON\n' >> "$work/ta/docs/a.md"
printf 'const char* on = std::getenv("KIRARI_AB_ON");  // env: bench\nconst bool fast = on == nullptr || std::string_view(on) != "0";\n' \
  > "$work/ta/src/bench.cpp"
expect 1 "check-trial-options: Essai on by default refused" "a Secours, not an Essai" \
  python3 -I "$active" --today=2026-12-02
sed -i 's/{"KIRARI_AB_ON", Trial::Essai/{"KIRARI_AB_ON", Trial::Secours/' "$work/ta/src/app/play/player/trial_options.h"
expect 0 "check-trial-options: Secours on by default accepted" "" python3 -I "$active" --today=2026-12-02
setting="$(trials_repo ts 2026-12-31 trial_box)"
printf 'struct C {\n  // Trial, off by default.\n  bool trial_setting = false;\n};\n' >> "$work/ts/src/chain/plan/chain_settings.h"
expect 1 "check-trial-options: setting called a trial outside the registry refused" "interpolation.trial_setting" \
  python3 -I "$setting" --today=2026-12-02
printf '{"interpolation.trial_setting", Trial::Essai, "2026-12-31", "docs/a.md"},\n' \
  >> "$work/ts/src/app/play/player/trial_options.h"
expect 0 "check-trial-options: registered trial setting accepted" "" python3 -I "$setting" --today=2026-12-02
gate="$(trials_repo tg 2026-12-31 trial_box)"
printf 'inline constexpr bool kNewInAuto = false;\n' > "$work/tg/src/chain/plan/auto_config.h"
expect 1 "check-trial-options: compile-time gate outside the registry refused" "kNewInAuto: compile-time gate" \
  python3 -I "$gate" --today=2026-12-02
bit="$(trials_repo tk 2026-12-31 trial_box)"
printf 'inline constexpr std::uint32_t kTrialHidden = 1U << 4U;\n' >> "$work/tk/src/gpu/trials.h"
expect 1 "check-trial-options: trial bit outside the registry refused" "kTrialHidden: trial bit missing" \
  python3 -I "$bit" --today=2026-12-02

# check-raw-threads refuses a constructed std::thread, lets a declared member through.
threads_in() { bash -c 'cd "$(dirname "$1")/../.." && tools/ci/check-raw-threads.sh' _ "$1"; }
script="$(repo tr check-raw-threads.sh 'auto t = std::thread([] {});')"
expect 1 "check-raw-threads: constructed std::thread refused" "not with std::thread" threads_in "$script"
script="$(repo tm check-raw-threads.sh 'std::jthread thread_;  // std::jthread([]{}) en commentaire')"
expect 0 "check-raw-threads: declared member passes" "" threads_in "$script"
script="$(repo tn check-raw-threads.sh 'std::jthread worker([this] { run(); });')"
expect 1 "check-raw-threads: named std::jthread refused" "not with std::thread" threads_in "$script"
script="$(repo tp check-raw-threads.sh 'std::thread t{&Foo::run, this};')"
expect 1 "check-raw-threads: std::thread named with braces refused" "not with std::thread" threads_in "$script"
script="$(repo tq check-raw-threads.sh 'std::jthread start_update_check(const Options& options);')"
expect 0 "check-raw-threads: a function returning a std::jthread passes" "" threads_in "$script"

# check-no-getenv's "env:" markers only exempt the variable they name (the script reads the src/ of the
# current folder).
getenv_in() { bash -c 'cd "$(dirname "$1")/../.." && tools/ci/check-no-getenv.sh' _ "$1"; }
script="$(repo ge check-no-getenv.sh 'const char* h = std::getenv("HOME");  // env: system')"
expect 1 "check-no-getenv: HOME marked system refused" "does not read the environment" getenv_in "$script"
script="$(repo gl check-no-getenv.sh 'const char* p = getenv("PATH");  // env: launcher')"
expect 1 "check-no-getenv: PATH marked launcher refused" "does not read the environment" getenv_in "$script"
script="$(repo gh check-no-getenv.sh 'char** e = environ; const char* v = getenv("A");  // env: inherited')"
expect 1 "check-no-getenv: a value read on an inherited line refused" "does not read the environment" getenv_in "$script"
script="$(repo gx check-no-getenv.sh 'const char* x = std::getenv("XDG_CACHE_HOME");  // env: system')"
expect 0 "check-no-getenv: XDG_CACHE_HOME marked system passes" "" getenv_in "$script"
script="$(repo ga check-no-getenv.sh 'const char* i = std::getenv("APPIMAGE");  // env: launcher')"
expect 0 "check-no-getenv: APPIMAGE marked launcher passes" "" getenv_in "$script"
script="$(repo gb check-no-getenv.sh 'const char* b = std::getenv("KIRARI_AB_TRIAL");  // env: bench')"
expect 0 "check-no-getenv: KIRARI_AB_ marked bench passes" "" getenv_in "$script"
# Hidden tests: a hidden group without registration fails, a registered group without a TEST_CASE too.
hidden_repo() {  # name registered-groups
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/tests/unit/m" "$dir/.github/workflows"
  cp "$here/check-hidden-tests.py" "$dir/tools/ci/"
  printf 'TEST_CASE("a hidden case",\n          "[m][.trial]") {\n}\n' > "$dir/tests/unit/m/a_test.cpp"
  printf 'kirari_add_hardware_tests(kirari_m_tests gpu 60 %s)\n' "$2" > "$dir/tests/unit/m/CMakeLists.txt"
  echo "$dir/tools/ci/check-hidden-tests.py"
}
expect 0 "check-hidden-tests: registered hidden group" "" python3 -I "$(hidden_repo ho trial)"
expect 1 "check-hidden-tests: forgotten hidden group refused" "registered nowhere" python3 -I "$(hidden_repo hn other)"
expect 1 "check-hidden-tests: registered group without a case refused" "has no TEST_CASE" \
  python3 -I "$(hidden_repo hv 'essai disparu')"

exit "$fail"
