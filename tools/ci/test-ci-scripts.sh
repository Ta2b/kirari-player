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
junit() {  # number-of-cases
  echo '<testsuite>'; for i in $(seq 1 "$1"); do echo "<testcase name=\"t$i\" status=\"run\"/>"; done; echo '</testsuite>'
}
floor="$(awk '$1 == "core-tsan" { print $2 }' "$here/tests-floor.txt")"
junit "$floor" > "$work/ok.xml"
expect 0 "check-skips: complete report" "" "$here/check-skips.sh" "$work/ok.xml" core-tsan
junit $((floor + 1)) > "$work/one_more.xml"
expect 0 "check-skips: one case above a small floor" "" "$here/check-skips.sh" "$work/one_more.xml" core-tsan
junit $((floor * 2)) > "$work/grown.xml"
expect 1 "check-skips: a floor far under the count refused" "raise it to" "$here/check-skips.sh" "$work/grown.xml" core-tsan
printf '<testsuite><testcase name="a" status="run"/></testsuite>' > "$work/court.xml"
expect 1 "check-skips: truncated report" "fewer than the floor" "$here/check-skips.sh" "$work/court.xml" core-tsan

# What Windows ships: vcpkg takes the port of ports/ whatever vcpkg.json pins.
mkdir -p "$work/overlay/ports/dav1d"
echo '{"name": "dav1d", "version": "1.5.4"}' > "$work/overlay/ports/dav1d/vcpkg.json"
shipped() {  # port expected-version
  python3 -I - "$here" "$work/overlay" "$1" "$2" <<'PY'
import pathlib, sys
sys.path.insert(0, sys.argv[1])
import deps_lag
deps_lag.ROOT = pathlib.Path(sys.argv[2])
pins = {"overrides": [{"name": "dav1d", "version": "9.9"}, {"name": "sdl3", "version": "3.4"}]}
found = deps_lag.shipped_version(pins, sys.argv[3], "no-commit")
sys.exit(0 if found == sys.argv[4] else f"shipped_version: {sys.argv[3]} {found}")
PY
}
expect 0 "deps_lag: a port of ports/ is the one shipped" "" shipped dav1d 1.5.4
expect 0 "deps_lag: without one, the pinned version" "" shipped sdl3 3.4

# OSV files a fix under Debian's version ("1.4.0-1"), which sorts after the bare "1.4.0".
asked() {  # port version expected-version
  python3 -I - "$here" "$@" <<'PY'
import sys
sys.path.insert(0, sys.argv[1])
import deps_vulns
found = deps_vulns.version_query(sys.argv[2], sys.argv[3])
sys.exit(0 if found["version"] == sys.argv[4] else f"version_query: {found}")
PY
}
expect 0 "deps_vulns: the release that brings a fix is asked as Debian's" "" asked dav1d 1.4.0 1.4.0-1

# generic_string() and two calls on the same line count.
script="$(repo ps check-path-string.sh 'auto a = p.string(); auto b = q.string();')"
expect 1 "check-path-string: two calls on one line count as two" "calls in src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=1/' '$script' && '$script'"
script="$(repo pg check-path-string.sh 'auto a = p.generic_string();')"
expect 1 "check-path-string: generic_string() counts" "calls in src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"
script="$(repo pa check-path-string.sh 'auto a = p->string();')"
expect 1 "check-path-string: ->string() counts" "calls in src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"
script="$(repo pn check-path-string.sh 'auto a = core::to_utf8(p);')"
expect 0 "check-path-string: to_utf8 passes" "" bash -c "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"
script="$(repo pl check-path-string.sh 'auto a = core::to_utf8(p);')"
expect 1 "check-path-string: a ceiling above the count refused" "lower kMax to 0" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=1/' '$script' && '$script'"

# A month spelled out followed by a year is a date.
script="$(repo cm check-comments.sh '// exporté avant novembre 2026')"
expect 1 "check-comments: \"novembre 2026\" refused" "comment with a name or a date" "$script"
script="$(repo ce check-comments.sh '// exported before November 2026')"
expect 1 "check-comments: \"November 2026\" refused" "comment with a name or a date" "$script"
script="$(repo cd check-comments.sh '// le 12/11/2026')"
expect 1 "check-comments: dd/mm/yyyy refused" "comment with a name or a date" "$script"
script="$(repo cn check-comments.sh '// format example: "2027-02-27"')"
expect 0 "check-comments: a quoted format example passes" "" "$script"
script="$(repo ci check-comments.sh '// changed on 2026-12-03 for the bench')"
expect 1 "check-comments: an ISO date refused" "comment with a name or a date" "$script"
script="$(repo cy check-comments.sh '// since 2026-12')"
expect 1 "check-comments: an ISO month refused" "comment with a name or a date" "$script"
script="$(repo ca check-comments.sh '// added by someone in Dec 2026')"
expect 1 "check-comments: an abbreviated month refused" "comment with a name or a date" "$script"
script="$(repo cr check-comments.sh '// a 16/10 ratio, 1920x1080, version 2026')"
expect 0 "check-comments: a ratio and a bare year pass" "" "$script"
# A comment in French is refused; a quoted French string is not.
script="$(repo lf check-comment-language.py 'int x;  // la valeur est lue dans les réglages')"
expect 1 "check-comment-language: a French comment refused" "comments or documents in French" python3 -I "$script"
script="$(repo lq check-comment-language.py '// The log says "la chaîne passe sur Vulkan" when the verdict refuses.')"
expect 0 "check-comment-language: a quoted French string passes" "" python3 -I "$script"
script="$(repo le check-comment-language.py 'auto s = "les réglages dans la liste";  // read from the settings')"
expect 0 "check-comment-language: a French literal outside a comment passes" "" python3 -I "$script"
# A branch that touches src/gpu cites a measurement in a commit message.
pr_repo() {  # name branch-commit-subject [branch-commit-body]
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/gpu"
  cp "$here/check-pr-measurement.sh" "$dir/tools/ci/"
  git -C "$dir" init -q -b main
  printf 'int a;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" add -A && git -C "$dir" -c user.name=t -c user.email=t@t commit -q -m base
  git -C "$dir" checkout -q -b essai
  printf 'int b;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" -c user.name=t -c user.email=t@t commit -q -am "$2" ${3:+-m "$3"}
  echo "$dir"
}
dir="$(pr_repo ms "Speed up the kernel")"
expect 1 "check-pr-measurement: src/gpu without a measurement refused" "without a measurement cited" \
  bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-measurement.sh"
n=0
measured() { bash -c "cd '$1' && KIRARI_BASE_REF=main tools/ci/check-pr-measurement.sh"; }
expect 1 "check-pr-measurement: refused from a subfolder too" "without a measurement cited" \
  bash -c "cd '$dir/tools' && KIRARI_BASE_REF=main ci/check-pr-measurement.sh"
# A keyword alone is no measurement: "parity", "bench", "3 users" or "100%" said to admit nothing was run.
for refused in "Do not measure, 3 users" "Rewrite warp kernel for 3 users, parity not run yet" \
  "Do not run parity yet, 100% unmeasured" "Speed up the kernel: 1.42 → 1.15 ms on the bench" \
  "Measurement: not applicable" "Parity: pass 0 cases on RTX 4070 Ti" "Parity: not run" \
  "Witness: bit-identical on two clips" "Measurement: pr_bench 1.42 ms -> 1.15 ms"; do
  n=$((n + 1))
  dir="$(pr_repo "mk$n" "Kernel change" "$refused")"
  expect 1 "check-pr-measurement: \"$refused\" refused" "without a measurement cited" measured "$dir"
done
dir="$(pr_repo mo "Speed up the kernel" "Measurement: tools/bench/pr_bench.sh 1.42 ms -> 1.15 ms on RTX 4070 Ti")"
expect 0 "check-pr-measurement: a structured measurement passes" "" measured "$dir"
dir="$(pr_repo mp "Fix the tail" "Parity: pass 12 cases on RTX 4070 Ti (ctest -L parity)")"
expect 0 "check-pr-measurement: a structured parity passes" "" measured "$dir"
dir="$(pr_repo mt "Move the kernel" "Witness: $(printf 'a%.0s' {1..64}) on two clips")"
expect 0 "check-pr-measurement: a structured witness passes" "" measured "$dir"
# The trial registry: a past date fails, a future date passes, a forgotten menu box fails, a document that does
# not name its entry fails, a Candidate on by default fails, an unregistered trial setting, gate or bit fails, a
# path reserved to the reference card without its dated line fails, an unmeasured line without a recipe fails.
trials_repo() {  # name date ExperimentalSettings-field
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/app/play/player" "$dir/src/app/play/settings" "$dir/src/chain/plan" \
    "$dir/src/render" "$dir/src/gpu" "$dir/docs"
  cp "$here/check-trial-options.py" "$dir/tools/ci/"
  printf -- '--trial, experimental.trial_box, interpolation.trial_setting, kTrialBit\n' > "$dir/docs/a.md"
  printf '{"--trial", Trial::Candidate, "%s", "docs/a.md"},\n{"experimental.trial_box", Trial::Candidate, "%s", "docs/a.md"},\n' \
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
printf '{"KIRARI_AB_NEW", Trial::Candidate, "2026-12-31", "docs/a.md"},\n' >> "$work/tb/src/app/play/player/trial_options.h"
printf 'KIRARI_AB_NEW\n' >> "$work/tb/docs/a.md"
expect 0 "check-trial-options: registered bench variable accepted" "" python3 -I "$bench" --today=2026-12-02
mv "$work/tb/src/bench.cpp" "$work/tb/src/app/play/player/bench_env.cpp"
expect 1 "check-trial-options: bench variable only the report reads refused" "KIRARI_AB_NEW: in the registry but" \
  python3 -I "$bench" --today=2026-12-02
unnamed="$(trials_repo tn 2026-12-31 trial_box)"
printf 'kTrialBit\n' > "$work/tn/docs/a.md"
expect 1 "check-trial-options: entry its document does not name refused" "not named in docs/a.md" \
  python3 -I "$unnamed" --today=2026-12-02
active="$(trials_repo ta 2026-12-31 trial_box)"
printf '{"KIRARI_AB_ON", Trial::Candidate, "2026-12-31", "docs/a.md"},\n' >> "$work/ta/src/app/play/player/trial_options.h"
printf 'KIRARI_AB_ON\n' >> "$work/ta/docs/a.md"
printf 'const char* on = std::getenv("KIRARI_AB_ON");  // env: bench\nconst bool fast = on == nullptr || std::string_view(on) != "0";\n' \
  > "$work/ta/src/bench.cpp"
expect 1 "check-trial-options: Candidate on by default refused" "a Fallback, not a Candidate" \
  python3 -I "$active" --today=2026-12-02
sed -i 's/{"KIRARI_AB_ON", Trial::Candidate/{"KIRARI_AB_ON", Trial::Fallback/' "$work/ta/src/app/play/player/trial_options.h"
expect 0 "check-trial-options: Fallback on by default accepted" "" python3 -I "$active" --today=2026-12-02
setting="$(trials_repo ts 2026-12-31 trial_box)"
printf 'struct C {\n  // Trial, off by default.\n  bool trial_setting = false;\n};\n' >> "$work/ts/src/chain/plan/chain_settings.h"
expect 1 "check-trial-options: setting called a trial outside the registry refused" "interpolation.trial_setting" \
  python3 -I "$setting" --today=2026-12-02
printf '{"interpolation.trial_setting", Trial::Candidate, "2026-12-31", "docs/a.md"},\n' \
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
printf 'inline constexpr std::uint32_t kHiddenBit = 1U << 5U;\n' > "$work/tk/src/gpu/trials.h"
printf 'inline constexpr std::uint32_t kTrialBit = 1U << 3U;\n' >> "$work/tk/src/gpu/trials.h"
expect 1 "check-trial-options: bit without the Trial prefix outside the registry refused" \
  "kHiddenBit: trial bit missing" python3 -I "$bit" --today=2026-12-02
card="$(trials_repo tr 2026-12-31 trial_box)"
printf 'inline constexpr std::uint32_t kTrialCard = 1U << 4U;\n' >> "$work/tr/src/gpu/trials.h"
printf '{"kTrialCard", "reference card", "docs/a.md"},\n' >> "$work/tr/src/app/play/player/trial_options.h"
printf 'kTrialCard\n' >> "$work/tr/docs/a.md"
expect 1 "check-trial-options: reference card bit without a dated line refused" "governed by reference card" \
  python3 -I "$card" --today=2026-12-02
# A path reserved to the reference card names its line of kTrialReservedPaths, which has a date like any trial.
reserved="$(trials_repo tv 2026-12-31 trial_box)"
mkdir -p "$work/tv/src/gpu/nvidia"
printf 'const bool fast = tuned_card(properties);\n' > "$work/tv/src/gpu/nvidia/x.cu"
expect 1 "check-trial-options: reserved path without a marker refused" "without a \"reserved path: name\" marker" \
  python3 -I "$reserved" --today=2026-12-02
printf '// reserved path: fast_path\nconst bool fast = tuned_card(properties);\n' > "$work/tv/src/gpu/nvidia/x.cu"
expect 1 "check-trial-options: reserved path outside the registry refused" "reserved path fast_path is not in" \
  python3 -I "$reserved" --today=2026-12-02
printf 'inline constexpr TrialOption kTrialReservedPaths[]{\n    {"fast_path", Trial::Fallback, "2026-12-31", "docs/a.md"},\n};\n' \
  >> "$work/tv/src/app/play/player/trial_options.h"
printf 'fast_path\n' >> "$work/tv/docs/a.md"
expect 0 "check-trial-options: reserved path in the registry accepted" "" python3 -I "$reserved" --today=2026-12-02
# A dated line its document calls unmeasured carries its recipe.
unmeasured="$(trials_repo tu 2026-12-31 trial_box)"
printf -- '- `--trial` (trial): no figure was recorded.\n' >> "$work/tu/docs/a.md"
expect 1 "check-trial-options: unmeasured entry without a recipe refused" "--trial: docs/a.md says it is not measured" \
  python3 -I "$unmeasured" --today=2026-12-02
sed -i '1i // Measure: bench.sh with and without it.' "$work/tu/src/app/play/player/trial_options.h"
expect 0 "check-trial-options: unmeasured entry with its recipe accepted" "" python3 -I "$unmeasured" --today=2026-12-02

# check-raw-threads refuses a constructed std::thread, lets a declared member through.
threads_in() { bash -c 'cd "$(dirname "$1")" && "$1"' _ "$1"; }  # from a subfolder: the whole src/ all the same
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
script="$(repo ti check-raw-threads.sh 'struct A { A(); std::jthread t_; };
A::A() : t_([this] { run(); }) {}')"
expect 1 "check-raw-threads: construction in a member initializer refused" "not with std::thread" threads_in "$script"
script="$(repo to check-raw-threads.sh 'std::optional<std::jthread> worker_;
void f() { worker_.emplace([] {}); }')"
expect 1 "check-raw-threads: optional<std::jthread>::emplace refused" "not with std::thread" threads_in "$script"
script="$(repo tv check-raw-threads.sh 'std::vector<std::thread> pool;
void f() { pool.emplace_back(&run, 1); }')"
expect 1 "check-raw-threads: vector<std::thread>::emplace_back refused" "not with std::thread" threads_in "$script"
script="$(repo tw check-raw-threads.sh 'std::jthread t(run, 1);')"
expect 1 "check-raw-threads: std::jthread t(function, argument) refused" "not with std::thread" threads_in "$script"
script="$(repo tb check-raw-threads.sh 'struct A { A(); std::jthread t_; };
A::A() : t_(background_thread("a", [this](const std::stop_token& s) { run(s); })) {}')"
expect 0 "check-raw-threads: a member initialised by background_thread passes" "" threads_in "$script"
script="$(repo ta check-raw-threads.sh 'auto f = std::async(std::launch::async, [] {});')"
expect 1 "check-raw-threads: std::async refused" "not with std::thread or std::async" threads_in "$script"

# check-no-atoi, from a subfolder too.
script="$(repo at check-no-atoi.sh 'int n = atoi(text);')"
expect 1 "check-no-atoi: atoi refused from a subfolder" "a number is read with from_chars" \
  bash -c 'cd "$(dirname "$1")" && "$1"' _ "$script"

# check-no-getenv's "env:" markers only exempt the variable they name (the script reads the src/ of the
# current folder).
getenv_in() { bash -c 'cd "$(dirname "$1")" && "$1"' _ "$1"; }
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
script="$(hidden_repo hd "")"
printf 'catch_discover_tests(kirari_m_tests TEST_SPEC "[trial]" TEST_PREFIX "t: ")\n' >> "$(dirname "$script")/../../tests/unit/m/CMakeLists.txt"
expect 0 "check-hidden-tests: hidden group discovered one test per case" "" python3 -I "$script"
# "[.][group]" hides the case as "[.group]" does; a workflow command continued on the next line runs it too.
script="$(hidden_repo hz trial)"
printf 'TEST_CASE("forgotten", "[.][m][forgotten]") {\n}\n' >> "$(dirname "$script")/../../tests/unit/m/a_test.cpp"
expect 1 "check-hidden-tests: a case hidden by a lone [.] without registration refused" "hidden by [.]" python3 -I "$script"
printf 'run: build/tests/unit/m/kirari_m_tests \\\n  "[forgotten]"\n' > "$(dirname "$script")/../../.github/workflows/w.yml"
expect 0 "check-hidden-tests: a workflow command continued on the next line runs it" "" python3 -I "$script"

# The fuzz campaign bounds an input like the corpus replay (tests/fuzz/replay_main.cpp): without -timeout,
# libFuzzer only refuses one that takes 20 minutes.
mkdir -p "$work/fuzz/tests/fuzz"
printf '#!/bin/sh\ncase " $* " in *" -timeout=%s "*) exit 0 ;; esac\necho "no bound: $*"\nexit 1\n' \
  "$(sed -n 's/^constexpr unsigned kMaxSeconds = \([0-9]*\);$/\1/p' "$here/../../tests/fuzz/replay_main.cpp")" \
  > "$work/fuzz/target.sh"
chmod +x "$work/fuzz/target.sh"
for target in $(python3 -I "$here/fuzz-targets.py"); do ln -s "$work/fuzz/target.sh" "$work/fuzz/tests/fuzz/kirari_fuzz_$target"; done
expect 0 "run-fuzz-targets: an input is bounded like in the corpus replay" "" \
  "$here/run-fuzz-targets.sh" "$work/fuzz" "$work/fuzz-work" -runs=1

# The hardware tests and the parity are counted down to their Catch2 cases: a lost [parity] tag is refused.
hardware_build() {  # name parity-cases-of-backend_cuda
  local dir="$work/$1"
  mkdir -p "$dir/tests/unit/backend_cuda" "$dir/tests/unit/backend_span_fp16_kernels"
  {
    for t in $(seq 1 6); do echo "add_test(hw$t true)"; echo "set_tests_properties(hw$t PROPERTIES LABELS nvidia)"; done
    for t in nodes span; do echo "add_test(p$t true)"; echo "set_tests_properties(p$t PROPERTIES LABELS \"nvidia;parity\")"; done
  } > "$dir/CTestTestfile.cmake"
  printf '#!/bin/sh\nseq 1 %s\n' "$2" > "$dir/tests/unit/backend_cuda/kirari_backend_cuda_tests"
  printf '#!/bin/sh\nseq 1 %s\n' "$span_floor" > "$dir/tests/unit/backend_span_fp16_kernels/kirari_span_native_kernel_tests"
  chmod +x "$dir"/tests/unit/*/kirari_*
  echo "$dir"
}
if command -v ctest >/dev/null; then
  parity_floor="$(sed -n 's|^backend_cuda/kirari_backend_cuda_tests ||p' "$here/check-hardware-tests.sh")"
  span_floor="$(sed -n 's|^backend_span_fp16_kernels/kirari_span_native_kernel_tests ||p' "$here/check-hardware-tests.sh")"
  expect 0 "check-hardware-tests: parity cases at their floor pass" "" \
    "$here/check-hardware-tests.sh" --cases "$(hardware_build hw "$parity_floor")"
  expect 1 "check-hardware-tests: a lost [parity] case refused" "[parity] case(s), at least" \
    "$here/check-hardware-tests.sh" --cases "$(hardware_build hl $((parity_floor - 1)))"
  expect 1 "check-hardware-tests: a parity floor far under the count refused" "raise it to $((parity_floor * 5 / 4))" \
    "$here/check-hardware-tests.sh" --cases "$(hardware_build hg $((parity_floor * 5 / 4)))"
fi

# check-tests-floor: floors left behind the cases of the sources, before a whole CI run says it.
floor_repo() {  # name floor cases-of-the-player: as many cases, one of core among them, one of a session
  local dir="$work/$1" i
  mkdir -p "$dir/tools/ci" "$dir/tests/unit/app" "$dir/tests/unit/core" "$dir/tests/unit/backend_cuda" \
           "$dir/tests/fuzz/corpus/srt"
  cp "$here/check-tests-floor.py" "$dir/tools/ci/"
  cp "$here/../../CMakePresets.json" "$dir/"
  for job in lavapipe asan-ubsan tsan arch-player linux-release; do echo "$job $2"; done > "$dir/tools/ci/tests-floor.txt"
  for job in core-gcc-13 core-clang-20 core-asan-ubsan arch tsan-pr asan-fuzz; do echo "$job 1"; done >> "$dir/tools/ci/tests-floor.txt"
  echo 'TEST_CASE("alone", "[core]") {}' > "$dir/tests/unit/core/a_test.cpp"
  echo 'TEST_CASE("session: one", "[app]") {}' > "$dir/tests/unit/app/a_test.cpp"
  for ((i = 2; i < $3; ++i)); do echo "TEST_CASE(\"case $i\", \"[app]\") {}"; done >> "$dir/tests/unit/app/a_test.cpp"
  echo 'TEST_CASE("on a card", "[cuda]") {}' > "$dir/tests/unit/backend_cuda/a_test.cpp"
  echo "$dir/tools/ci/check-tests-floor.py"
}
expect 0 "check-tests-floor: a floor at 95 % of the sources passes" "" python3 -I "$(floor_repo fl1 95 100)"
expect 1 "check-tests-floor: a floor left behind refused" "lavapipe: floor 89 for 100 cases" python3 -I "$(floor_repo fl2 89 100)"
expect 1 "check-tests-floor: a floor above the cases refused" "floor 101 for 100 cases" python3 -I "$(floor_repo fl3 101 100)"

# check-parity-tags: a CUDA case that compares a kernel with its reference carries [parity].
parity_repo() {  # name test-file-content
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/tests/unit/backend_cuda" "$dir/tests/unit/backend_span_fp16_kernels"
  cp "$here/check-parity-tags.py" "$dir/tools/ci/"
  printf '%s\n' "$2" > "$dir/tests/unit/backend_cuda/a_test.cpp"
  echo "$dir"
}
dir="$(parity_repo pt1 'TEST_CASE("CUDA backend: NV12 ingestion against the reference", "[backend_cuda][cuda]") {}')"
expect 1 "check-parity-tags: a comparison without [parity] refused" "without [parity]" \
  python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"
dir="$(parity_repo pt2 'TEST_CASE("CUDA backend: the ring write follows the spec "
          "to the bit", "[backend_cuda][cuda][parity]") {}')"
expect 0 "check-parity-tags: a comparison tagged [parity] passes" "" python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"
dir="$(parity_repo pt3 'TEST_CASE("CUDA backend: ABI and named refusals", "[backend_cuda][cuda]") {}')"
expect 0 "check-parity-tags: a case that compares nothing passes" "" python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"
# A name that says nothing: the body, or a helper it calls, computes the reference.
dir="$(parity_repo pt4 'TEST_CASE("CUDA backend: the 4:4:4 keeps its chroma", "[backend_cuda][cuda]") {
  const auto expected = kernels::ref::yuv_to_rgb(image);
}')"
expect 1 "check-parity-tags: a body that computes a reference without [parity] refused" "without [parity]" \
  python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"
dir="$(parity_repo pt5 'using namespace kirari;
std::vector<float> wanted(const Image& image) {
  return lower::run(image);
}

TEST_CASE("CUDA backend: native ArtCNN renders its frame", "[backend_cuda][cuda]") {
  CHECK(got == wanted(image));
}')"
expect 1 "check-parity-tags: a helper that computes the reference without [parity] refused" "without [parity]" \
  python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"
dir="$(parity_repo pt6 'TEST_CASE("CUDA backend: a refused target", "[backend_cuda][cuda]") {
  upload(kernels::ref::float_to_half(0.5F));  // not kernels::ref::yuv_to_rgb(image)
}')"
expect 0 "check-parity-tags: an input converted to FP16 is not a comparison" "" \
  python3 -I "$dir/tools/ci/check-parity-tags.py" "$dir"

# A checkout that keeps the token on disk is refused, unless the step says why.
pinned_repo() {  # name checkout-step-lines
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/.github/workflows"
  cp "$here/check-pinned-actions.sh" "$dir/tools/ci/"
  printf 'jobs:\n  a:\n    steps:\n%s\n      - run: true\n' "$2" > "$dir/.github/workflows/w.yml"
  echo "$dir/tools/ci/check-pinned-actions.sh"
}
sha="$(printf 'a%.0s' {1..40})"
expect 1 "check-pinned-actions: a checkout keeping the token refused" "keeps the token on disk" \
  bash "$(pinned_repo pa "      - uses: actions/checkout@$sha")"
expect 0 "check-pinned-actions: persist-credentials: false passes" "" \
  bash "$(pinned_repo pb "      - uses: actions/checkout@$sha
        with:
          persist-credentials: false")"
expect 0 "check-pinned-actions: a stated reason passes" "" \
  bash "$(pinned_repo pc "      - uses: actions/checkout@$sha
        # Keeps the token: the job pushes a branch.")"
expect 1 "check-pinned-actions: an action pinned by tag refused" "actions not pinned by SHA" \
  bash "$(pinned_repo pd "      - uses: actions/checkout@v7
        with:
          persist-credentials: false")"

# --- One refusal per remaining check (a check that never fails guards nothing) ---
# Runs a check from the root of its throwaway repository, as rules.yml does.
at_root() { bash -c 'cd "$(dirname "$1")/../.." && "$1"' _ "$1"; }
script="$(repo na check-no-atoi.sh 'int n = std::atoi(text);')"
expect 1 "check-no-atoi: atoi refused" "atoi, atof and sscanf are forbidden" at_root "$script"
script="$(repo nb check-no-atoi.sh 'auto [end, ec] = std::from_chars(a, b, n);  // not atoi(')"
expect 0 "check-no-atoi: from_chars passes" "" at_root "$script"
script="$(repo nc check-no-atoi.sh 'const int n = _wtoi(argument);')"
expect 1 "check-no-atoi: the Microsoft wide variant refused" "atoi, atof and sscanf are forbidden" at_root "$script"
script="$(repo ua check-utilities.sh 'template <class... T> struct Overloaded : T... {};')"
expect 1 "check-utilities: a local Overloaded refused" "local copy of a shared utility" at_root "$script"
script="$(repo lp check-log-paths.sh "$(for i in 1 2 3 4 5 6; do echo "log->info(\"{}\", core::to_utf8(path$i));"; done)")"
expect 1 "check-log-paths: one full path too many refused" "calls write a full path" at_root "$script"
# check-version: the version of project() everywhere.
version_repo() {  # name vcpkg-version
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci"
  cp "$here/check-version.sh" "$dir/tools/ci/"
  printf 'project(kirari\n  VERSION 1.2.3\n  LANGUAGES CXX)\n' > "$dir/CMakeLists.txt"
  printf '{\n  "version-semver": "%s"\n}\n' "$2" > "$dir/vcpkg.json"
  echo '![v](https://img.shields.io/badge/version-1.2.3-blue)' > "$dir/README.md"
  echo '| 1.2.3 | notes |' > "$dir/CHANGELOG.md"
  echo "$dir/tools/ci/check-version.sh"
}
expect 0 "check-version: one version everywhere passes" "" "$(version_repo va 1.2.3)"
expect 1 "check-version: vcpkg.json behind refused" "vcpkg.json \"1.2.2\"" "$(version_repo vb 1.2.2)"
expect 1 "check-version: a tag of another version refused" "does not state the version" "$(version_repo vc 1.2.3)" v1.2.4
# check-pubkey: three copies of the update key.
pubkey_repo() {  # name key-of-verify-download.sh
  local dir="$work/$1" key
  key="$(printf 'a%.0s' {1..64})"
  mkdir -p "$dir/tools/ci" "$dir/src/app" "$dir/tools/release" "$dir/docs"
  cp "$here/check-pubkey.sh" "$dir/tools/ci/"
  echo "set(KIRARI_UPDATE_PUBKEY \"$key\" CACHE STRING \"\")" > "$dir/src/app/CMakeLists.txt"
  echo "pub=\${KIRARI_UPDATE_PUBKEY:-$2}" > "$dir/tools/release/verify-download.sh"
  echo "key: $key" > "$dir/docs/verifying-releases.md"
  echo "$dir/tools/ci/check-pubkey.sh"
}
expect 0 "check-pubkey: three copies agree" "" "$(pubkey_repo ka "$(printf 'a%.0s' {1..64})")"
expect 1 "check-pubkey: a drifted copy refused" "instead of the player's" "$(pubkey_repo kb "$(printf 'b%.0s' {1..64})")"
# check-ci-image: ci.yml names the image of its inputs.
image_repo() {  # name tag-in-ci.yml (empty: the right one)
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci/image" "$dir/tools/ci/requirements" "$dir/tools/release" "$dir/.github/workflows"
  cp "$here/check-ci-image.sh" "$dir/tools/ci/"
  cp "$here/image/tag.sh" "$dir/tools/ci/image/"
  echo 'FROM ubuntu' > "$dir/tools/ci/image/Dockerfile"
  : > "$dir/tools/release/versions.env"; : > "$dir/tools/ci/requirements/meson.txt"; : > "$dir/tools/ci/requirements/cmake.txt"
  local tag="${2:-$("$dir/tools/ci/image/tag.sh")}"
  echo "image: ghcr.io/ta2b/kirari-ci:$tag" > "$dir/.github/workflows/ci.yml"
  : > "$dir/.github/workflows/rules.yml"
  echo "$dir/tools/ci/check-ci-image.sh"
}
expect 0 "check-ci-image: the inputs' tag passes" "" "$(image_repo ia)"
expect 1 "check-ci-image: an old tag refused" "ci.yml must name" "$(image_repo ib 000000000000)"
# check-module-graph: an include of an undeclared module.
graph_repo() {  # name DEPS-of-b
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/a" "$dir/src/b"
  cp "$here/check-module-graph.py" "$dir/tools/ci/"
  echo 'kirari_add_module(a SOURCES a.cpp)' > "$dir/src/a/CMakeLists.txt"
  printf '#pragma once\nint a();\n' > "$dir/src/a/a.h"
  echo 'int a() { return 1; }' > "$dir/src/a/a.cpp"
  echo "kirari_add_module(b SOURCES b.cpp $2)" > "$dir/src/b/CMakeLists.txt"
  printf '#include "a/a.h"\nint b() { return a(); }\n' > "$dir/src/b/b.cpp"
  echo "$dir/tools/ci/check-module-graph.py"
}
expect 0 "check-module-graph: a declared dependency passes" "" python3 -I "$(graph_repo ga 'DEPS kirari::a')"
expect 1 "check-module-graph: an undeclared include refused" "kirari::a not declared" python3 -I "$(graph_repo gb '')"
# A backend loaded at run time (add_library MODULE, with a static kirari_backend_* library) is a module too.
backend_repo() {  # name link-of-the-backend
  local dir
  dir="$(dirname "$(dirname "$(dirname "$(graph_repo "$1" 'DEPS kirari::a')")")")"
  mkdir -p "$dir/src/be/k"
  printf 'add_library(kirari_backend_k STATIC k/k.cu)\nadd_library(kirari_backend_x MODULE x.cpp)\n' > "$dir/src/be/CMakeLists.txt"
  echo "target_link_libraries(kirari_backend_x PRIVATE kirari_backend_k $2)" >> "$dir/src/be/CMakeLists.txt"
  echo 'int x() { return 0; }' > "$dir/src/be/x.cpp"
  printf '#include "a/a.h"\nint k() { return a(); }\n' > "$dir/src/be/k/k.cu"
  echo "$dir/tools/ci/check-module-graph.py"
}
expect 0 "check-module-graph: a backend's static kernels include what the backend links" "" \
  python3 -I "$(backend_repo gc kirari::a)"
expect 1 "check-module-graph: a backend's static kernels include an unlinked module" "src/be/k/k.cu includes a/a.h" \
  python3 -I "$(backend_repo gd '')"
# check-fuzz-targets: a target of CMakeLists.txt not declared for the campaign.
fuzz_repo() {  # name targets-of-CMakeLists.txt
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/tests/fuzz/corpus/a"
  cp "$here/check-fuzz-targets.sh" "$here/fuzz-targets.py" "$dir/tools/ci/"
  echo "set(kirari_fuzz_targets $2)" > "$dir/tests/fuzz/CMakeLists.txt"
  echo 'int a(const std::uint8_t* data, std::size_t size);' > "$dir/tests/fuzz/fuzz_targets.h"
  echo "$dir/tools/ci/check-fuzz-targets.sh"
}
expect 0 "check-fuzz-targets: declared targets pass" "" "$(fuzz_repo fa a)"
expect 1 "check-fuzz-targets: a target outside the campaign refused" "they must be the same" "$(fuzz_repo fb 'a b')"
# check-deps-versions: libplacebo's port at another commit than the Linux prefix.
deps_repo() {  # name commit-of-the-libplacebo-port
  local dir="$work/$1" one two
  one="$(printf '1%.0s' {1..40})"; two="$(printf '2%.0s' {1..40})"
  mkdir -p "$dir/tools/ci" "$dir/tools/deps" "$dir/ports/libplacebo" "$dir/ports/libass"
  cp "$here/check-deps-versions.sh" "$dir/tools/ci/"
  printf '  "libplacebo https://example.invalid/p v1 %s"\n  "libass https://example.invalid/a v2 %s"\n' "$one" "$two" \
    > "$dir/tools/deps/linux-from-source.sh"
  : > "$dir/tools/deps/macos-from-source.sh"
  echo "REF $2" > "$dir/ports/libplacebo/portfile.cmake"
  echo "REF $two" > "$dir/ports/libass/portfile.cmake"
  echo '{"overrides": []}' > "$dir/vcpkg.json"
  echo "$dir/tools/ci/check-deps-versions.sh"
}
expect 1 "check-deps-versions: a port behind the Linux prefix refused" "is not at commit" \
  "$(deps_repo da "$(printf '3%.0s' {1..40})")"
# NVIDIA's headers: another SDK on Windows than in the Linux prefix asks for another driver.
nvenc_repo() {  # name ffnvcodec-of-vcpkg.json [file sed]
  local dir="$work/$1" root="$here/../.."
  mkdir -p "$dir/tools/ci" "$dir/tools/release"
  cp -r "$root/ports" "$root/cmake" "$root/vcpkg.json" "$dir/"
  cp -r "$root/tools/deps" "$dir/tools/"
  cp -r "$here/requirements" "$here/check-deps-versions.sh" "$dir/tools/ci/"
  cp "$root/tools/release/versions.env" "$dir/tools/release/"
  sed -i '/"ffnvcodec"/{n;s/"version": "[^"]*"/"version": "'"$2"'"/}' "$dir/vcpkg.json"
  [[ -z "${3:-}" ]] || sed -i -E "$4" "$dir/$3"
  echo "$dir/tools/ci/check-deps-versions.sh"
}
sdk="$(sed -n 's/^  "nv-codec-headers [^ ]* n\([0-9]*\.[0-9]*\.[0-9]*\)\..*/\1/p' "$here/../deps/linux-from-source.sh")"
expect 0 "check-deps-versions: another revision of the same NVIDIA headers passes" "" "$(nvenc_repo na "$sdk.9")"
expect 1 "check-deps-versions: another NVIDIA SDK on Windows refused" "ffnvcodec: vcpkg.json overrides = 99.1.0.0" \
  "$(nvenc_repo nb 99.1.0.0)"
# The minimums asked at configure time: 3.4.2 is not one of 3.4.20, and libass has its own.
expect 1 "check-deps-versions: a minimum cut inside a number refused" "SDL3: cmake/Dependencies.cmake requires" \
  "$(nvenc_repo nc "$sdk.9" tools/deps/linux-from-source.sh 's/^(  "sdl3 [^ ]* [^ ]*)/\10/')"
expect 1 "check-deps-versions: libass without its minimum refused" "libass: cmake/Dependencies.cmake does not" \
  "$(nvenc_repo nd "$sdk.9" cmake/Dependencies.cmake 's/ libass>=[0-9.]*\)/ libass)/')"
# prune-caches: one kind per Windows cache across the weekly versions of the runner image.
expect 0 "prune-caches: the runner image version is not a kind of its own" "" python3 -I -c '
import importlib.util, sys
spec = importlib.util.spec_from_file_location("prune", sys.argv[1])
prune = importlib.util.module_from_spec(spec); spec.loader.exec_module(prune)
h = "a" * 64
assert prune.kind(f"vcpkg-windows-x64-win25-20251215.1.0-{h}") == prune.kind(f"vcpkg-windows-x64-win25-20251222.2.0-{h}") == "vcpkg-windows-x64-win25"
assert prune.kind("sccache-windows-ci-win25-20251215.1.0-" + "b" * 40) == "sccache-windows-ci-win25"
assert prune.kind("ccache-linux-" + "c" * 40) == "ccache-linux"
' "$here/prune-caches.py"
# check-shadow: a constant of the file hidden by a local of a test, which g++ lets through and MSVC refuses. The
# choice of the files, shared with clang-tidy-src.sh, is tried on the same repository.
if ! command -v clang-tidy-20 >/dev/null; then
  echo "FAIL: check-shadow not tried: clang-tidy-20 missing" >&2
  fail=1
else
  dir="$work/sh"
  mkdir -p "$dir/tools/ci" "$dir/tests/support" "$dir/tests/unit"
  cp "$here"/{check-shadow.sh,compiled-sources.sh,tidy-includers.py} "$dir/tools/ci/"
  cp "$here/../../.clang-tidy" "$dir/"
  printf '#pragma once\nnamespace { constexpr int kWidth = 3; }\n' > "$dir/tests/support/size.h"
  printf '#include "size.h"\nint f() { return kWidth; }\n' > "$dir/tests/unit/a_test.cpp"
  printf 'int g() { return 0; }\n' > "$dir/tests/unit/b_test.cpp"
  printf '[%s, %s]\n' \
    "$(printf '{"directory": "%s", "command": "g++-13 -std=c++23 -Itests/support -Wall -Wshadow -Werror -c tests/unit/%s", "file": "tests/unit/%s"}' "$dir" a_test.cpp a_test.cpp)" \
    "$(printf '{"directory": "%s", "command": "g++-13 -std=c++23 -Wall -Werror -c tests/unit/%s", "file": "tests/unit/%s"}' "$dir" b_test.cpp b_test.cpp)" \
    > "$dir/compile_commands.json"
  shadow_git() { git -C "$dir" -c user.name=t -c user.email=t@t "$@"; }
  shadow_git init -q -b main && shadow_git add -A && shadow_git commit -q -m base
  shadow_in() { bash -c "cd '$dir' && KIRARI_TIDY_BASE=${1:-} tools/ci/check-shadow.sh ."; }
  expect 0 "check-shadow: tests that hide nothing pass" "" shadow_in
  shadow_git checkout -q -b unrelated
  printf 'int g() { const int kUnused = 1, x = 0; return x; }\n' > "$dir/tests/unit/b_test.cpp"
  shadow_git commit -q -am "Another test"
  expect 0 "check-shadow: clang's other warnings are not its business" "" shadow_in
  printf '#include "size.h"\nint f(int x) { const int kWidth = x; return kWidth; }\n' > "$dir/tests/unit/a_test.cpp"
  expect 1 "check-shadow: a constant hidden by a local refused" "clang-diagnostic-shadow" shadow_in
  expect 0 "check-shadow: a test the branch did not change is not analysed" "" shadow_in main
  shadow_git checkout -q --force main && shadow_git checkout -q -b header
  printf '#include "size.h"\nint f(int x) { const int kHeight = x; return kHeight * kWidth; }\n' > "$dir/tests/unit/a_test.cpp"
  shadow_git commit -q -am "A local" && shadow_git branch -q -f main
  echo 'namespace { constexpr int kHeight = 2; }' >> "$dir/tests/support/size.h"
  shadow_git commit -q -am "A constant in the header"
  expect 1 "check-shadow: a changed header sends the tests that include it" "clang-diagnostic-shadow" shadow_in main
fi
# check-complexity: a new function beyond the bounds. lizard is installed by rules.yml before this script
# (tools/ci/requirements/regles.txt): without it the rule is not tried, which is a failure, not a skip.
if ! python3 -c 'import lizard' 2>/dev/null; then
  echo "FAIL: check-complexity not tried: lizard missing (pip install --user --require-hashes -r tools/ci/requirements/regles.txt)" >&2
  fail=1
else
  dir="$work/cx"
  mkdir -p "$dir/tools/ci" "$dir/src"
  cp "$here/check-complexity.py" "$dir/tools/ci/"
  echo '# file	function	CCN	lines' > "$dir/tools/ci/complexity-baseline.txt"
  { echo 'int f(int x) {'; for i in $(seq 1 30); do echo "  if (x == $i) return $i;"; done; echo '  return 0;'; echo '}'; } > "$dir/src/f.cpp"
  git -C "$dir" init -q && git -C "$dir" add -A
  expect 1 "check-complexity: a new function beyond the bounds refused" "split the function" python3 "$dir/tools/ci/check-complexity.py"
  printf 'src/f.cpp\tf\t40\t40\nsrc/gone.cpp\tg\t30\t30\n' >> "$dir/tools/ci/complexity-baseline.txt"
  expect 1 "check-complexity: an entry left after its function went under the bounds refused" "remove its entry" \
    python3 "$dir/tools/ci/check-complexity.py"
  sed -i '/gone/d' "$dir/tools/ci/complexity-baseline.txt"
  expect 1 "check-complexity: an entry above its function's measurement refused" "f shrank: CCN 40 → 31, 40 → 33" \
    python3 "$dir/tools/ci/check-complexity.py"
  expect 0 "check-complexity: --update lowers the entry" "" python3 "$dir/tools/ci/check-complexity.py" --update
  expect 0 "check-complexity: an entry equal to the measurement passes" "" python3 "$dir/tools/ci/check-complexity.py"
fi

# run-fuzz-targets: a target that stops, at start-up or on an input, fails the run and shows its log.
fuzz_build() {  # name exit-code-of-the-settings-target
  local dir="$work/$1/tests/fuzz" target
  mkdir -p "$dir"
  for target in $(python3 -I "$here/fuzz-targets.py"); do
    printf '#!/bin/sh\nexit 0\n' > "$dir/kirari_fuzz_$target"
  done
  printf '#!/bin/sh\necho "incompatible ASan runtimes"\nexit %s\n' "$2" > "$dir/kirari_fuzz_settings"
  chmod +x "$dir"/kirari_fuzz_*
  echo "$work/$1"
}
expect 0 "run-fuzz-targets: every target runs" "" "$here/run-fuzz-targets.sh" "$(fuzz_build fa 0)" "$work/fa-work" -runs=1
expect 1 "run-fuzz-targets: a target that does not start refused" "incompatible ASan runtimes" \
  "$here/run-fuzz-targets.sh" "$(fuzz_build fb 1)" "$work/fb-work" -runs=1
# check-shaders: a shader that does not compile, alone or in its float16 variant. The generator of the constants
# header is a stand-in: this repository only has the shaders to try.
shader_repo() {  # name body-of-a.comp
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/kernels/glsl" "$dir/src/gpu/vulkan/compute"
  cp "$here/check-shaders.sh" "$dir/tools/ci/"
  echo 'inline constexpr unsigned kMinApiVersion = VK_API_VERSION_1_2;' > "$dir/src/gpu/vulkan/compute/vulkan.h"
  : > "$dir/src/kernels/glsl.cpp"
  printf '#include <fstream>\nint main(int, char** argv) { std::ofstream(argv[1]) << "// spec\\n"; }\n' > "$dir/src/kernels/glsl_main.cpp"
  : > "$dir/src/kernels/glsl/tensor.glsl"
  printf '#version 450\n#extension GL_GOOGLE_include_directive : require\nlayout(local_size_x = 1) in;\n%s\n' "$2" \
    > "$dir/src/kernels/glsl/a.comp"
  echo "$dir/tools/ci/check-shaders.sh"
}
export CXX="${CXX:-g++-13}"  # as in rules.yml's step
expect 0 "check-shaders: a shader that compiles passes" "" "$(shader_repo ga 'void main() {}')"
expect 1 "check-shaders: a shader that does not compile refused" "a.comp::does not compile" \
  "$(shader_repo gb 'void main() { undeclared = 1; }')"
expect 1 "check-shaders: a float16 variant that does not compile refused" "does not compile in float16" \
  "$(shader_repo gc '#include "tensor.glsl"
#ifdef KIRARI_TENSOR_F16
#error no float16
#endif
void main() {}')"
# check-third-party-provenance: an embedded file altered, then PROVENANCE.md files whose list is no longer read.
provenance_repo() {  # name
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/third_party"
  cp "$here/check-third-party-provenance.sh" "$dir/tools/ci/"
  cp -r "$here/../../third_party"/{gandhi-sans,inter,wayland-protocols,appimage-runtime,theme-fonts,theme-icons} "$dir/third_party/"
  echo "$dir/tools/ci/check-third-party-provenance.sh"
}
expect 0 "check-third-party-provenance: the embedded files as they are pass" "" "$(provenance_repo oa)"
script="$(provenance_repo ob)"
for font in "$work"/ob/third_party/inter/*.[ot]tf; do echo >> "$font"; done
expect 1 "check-third-party-provenance: an altered font refused" "PROVENANCE.md records" "$script"
script="$(provenance_repo oc)"
sed -i 's/^  - `/  * `/' "$work"/oc/third_party/*/PROVENANCE.md
expect 1 "check-third-party-provenance: an unread list refused" "files found in the PROVENANCE.md files" "$script"
# check-vk-presets: tables recorded under another lowering are none.
presets_repo() {  # name lowering-version
  local dir="$work/$1/src/gpu/vulkan/backend"
  mkdir -p "$dir/net" "$dir/tune"
  echo "inline constexpr int kLoweringVersion = $2;" > "$dir/net/lower.h"
  echo 'constexpr std::string_view kCandidateSet = "c1";' > "$dir/tune/autotune.cpp"
  printf 'Table{.candidates = "c1m8",\n      .lowering = 7,\n};\n' > "$dir/tune/presets.cpp"
  echo "$work/$1"
}
expect 0 "check-vk-presets: a table of the current lowering passes" "" "$here/check-vk-presets.sh" "$(presets_repo wa 7)"
expect 1 "check-vk-presets: tables of another lowering refused" "no Vulkan table collected" \
  "$here/check-vk-presets.sh" "$(presets_repo wb 8)"
expect 0 "check-vk-presets: the repository's own tables are read" "" "$here/check-vk-presets.sh"

# linux-from-source.sh copies the licence texts again when a dependency changes version: a prefix or a CI cache that
# is kept would ship the old text. The script's own block, with a clone and a reference that are stand-ins.
licences() {  # reference expected-text: a pass at this reference, then what the prefix ships
  (
    # shellcheck disable=SC2034  # read by the block
    PREFIX="$work/prefix" WORK="$work/clones" ref="$1"
    ref_of() { echo "$ref"; }
    fetch_dep() {
      mkdir -p "$WORK/$1"
      local file
      for file in LICENSE.md COPYING.LGPLv2.1 LICENSE COPYING LICENCE LICENSE.txt; do echo "text of $ref" > "$WORK/$1/$file"; done
    }
    set -euo pipefail
    eval "$(sed -n '/^LICENCES=($/,/^done$/p' "$here/../deps/linux-from-source.sh")"
    grep -qx "text of $2" "$PREFIX/share/licenses/libass/COPYING" || { cat "$PREFIX/share/licenses/libass/COPYING"; exit 1; }
    [ "$(ls -A "$PREFIX/share/licenses/libass")" = COPYING ] || { ls -A "$PREFIX/share/licenses/libass"; exit 1; }
  )
}
expect 0 "linux-from-source: the licence texts are copied" "" licences 1.0 1.0
expect 0 "linux-from-source: a new version brings its licence texts" "" licences 2.0 2.0

# Every check of tools/ci is tried here or in check-release-scripts.sh. Left out: check-cuda.sh and check-msl.sh,
# which need nvcc and Apple's compiler, and check-release-scripts.sh, itself a list of refusals.
for script in "$here"/check-*; do
  name="$(basename "$script")"
  case "$name" in check-cuda.sh|check-msl.sh|check-release-scripts.sh) continue;; esac
  if ! grep -qF "$name" "$here/test-ci-scripts.sh" "$here/check-release-scripts.sh"; then
    echo "FAIL: $name: no refusal tried (tools/ci/test-ci-scripts.sh)" >&2; fail=1
  fi
done

exit "$fail"
