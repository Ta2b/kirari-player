#!/usr/bin/env bash
# Essaie les contrôles de tools/ci/ sur des dépôts jetables (C28-07, C28-09, C28-10) : chacun doit refuser le défaut
# qu'il garde, pour sa raison, et laisser passer le cas sain. Un contrôle qui n'échoue jamais ne garde rien.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail=0
expect() {  # attendu (0|1) description message-attendu commande…
  local want=$1 what=$2 message=$3; shift 3
  local got=0 output
  output="$("$@" 2>&1)" || got=1
  if [ "$got" != "$want" ]; then
    echo "ÉCHEC : $what (code attendu $want)" >&2; printf '%s\n' "$output" >&2; fail=1
  elif [ "$want" = 1 ] && ! grep -qF -- "$message" <<<"$output"; then
    echo "ÉCHEC : $what : refusé, mais pas pour « $message »" >&2; printf '%s\n' "$output" >&2; fail=1
  else
    echo "ok : $what"
  fi
}
# Un dépôt factice qui reçoit une copie du script et un src/ de la forme voulue.
repo() {  # nom script contenu-de-src/x.cpp
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src"
  cp "$here/$2" "$dir/tools/ci/$2"
  printf '%s\n' "$3" > "$dir/src/x.cpp"
  git -C "$dir" init -q
  git -C "$dir" add -A
  echo "$dir/tools/ci/$2"
}

# C28-07 : un rapport JUnit absent ou vide n'est pas un succès.
expect 1 "check-skips : rapport absent" "absent ou vide" "$here/check-skips.sh" "$work/nul.xml" core-tsan
: > "$work/vide.xml"
expect 1 "check-skips : rapport vide" "absent ou vide" "$here/check-skips.sh" "$work/vide.xml" core-tsan
{ echo '<testsuite>'; for i in $(seq 1 20); do echo "<testcase name=\"t$i\" status=\"run\"/>"; done; echo '</testsuite>'; } > "$work/ok.xml"
expect 0 "check-skips : rapport complet" "" "$here/check-skips.sh" "$work/ok.xml" core-tsan
printf '<testsuite><testcase name="a" status="run"/></testsuite>' > "$work/court.xml"
expect 1 "check-skips : rapport amputé" "moins que le plancher" "$here/check-skips.sh" "$work/court.xml" core-tsan

# C28-09 : generic_string() et deux appels sur une même ligne comptent.
script="$(repo ps check-path-string.sh 'auto a = p.string(); auto b = q.string();')"
expect 1 "check-path-string : deux appels sur une ligne comptent deux" "appels dans src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=1/' '$script' && '$script'"
script="$(repo pg check-path-string.sh 'auto a = p.generic_string();')"
expect 1 "check-path-string : generic_string() compte" "appels dans src/" bash -c \
  "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"
script="$(repo pn check-path-string.sh 'auto a = core::to_utf8(p);')"
expect 0 "check-path-string : to_utf8 passe" "" bash -c "sed -i 's/^readonly kMax=.*/readonly kMax=0/' '$script' && '$script'"

# C28-10 : un mois en toutes lettres suivi d'une année est une date.
script="$(repo cm check-comments.sh '// exporté avant novembre 2026')"
expect 1 "check-comments : « novembre 2026 » refusé" "commentaire avec un nom ou une date" "$script"
script="$(repo cd check-comments.sh '// le 12/11/2026')"
expect 1 "check-comments : jj/mm/aaaa refusé" "commentaire avec un nom ou une date" "$script"
script="$(repo cn check-comments.sh '// exemple de format : 2027-02-27')"
expect 0 "check-comments : un exemple de format passe" "" "$script"
# Une branche qui touche src/gpu cite une mesure dans un message de commit.
pr_repo() {  # nom message-du-commit-de-branche
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/gpu"
  cp "$here/check-pr-mesure.sh" "$dir/tools/ci/"
  git -C "$dir" init -q -b main
  printf 'int a;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" add -A && git -C "$dir" -c user.name=t -c user.email=t@t commit -q -m base
  git -C "$dir" checkout -q -b essai
  printf 'int b;\n' > "$dir/src/gpu/k.cpp"
  git -C "$dir" -c user.name=t -c user.email=t@t commit -q -am "$2"
  echo "$dir"
}
dir="$(pr_repo ms "Accélère le noyau")"
expect 1 "check-pr-mesure : src/gpu sans mesure refusé" "sans mesure citée" \
  bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-mesure.sh"
dir="$(pr_repo mo "Accélère le noyau : 1,42 → 1,15 ms au banc")"
expect 0 "check-pr-mesure : une mesure citée passe" "" bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-mesure.sh"
dir="$(pr_repo mt "Déplace le noyau : témoin identique au bit sur deux clips")"
expect 0 "check-pr-mesure : un témoin cité passe" "" bash -c "cd '$dir' && KIRARI_BASE_REF=main tools/ci/check-pr-mesure.sh"
# Le registre des essais : une date passée échoue, une date à venir passe, une case du menu oubliée échoue.
trials_repo() {  # nom date champ-de-ExperimentalSettings
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/src/app/play/player" "$dir/src/chain/plan" "$dir/docs"
  cp "$here/check-trial-options.py" "$dir/tools/ci/"
  : > "$dir/docs/a.md"
  printf '{"--essai", Trial::Essai, "%s", "docs/a.md"},\n{"experimental.case_essai", Trial::Essai, "%s", "docs/a.md"},\n' \
    "$2" "$2" > "$dir/src/app/play/player/trial_options.h"
  printf 'struct ExperimentalSettings {\n  bool %s = true;\n};\n' "$3" > "$dir/src/chain/plan/chain_settings.h"
  echo "$dir/tools/ci/check-trial-options.py"
}
expect 1 "check-trial-options : date passée refusée" "décision attendue" \
  python3 -I "$(trials_repo tp 2026-12-01 case_essai)" --today=2026-12-02
expect 0 "check-trial-options : date à venir acceptée" "" \
  python3 -I "$(trials_repo tf 2026-12-31 case_essai)" --today=2026-12-02
expect 1 "check-trial-options : case du menu hors registre refusée" "absente du registre" \
  python3 -I "$(trials_repo tc 2026-12-31 nouvel_essai)" --today=2026-12-02
banc="$(trials_repo tb 2026-12-31 case_essai)"
printf 'const char* v = std::getenv("KIRARI_AB_NOUVEAU");  // env: banc\n' > "$work/tb/src/banc.cpp"
expect 1 "check-trial-options : variable de banc hors registre refusée" "variable de banc absente" \
  python3 -I "$banc" --today=2026-12-02

# check-raw-threads refuse un std::thread construit, laisse passer un membre déclaré.
threads_in() { bash -c 'cd "$(dirname "$1")/../.." && tools/ci/check-raw-threads.sh' _ "$1"; }
script="$(repo tr check-raw-threads.sh 'auto t = std::thread([] {});')"
expect 1 "check-raw-threads : std::thread construit refusé" "pas par std::thread" threads_in "$script"
script="$(repo tm check-raw-threads.sh 'std::jthread thread_;  // std::jthread([]{}) en commentaire')"
expect 0 "check-raw-threads : membre déclaré passe" "" threads_in "$script"
script="$(repo tn check-raw-threads.sh 'std::jthread worker([this] { run(); });')"
expect 1 "check-raw-threads : std::jthread nommé refusé" "pas par std::thread" threads_in "$script"
script="$(repo tp check-raw-threads.sh 'std::thread t{&Foo::run, this};')"
expect 1 "check-raw-threads : std::thread nommé par accolades refusé" "pas par std::thread" threads_in "$script"
script="$(repo tq check-raw-threads.sh 'std::jthread start_update_check(const Options& options);')"
expect 0 "check-raw-threads : fonction qui rend un std::jthread passe" "" threads_in "$script"

# Les marques « env: » de check-no-getenv n'exemptent que la variable qu'elles nomment (le script lit le src/ du
# dossier courant).
getenv_in() { bash -c 'cd "$(dirname "$1")/../.." && tools/ci/check-no-getenv.sh' _ "$1"; }
script="$(repo ge check-no-getenv.sh 'const char* h = std::getenv("HOME");  // env: système')"
expect 1 "check-no-getenv : HOME marqué système refusé" "l'environnement ne se lit pas" getenv_in "$script"
script="$(repo gl check-no-getenv.sh 'const char* p = getenv("PATH");  // env: lanceur')"
expect 1 "check-no-getenv : PATH marqué lanceur refusé" "l'environnement ne se lit pas" getenv_in "$script"
script="$(repo gh check-no-getenv.sh 'char** e = environ; const char* v = getenv("A");  // env: hérité')"
expect 1 "check-no-getenv : une valeur lue sur une ligne héritée refusée" "l'environnement ne se lit pas" getenv_in "$script"
script="$(repo gx check-no-getenv.sh 'const char* x = std::getenv("XDG_CACHE_HOME");  // env: système')"
expect 0 "check-no-getenv : XDG_CACHE_HOME marqué système passe" "" getenv_in "$script"
script="$(repo ga check-no-getenv.sh 'const char* i = std::getenv("APPIMAGE");  // env: lanceur')"
expect 0 "check-no-getenv : APPIMAGE marqué lanceur passe" "" getenv_in "$script"
script="$(repo gb check-no-getenv.sh 'const char* b = std::getenv("KIRARI_AB_ESSAI");  // env: banc')"
expect 0 "check-no-getenv : KIRARI_AB_ marqué banc passe" "" getenv_in "$script"
# Les tests cachés : un groupe caché sans enregistrement échoue, un groupe enregistré sans TEST_CASE aussi.
hidden_repo() {  # nom groupes-enregistrés
  local dir="$work/$1"
  mkdir -p "$dir/tools/ci" "$dir/tests/unit/m" "$dir/.github/workflows"
  cp "$here/check-hidden-tests.py" "$dir/tools/ci/"
  printf 'TEST_CASE("un cas caché",\n          "[m][.essai]") {\n}\n' > "$dir/tests/unit/m/a_test.cpp"
  printf 'kirari_add_hardware_tests(kirari_m_tests gpu 60 %s)\n' "$2" > "$dir/tests/unit/m/CMakeLists.txt"
  echo "$dir/tools/ci/check-hidden-tests.py"
}
expect 0 "check-hidden-tests : groupe caché enregistré" "" python3 -I "$(hidden_repo ho essai)"
expect 1 "check-hidden-tests : groupe caché oublié refusé" "enregistré nulle part" python3 -I "$(hidden_repo hn autre)"
expect 1 "check-hidden-tests : groupe enregistré sans cas refusé" "n'a aucun TEST_CASE" \
  python3 -I "$(hidden_repo hv 'essai disparu')"

exit "$fail"
