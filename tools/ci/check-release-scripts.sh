#!/usr/bin/env bash
# Tries the publishing scripts without network or GPU, on fabricated files: each must refuse the defect it
# guards against, and let the healthy case through.
set -euo pipefail
R="$(cd "$(dirname "$0")/../release" && pwd)"
CI="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
cd "$work"
fail=0
# A refusal only counts for the expected reason: a script that crashes, lacks a tool or is no longer
# executable also exited with failure and passed for "refused". expect 1 requires the message of the targeted
# defect.
expect() {  # expected (0|1) description expected-message command…   (empty message if 0 is expected)
  local want=$1 what=$2 message=$3; shift 3
  local got=0 output
  output="$("$@" 2>&1)" || got=1
  if [ "$got" != "$want" ]; then
    echo "FAIL: $what (expected code $want)" >&2; printf '%s\n' "$output" >&2; fail=1
  elif [ "$want" = 1 ] && ! grep -qF -- "$message" <<<"$output"; then
    echo "FAIL: $what: refused, but not for '$message'" >&2; printf '%s\n' "$output" >&2; fail=1
  else
    echo "ok: $what"
  fi
}
# The Windows ZIP receives the shared libraries, but not the modules of a recycled build: Vulkan and CUDA are
# copied in separately.
expect 0 "Windows package: leaves out old engine modules" "" grep -Fq \
  'Copy-Item "$Build/src/app/*.dll" $Stage -Exclude "kirari_backend_*"' "$R/package-windows.ps1"
expect 0 "inventory of production models and backends" "" python3 "$R/test-production-package.py"
# SDL leaves out, without an error, a sound driver whose headers the build machine lacks.
check_sound_of() {  # file standing for SDL
  bash -c 'eval "$(sed -n "/^check_sound() {/,/^}/p" "$1")"; check_sound "$2"' _ "$R/package-linux.sh" "$1"
}
printf 'a\0libpipewire-0.3.so.0\0libpulse.so.0\0' > sdl-whole
printf 'a\0libpulse.so.0\0' > sdl-no-pipewire
expect 0 "Linux package: SDL with PipeWire and PulseAudio" "" check_sound_of sdl-whole
expect 1 "Linux package: SDL without PipeWire" "without libpipewire-0.3.so.0" check_sound_of sdl-no-pipewire

# The .desktop of the AppImage offers the player for the types the player declares itself (default_player.cpp).
player_types="$(sed -n '/kMimeTypes{/,/};/p' "$R/../../src/app/play/system/default_player.cpp" | grep -oE '"(video|application)/[^"]*"' | tr -d '"')"
expect 0 "AppImage: the video types of the player" "" diff \
  <(printf '%s\n' "$player_types") <(sed -n 's/^MimeType=//p' "$R/appimage.sh" | tr ';' '\n' | sed '/^$/d')

# The downloaded archives are those of the build.
mkdir rel && echo archive > rel/kirari-linux-x64.tar.gz
sum="$(sha256sum rel/kirari-linux-x64.tar.gz | cut -d' ' -f1)"
expect 0 "archive identical to the build" "" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$sum" "kirari-macos-arm64-beta.zip="
expect 1 "archive replaced in the release" "is not the one the build job produced" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz=$(printf 'x%.0s' {1..64})"
expect 1 "archive not built but present" "no build job gave its checksum" "$R/check-built-sums.sh" rel "kirari-linux-x64.tar.gz="

# A complete release: the Linux and Windows archives, each with the player, its models, Vulkan and the CUDA
# module.
public_stage() {  # player folder, module suffix
  mkdir -p "$1"
  touch "$1/kirari_backend_vulkan.$2" "$1/kirari_backend_cuda.$2"
  if [ "$2" = dll ]; then touch "$1/spdlog.dll"; fi
  while IFS= read -r name; do
    case "$name" in ''|\#*) continue;; esac
    mkdir -p "$(dirname "$1/models/$name")"
    touch "$1/models/$name"
  done < "$R/models-production.txt"
  # The player's own files, and the list of every file the updater reads (kirari-files.txt).
  local player=(kirari-package.txt LICENSE THIRD_PARTY_NOTICES.md luts/a.cube licenses/ffmpeg.txt licenses/libplacebo.txt
    licenses/libass.txt licenses/sdl3.txt licenses/theme-icons.txt)
  if [ "$2" = dll ]; then player+=(kirari.exe); else player+=(kirari lib/libSDL3.so.0 fonts/a.otf); fi
  for name in "${player[@]}"; do mkdir -p "$(dirname "$1/$name")" && touch "$1/$name"; done
  if [ "$2" != dll ]; then chmod +x "$1/kirari"; fi
  # libavcodec, with the encoder names the package check looks for in it.
  local avcodec=lib/libavcodec.so.63
  if [ "$2" = dll ]; then avcodec=avcodec-63.dll; fi
  printf 'hevc_nvenc\0av1_nvenc\0h264_nvenc\0' > "$1/$avcodec"
  "$R/write-file-list.sh" "$1"
}
zip_stage() {
  python3 -I -c 'import pathlib, sys, zipfile; root=pathlib.Path(sys.argv[1]); z=zipfile.ZipFile(sys.argv[2], "w"); [z.write(p, p.relative_to(root.parent).as_posix()) for p in root.rglob("*") if p.is_file()]' "$1" "$2"
}
release_dir() {  # folder of a fake release
  mkdir -p "$1" "$1.stage"
  public_stage "$1.stage/kirari-linux-x64" so
  tar -C "$1.stage" -czf "$1/kirari-linux-x64.tar.gz" kirari-linux-x64
  public_stage "$1.stage/kirari" dll
  zip_stage "$1.stage/kirari" "$1/kirari-windows-x64.zip"
}
release_dir good_rel
expect 0 "complete release, CUDA modules in the archives" "" "$R/check-release.sh" v1.0.0 good_rel
# The AppImage's folder holds the runtime's licences besides the archive's files, and passes the same inventory
# before the packing tool is fetched: a fake curl gives a file of another hash, which stops the script there.
mkdir fake-curl
cat > fake-curl/curl <<'CURL'
#!/usr/bin/env bash
while [ "$1" != -o ]; do shift; done
echo "not the tool" > "$2"
CURL
chmod +x fake-curl/curl
expect 1 "AppImage: its folder passes the inventory" "Kirari.AppDir/usr/lib/kirari: production inventory conforms" \
  env PATH="$work/fake-curl:$PATH" "$R/appimage.sh" good_rel/kirari-linux-x64.tar.gz "$work/kirari.AppImage"
# The Mac app, a beta, may be missing; there, it passes the inventory too.
expect 0 "release without the Mac app: a warning" "published without it" "$R/check-release.sh" v1.0.0 good_rel
mkdir bad_mac_rel && cp good_rel/kirari-* bad_mac_rel/
mkdir -p Kirari.app/Contents/MacOS && touch Kirari.app/Contents/MacOS/kirari
zip_stage Kirari.app bad_mac_rel/kirari-macos-arm64-beta.zip
expect 1 "release with an incomplete Mac app refused" "missing production files" "$R/check-release.sh" v1.0.0 bad_mac_rel
release_dir stale_model_rel
touch stale_model_rel.stage/kirari-linux-x64/models/rife/obsolete.onnx
tar -C stale_model_rel.stage -czf stale_model_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "final release: legacy model forbidden" "obsolete.onnx" "$R/check-release.sh" v1.0.0 stale_model_rel
release_dir no_cuda_rel
rm no_cuda_rel.stage/kirari-linux-x64/kirari_backend_cuda.so
tar -C no_cuda_rel.stage -czf no_cuda_rel/kirari-linux-x64.tar.gz kirari-linux-x64
expect 1 "release without CUDA module refused" "kirari_backend_cuda.so" "$R/check-release.sh" v1.0.0 no_cuda_rel
release_dir nvidia_rel
touch nvidia_rel.stage/kirari/cudart64_13.dll
zip_stage nvidia_rel.stage/kirari nvidia_rel/kirari-windows-x64.zip
expect 1 "NVIDIA file in the Windows archive refused" "cudart64_13.dll" "$R/check-release.sh" v1.0.0 nvidia_rel
mkdir missing_rel
expect 1 "archive missing from the release" "missing from the release" "$R/check-release.sh" v1.0.0 missing_rel

# attach-assets.sh leaves a published release final, and takes one without a signed manifest back to a
# pre-release. The fake gh gives its lines one at a time, as a slow answer does.
mkdir fake-gh
cat > fake-gh/gh <<'GH'
#!/usr/bin/env bash
case "$*" in
  *"--json isPrerelease"*) echo false ;;
  *"--json assets"*) for name in $GH_ASSETS; do echo "$name"; sleep 0.2; done ;;
  "release edit"* | "release upload"*) echo "$*" >> gh-calls ;;
esac
GH
chmod +x fake-gh/gh
attached() {  # assets-of-the-release: the calls that change it
  rm -f gh-calls
  GH_ASSETS="$1" PATH="$work/fake-gh:$PATH" "$R/attach-assets.sh" v0.0.1-rc.1 kirari-linux-x64.tar.gz >/dev/null
  cat gh-calls
}
expect 0 "published release: neither edited nor its files replaced" "" test \
  "$(attached "manifest.toml manifest.toml.sig" | grep -cE -- "--prerelease|--clobber" || true)" = 0
expect 0 "release without a signed manifest: back to a pre-release" "" test \
  "$(attached "hardware-linux.txt hardware-windows.txt" | grep -cE -- "--prerelease|--clobber" || true)" = 2

# No final release without a compiled backup key.
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" > cmake-empty.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'b%.0s' {1..64})" > cmake-backup.txt
printf 'set(KIRARI_UPDATE_PUBKEY "%s" CACHE STRING "")\nset(KIRARI_UPDATE_PUBKEY_BACKUP "%s" CACHE STRING "")\n' "$(printf 'a%.0s' {1..64})" "$(printf 'A%.0s' {1..64})" > cmake-same.txt
expect 1 "final release without backup key" "KIRARI_UPDATE_PUBKEY_BACKUP is empty" "$CI/check-backup-key.sh" v1.0.0 cmake-empty.txt
expect 0 "prerelease without backup key" "" "$CI/check-backup-key.sh" v1.0.0-rc.1 cmake-empty.txt
expect 0 "final release with backup key" "" "$CI/check-backup-key.sh" v1.0.0 cmake-backup.txt
expect 1 "backup key equal to the active key" "the backup key is the active key" "$CI/check-backup-key.sh" v1.0.0 cmake-same.txt

# A waiver of the hardware tests only holds if the kernels have not moved since its reference.
git init -q waiver && (
  cd waiver && git config user.email ci@example.invalid && git config user.name ci
  mkdir -p src/core tools/release docs && echo a > src/core/a.h && echo d > docs/d.md
  printf 'v1.0.0 v1.0.0-rc.1 nothing new\nv2.0.0 v1.0.0-rc.1 other version\nv1.1.0 v1.1.0 not a prerelease\n' > tools/release/hardware-waivers.txt
  git add -A && git commit -qm base && git tag v1.0.0-rc.1 && echo e > docs/d.md && git commit -qam docs
)
expect 0 "waiver, kernels unchanged" "" "$R/hardware-waiver.sh" v1.0.0 waiver
expect 1 "waiver from another version" "is from another version" "$R/hardware-waiver.sh" v2.0.0 waiver
expect 1 "waiver without a reference prerelease" "is not a prerelease" "$R/hardware-waiver.sh" v1.1.0 waiver
got=0; "$R/hardware-waiver.sh" v1.2.0 waiver >/dev/null 2>&1 || got=$?
[ "$got" = 3 ] && echo "ok: no waiver for another tag" || { echo "FAIL: without a waiver, code $got instead of 3" >&2; fail=1; }
(cd waiver && mkdir -p src/onnx && echo s > src/onnx/split.cpp && git add -A && git commit -qm onnx)
expect 1 "waiver refused, src/onnx changed" "the hardware tests must be run again" "$R/hardware-waiver.sh" v1.0.0 waiver
(cd waiver && git rm -q src/onnx/split.cpp && echo m > tools/release/fetch-models.sh && git add -A && git commit -qm models)
expect 1 "waiver refused, the models changed" "the hardware tests must be run again" "$R/hardware-waiver.sh" v1.0.0 waiver
(cd waiver && git rm -q tools/release/fetch-models.sh && echo b > src/core/a.h && git commit -qam core)
expect 1 "waiver refused, src/core changed" "the hardware tests must be run again" "$R/hardware-waiver.sh" v1.0.0 waiver
# The grade, the toolkit version, the dependencies and their patches are judged too.
(cd waiver && git reset -q --hard v1.0.0-rc.1 && echo e > docs/d.md && git commit -qam docs)
for changed in src/render/grade.cpp src/app/play/screen/present.cpp tools/release/versions.env \
  tools/deps/linux-cuda.sh ports/libplacebo/p.patch vcpkg.json data/luts/a.cube third_party/anime4k/x.glsl \
  tests/unit/backend_cuda/cross_parity.h tools/release/windows/pe-imports.ps1 tools/release/package-linux.sh; do
  (cd waiver && mkdir -p "$(dirname "$changed")" && echo x > "$changed" && git add -A && git commit -qm "$changed")
  expect 1 "waiver refused, $changed changed" "the hardware tests must be run again" "$R/hardware-waiver.sh" v1.0.0 waiver
  (cd waiver && git reset -q --hard HEAD~1)
done

# The hardware report: a report whose kernel tests all skipped is refused, whatever the skip ceiling.
junit() {  # file status-of-the-required-tests [extra testcase lines]
  {
    echo '<testsuite>'
    while IFS= read -r line; do
      case "$line" in ''|\#*) continue;; esac
      name="${line#* }"
      if [ "$2" = skipped ]; then
        echo "<testcase name=\"$name\" status=\"notrun\"><skipped/></testcase>"
      else
        echo "<testcase name=\"$name\" status=\"run\"/>"
      fi
    done < "$R/hardware-required.txt"
    echo '</testsuite>'
  } > "$1"
}
cases() {  # folder skipped-group → one Catch JUnit report per required test, as tests/CMakeLists.txt writes
  mkdir -p "$1"
  while IFS= read -r line; do
    case "$line" in ''|\#*) continue;; esac
    name="${line#* }"
    stem="$(printf '%s' "$name" | sed 's/[^A-Za-z0-9_]/_/g')"
    {
      echo '<testsuites><testsuite>'
      echo '<testcase name="a case" status="run"/>'
      if [ "$name" = "$2" ]; then
        echo '<testcase name="GMFSS against Vulkan" status="run"><skipped type="SKIP">no exported graph</skipped></testcase>'
      fi
      echo '</testsuite></testsuites>'
    } > "$1/$stem.xml"
  done < "$R/hardware-required.txt"
}
hardware_report() {  # junit cases-folder parity-file… → hardware report of HEAD, with a recorded card
  local out="$work/report-$RANDOM.json" parity=()
  local j=$1 c=$2; shift 2
  for p in "$@"; do parity+=(--parity "$p"); done
  python3 -I "$R/hardware_report.py" write --platform linux --junit "$j" --cases "$c" "${parity[@]}" --out "$out" >/dev/null
  python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1])); r["gpu"] = sys.argv[2]; r["dirty"] = False; json.dump(r, open(sys.argv[1], "w"))' \
    "$out" "${CARD:-NVIDIA GeForce RTX 4070 Ti, 580}"
  echo "$out"
}
sha="$(git -C "$R" rev-parse HEAD)"
printf 'span.native\t48.2\n' > "$work/parity.tsv"
junit "$work/hw-pass.xml" passed
cases "$work/cases-pass" none
cases "$work/cases-partial" "nvidia: kirari_backend_cuda_tests cross_parity"
expect 0 "hardware report, required tests passed" "" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux "$(hardware_report "$work/hw-pass.xml" "$work/cases-pass" "$work/parity.tsv")"
junit "$work/hw-skip.xml" skipped
expect 1 "hardware report, every kernel test skipped" "required tests not passed" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux "$(hardware_report "$work/hw-skip.xml" "$work/cases-pass" "$work/parity.tsv")"
expect 1 "hardware report without parity margins" "no parity margin attached" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux "$(hardware_report "$work/hw-pass.xml" "$work/cases-pass")"
# Catch returns 0 when only some cases of a group skip: ctest shows cross_parity passed, its case report does not.
expect 1 "hardware report, one cross parity case skipped inside a passed group" "skipped: GMFSS against Vulkan" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux "$(hardware_report "$work/hw-pass.xml" "$work/cases-partial" "$work/parity.tsv")"
expect 1 "hardware report, a required test without its case report" "no Catch case report" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux \
  "$(rm "$work/cases-partial/parity__native_span.xml"; hardware_report "$work/hw-pass.xml" "$work/cases-partial" "$work/parity.tsv")"
expect 1 "hardware report from a card that is not an RTX" "is not an RTX" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux \
  "$(CARD="NVIDIA GeForce GTX 1080 Ti, 580" hardware_report "$work/hw-pass.xml" "$work/cases-pass" "$work/parity.tsv")"
# A report written before the case reports (a past prerelease's, which a waiver refers to) is judged as before.
old_report="$(hardware_report "$work/hw-pass.xml" "$work/cases-pass" "$work/parity.tsv")"
python3 -I -c 'import json, sys; r = json.load(open(sys.argv[1])); del r["cases"]; json.dump(r, open(sys.argv[1], "w"))' "$old_report"
expect 0 "hardware report written before the case reports" "" \
  python3 -I "$R/hardware_report.py" check --sha "$sha" --platform linux "$old_report"

# The shipped models: the list is models-production.txt's, and no workflow keeps a copy of its own.
mkdir -p shipped
while IFS= read -r name; do
  case "$name" in ''|\#*) continue;; esac
  mkdir -p "$(dirname "shipped/$name")" && touch "shipped/$name"
done < "$R/models-production.txt"
expect 0 "every shipped model present" "" "$R/check-shipped-models.sh" shipped rife temporalfix
rm "shipped/$(grep -m1 '^rife/.*\.onnx$' "$R/models-production.txt")"
expect 1 "a shipped model missing" "shipped model missing: rife/" "$R/check-shipped-models.sh" shipped rife temporalfix
expect 1 "no model selected" "no shipped model selected" "$R/check-shipped-models.sh" shipped nothing
workflows_models() {  # the .onnx names written in the workflows that check models, absent from the manifest
  local name
  grep -ohE '[A-Za-z0-9_.-]+\.onnx\b' "$R/../../.github/workflows/ci.yml" "$R/../../.github/workflows/release-linux.yml" |
    sort -u | while IFS= read -r name; do
      grep -qE "/${name//./\\.}\$" "$R/models-production.txt" || echo "model not shipped, named by a workflow: $name"
    done
}
expect 0 "the workflows name no model outside models-production.txt" "" bash -c \
  '[ -z "$1" ] || { printf "%s\n" "$1" >&2; exit 1; }' _ "$(workflows_models)"

exit "$fail"
