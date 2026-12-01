#!/usr/bin/env bash
# Qualification du correctif de test P0 sur le scratch, exclusivement après accord local.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || {
  echo 'Usage après feu vert local : bash run-targeted.sh --local-authorized /chemin/preuves-neuf' >&2
  exit 64
}
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
stable=/home/ta2b/.codex/worktrees/release-engine-cleanup/Ultimate-Anime-VideoPlayer
src=/tmp/kirari-rife-verdict-v3.9Xrwaa/src
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
report="$root/reports/span-fp8-qualification-corpora-20261129"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]] || exit 64

guard() {
  local name rc
  for name in kirari trtexec nvcc; do
    rc=0
    pgrep -x "$name" >/dev/null || rc=$?
    if [[ $rc != 1 ]]; then
      echo "Processus $name actif ou garde indisponible" >&2
      return 75
    fi
  done
}

[[ $(git -C "$stable" rev-parse HEAD) == b45496813fe46acb601be7328447351bfed639d0 ]]
[[ -z $(GIT_OPTIONAL_LOCKS=0 git -C "$stable" status --porcelain) ]]
git -C "$src" apply --reverse --check "$report/reviewed-corpora.patch"
git -C "$src" apply --reverse --check "$root/reports/nvidia-prebuilt-doc-b4549681-20261129.patch"
expected=$'docs/plans-tensorrt-preconstruits.md\ndocs/tests-pc.md\ntests/unit/backend_tensorrt/CMakeLists.txt\ntests/unit/backend_tensorrt/span_derive_test.cpp'
[[ $(GIT_OPTIONAL_LOCKS=0 git -C "$stable" --work-tree="$src" diff --name-only --no-ext-diff) == "$expected" ]]

# Même ordre partout dans Kirari : verrou global, puis verrou physique.
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8
guard
mkdir -- "$out"
sha256sum -c "$report/fixtures.sha256" > "$out/fixtures.log"
sha256sum "$report/reviewed-corpora.patch" "$root/reports/nvidia-prebuilt-doc-b4549681-20261129.patch" > "$out/patches.sha256"

model="$root/build/lecteur-zml/src/app/models/onnx/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
nia="$root/build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/source-endpoints-20261128/off-001.ppm"
ppm=/tmp/kirari-stable-release-fixtures/span-diverse
negative="$ppm/a.ppm,$ppm/b.ppm,$nia,$ppm/c.ppm,$ppm/d.ppm,$ppm/e.ppm"
cmake -S "$src" -B "$build" -DKIRARI_HARDWARE_TESTS=ON -DKIRARI_HARDWARE_TESTS_STRICT=ON \
  -DKIRARI_SPAN_FP8_MODEL:FILEPATH="$model" -DKIRARI_SPAN_DERIVE_VIDEO:FILEPATH=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv \
  -DKIRARI_SPAN_DERIVE_IMAGES:STRING= -DKIRARI_SPAN_DERIVE_REJECT_IMAGE:FILEPATH="$nia" \
  -DKIRARI_SPAN_DERIVE_REJECT_IMAGES:STRING="$negative" > "$out/configure.log" 2>&1
cmake --build "$build" --target kirari_backend_tensorrt_tests -j2 > "$out/build.log" 2>&1
guard
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-before.csv"
timeout --kill-after=10s 30m ctest --test-dir "$build" \
  -R '^nvidia: kirari_(backend_tensorrt_tests span_derive(_reject)?|app_tests span_prepare(_reject)?)$' \
  --output-on-failure -V --output-junit "$out/targeted.xml" > "$out/ctest.log" 2>&1
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-after.csv"
grep -F 'b3fa28c4ea5a9a484b512b0bdfbd64b5d95d0eea6766e2267d77d6d3bb939efd' "$out/ctest.log" >/dev/null
python3 - "$out/targeted.xml" <<'PY'
import sys
import xml.etree.ElementTree as ET

cases = list(ET.parse(sys.argv[1]).getroot().iter('testcase'))
expected = {
    'nvidia: kirari_backend_tensorrt_tests span_derive',
    'nvidia: kirari_backend_tensorrt_tests span_derive_reject',
    'nvidia: kirari_app_tests span_prepare',
    'nvidia: kirari_app_tests span_prepare_reject',
}
assert len(cases) == 4 and {c.attrib['name'] for c in cases} == expected
assert all(c.find('failure') is None and c.find('error') is None and c.find('skipped') is None
           and c.attrib.get('status') != 'notrun' for c in cases)
print('Quatre tests stricts exécutés sans échec ni saut ; calibration positive vérifiée.')
PY
