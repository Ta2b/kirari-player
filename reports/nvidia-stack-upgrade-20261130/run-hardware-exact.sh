#!/usr/bin/env bash
# Les 17 groupes matériels historiques, sur la pile locale 11.5 exacte ; lancement GPU autorisé explicite.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || { echo 'usage: bash run-hardware-exact.sh --local-authorized OUT' >&2; exit 64; }
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
campaign="$root/build/chantier-nvidia/upgrade-11.5-20261130"
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
out=$(realpath -e -- "$2")
[[ $(dirname "$out") == "$campaign" && -d "$out" && ! -L $2 ]]
# `ctest -N` CPU crée Testing/Temporary/LastTest.log ; ce n'est pas un lancement matériel.
for p in engines tmp hardware.xml hardware.log import-drba.log hardware.exit; do test ! -e "$out/$p"; done
stage="$campaign/cert-exact-stage/stage"
source_bundle="$campaign/drba-cert-abi-run/bundle"
portable=kirari-prebuilt-v1-e0fcb9ce3e81e64c2bd9a76f6790749999bf71db0162bc6aaf75b95beca5d45d.engine
local_name=aji-v3-7148e939e312b729e8ac7f6459d72cbeca44cd2b329c87fef57d15d2b8f4ebd2.engine
plan="$source_bundle/$portable"
plan_sha=17d405f5e76b44230be004cf35e8d0a61c11d4f3ed356d849ec391fe6ef4104d
plan_size=12015780
model=/tmp/kirari-drba4k-prewarm-20261129/model.onnx
model_sha=33943bec3fbaf2624673a7311e2ec52a300f2d5dd6e24c2a8ca0e0cee9764648
original_cache="$campaign/build/tests/unit/backend_tensorrt/engines"
test -d "$source_bundle"; test ! -L "$source_bundle"
test -f "$plan"; test ! -L "$plan"
[[ $(stat -c %s "$plan") == "$plan_size" && $(sha256sum "$plan" | cut -d' ' -f1) == "$plan_sha" ]]
[[ $(sha256sum "$model" | cut -d' ' -f1) == "$model_sha" ]]
[[ -s /tmp/kirari-stable-release-fixtures/anime-4k-derived-wide.ppm ]]
python3 -B "$here/prepare-hardware-exact.py" --verify "$out" | tee "$out/precheck.log"
sha256sum -c "$out/compiled.sha256" > "$out/compiled-precheck.log"
available=$(df --output=avail -B1 "$out" | tail -1 | tr -d ' ')
[[ $available -ge 3221225472 ]] || { echo '3 Gio libres requis au départ (cache et staging froids)' >&2; exit 75; }

guard() {
  local name rc
  for name in kirari trtexec nvcc; do
    rc=0; pgrep -x "$name" >/dev/null || rc=$?
    [[ $rc == 1 ]] || return 75
  done
}
snapshot_original() {
  if [[ -d $original_cache ]]; then
    find "$original_cache" -printf '%P\t%y\t%s\t%T@\n' | LC_ALL=C sort
  else
    printf 'absent\n'
  fi
}
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
guard
snapshot_original > "$out/original-cache-before.txt"
verify_after() {
  local status=$?
  snapshot_original > "$out/original-cache-after.txt"
  cmp -s "$out/original-cache-before.txt" "$out/original-cache-after.txt" || status=1
  python3 -B "$here/prepare-hardware-exact.py" --verify-stage >> "$out/stage-rechecks.log" 2>&1 || status=1
  sha256sum -c "$out/compiled.sha256" >> "$out/stage-rechecks.log" 2>&1 || status=1
  exit "$status"
}
trap verify_after EXIT
mkdir -p "$out/tmp" "$out/xdg/cache" "$out/xdg/config" "$out/xdg/data" "$out/xdg/state"
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-before.csv"

# Seul le plan certifié est importé, via l'API du module exact ; le builder reste normal pour les autres formes.
env LD_LIBRARY_PATH="$stage" "$out/import-drba" "$stage/kirari_backend_tensorrt.so" "$out/engines" \
  "$model" normal "$portable" "$plan" "$plan_sha" "$plan_size" |& tee "$out/import-drba.log"
local_plan="$out/engines/$local_name"
grep -Fx 'REUSED=0' "$out/import-drba.log"
grep -Fx "ARTIFACT=$local_plan" "$out/import-drba.log"
grep -Fx 'BINDINGS=pair01,pair12->out' "$out/import-drba.log"
grep -F 'DistilDRBA 4K : tactiques et deux mires certifiées' "$out/import-drba.log"
grep -F 'SHA-256 cb9bfff609c289d349c4782dedd16d38f4bb5417c444c62acba45ba80fb99268' "$out/import-drba.log"
[[ $(sha256sum "$local_plan" | cut -d' ' -f1) == "$plan_sha" && -s $local_plan.sha256 ]]
[[ -z $(find "$out/engines" -name '*.cache' -o -name '*.build.log') ]]
sha256sum "$local_plan" "$local_plan.sha256" > "$out/certified-before.sha256"
guard

status=0
env LD_LIBRARY_PATH="$stage" TMPDIR="$out/tmp" TMP="$out/tmp" TEMP="$out/tmp" \
  XDG_CACHE_HOME="$out/xdg/cache" XDG_CONFIG_HOME="$out/xdg/config" XDG_DATA_HOME="$out/xdg/data" \
  XDG_STATE_HOME="$out/xdg/state" ctest --test-dir "$out" --parallel 1 --output-on-failure \
  --output-junit "$out/hardware.xml" > "$out/hardware.log" 2>&1 || status=$?
printf '%d\n' "$status" > "$out/hardware.exit"
guard
nvidia-smi --query-gpu=name,driver_version,temperature.gpu,memory.used --format=csv > "$out/gpu-after.csv"
[[ $status == 0 ]] || { tail -40 "$out/hardware.log" >&2; exit "$status"; }
sha256sum -c "$out/certified-before.sha256" > "$out/certified-after.log"
test ! -e "$local_plan.build.log"
grep -F "moteur en cache $local_name" "$out/Testing/Temporary/LastTest.log" > "$out/drba-historical-reuse.log"
grep -Fq 'distil_drba_v2_lite_s05-3840x2176' "$out/drba-historical-reuse.log"

# Plafond strict : les deux anciens span_compat seuls sont permis, jamais une chaîne DRBA sautée.
python3 - "$out/hardware.xml" "$out/hardware-summary.json" <<'PY'
import json, sys, xml.etree.ElementTree as ET
from pathlib import Path
xml = ET.parse(sys.argv[1]).getroot()
cases = xml.findall('testcase')
skipped = sorted(x.attrib['name'] for x in cases if x.find('skipped') is not None)
errors = [x.attrib['name'] for x in cases if x.find('failure') is not None or x.find('error') is not None]
historical_skips = {'nvidia: kirari_app_tests span_compat', 'models: kirari_gpu_span_fp8_tests span_compat'}
assert len(cases) == 17 and not errors and set(skipped) <= historical_skips, (len(cases), errors, skipped)
report = {'groups': len(cases), 'executed': len(cases)-len(skipped), 'skipped': skipped, 'failed': errors,
          'drba_certified_import_and_reuse': True, 'gmfss_exact_graph_inside_17_groups': False}
Path(sys.argv[2]).write_text(json.dumps(report, indent=2) + '\n')
print(json.dumps(report))
PY
printf 'Les 17 groupes matériels exacts ont terminé ; oracle et seuils inchangés.\n'
