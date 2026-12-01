#!/usr/bin/env bash
# Qualification ciblée du candidat TemporalFix : le cas historique, sans chrono.
set -euo pipefail
[[ $# == 1 && $1 == --local-authorized ]]
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
root=$(cd -- "$here/../.." && pwd -P)
lab="$here/conf-product-candidate"
out="$lab/qualification-run"
stage="$lab/stage"
test_bin="$lab/test/kirari_backend_tensorrt_tests"
proof="$lab/test/proof.json"
stock="$root/build/chantier-nvidia/upgrade-11.5-20261130/cert-exact-stage/stage-proof.json"

exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for program in kirari trtexec nvcc; do
  code=0; pgrep -x "$program" >/dev/null || code=$?
  [[ $code == 1 ]] || exit 75
done
mkdir -- "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/run.exit"' EXIT
{
  jq -er --arg prefix "$stage" '.vendor|to_entries[]|"\(.value.sha256)  \($prefix)/\(.key)"' "$stock"
  jq -er --arg prefix "$stage" '.models|to_entries[]|"\(.value)  \($prefix)/models/\(.key)"' "$stock"
  jq -er --arg test "$test_bin" --arg module "$stage/kirari_backend_tensorrt.so" \
    'select(.stock_test_catalog_identical and (.gpu_run|not))|"\(.test_sha256)  \($test)", "\(.module_sha256)  \($module)"' "$proof"
} > "$out/evidence.sha256"
sha256sum --strict -c "$out/evidence.sha256" > "$out/stage-before.log"
nvidia-smi --query-gpu=name,compute_cap,temperature.gpu,memory.used --format=csv > "$out/gpu-before.csv"
mkdir -- "$out/tmp"
export LD_LIBRARY_PATH="$stage"
export TMPDIR="$out/tmp"
(cd -- "$out" && timeout --kill-after=10s 6m "$test_bin" '[.tfix_fused]' --reporter junit --out hardware.xml) \
  > "$out/hardware.log" 2>&1
sha256sum --strict -c "$out/evidence.sha256" > "$out/stage-after.log"
python3 -I - "$out/hardware.xml" <<'PY'
import sys
from xml.etree import ElementTree
r = ElementTree.parse(sys.argv[1])
cases = r.findall('.//testcase')
assert len(cases) == 1 and not any(cases[0].find(x) is not None for x in ('failure', 'error', 'skipped'))
assert 'TemporalFix Strong fusionné' in cases[0].get('name', '')
print('TemporalFix historique intégré : 1/1 exécuté, aucun échec ni saut.')
PY
