#!/usr/bin/env bash
# Deux runs non chronométrés, preuve de persistance de l'entrée TFix ; créneau séparé.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
py=/home/ta2b/.local/share/kirari-modelopt/venv/bin/python
scratch=/dev/shm/kirari-mnn-source.1KvvnM
runner="$scratch/mnn_vulkan_residence_diagnostic"
lib="$scratch/attested-buffer/libMNN.so"
test "${1:-}" = --authorized-gpu || exit 2
test "$(sha256sum "$runner" | cut -d' ' -f1)" = f0acd513dc3b30f85ebfe1d4160f4c5f6377f469528f6aa987160a349c2c8761
test "$(sha256sum "$lib" | cut -d' ' -f1)" = d4d10820664264354162b54745382e204cfaf2356e7804c9afade47bc394a223
test "$(sha256sum "$here/artifacts/mnn-buffer-source/tfix.mnn" | cut -d' ' -f1)" = 77d1633ae84bd09581c15ab86106bb0be94400b209725ab5b364c0963318a4f1
log="$here/logs/tfix.mnn.residence-input-diagnostic.stderr"
test ! -e "$log"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
export LD_LIBRARY_PATH="$scratch/attested-buffer"
unset LD_PRELOAD
exec 9</run/user/1000/kirari-banc-zml-1000.lock
flock -n -x 9 || exit 75
exec 8<"$root/build/chantier-nvidia/rtx.lock"
flock -n -x 8 || exit 75
set -o noclobber
PYTHONPATH="$here/.." "$py" -B -c '
import hashlib,json,sys
from pathlib import Path
import fixture_oracle as f
case=next(c for c in json.loads((Path(f.__file__).parent/"fixtures.json").read_text())["cases"] if c["id"]=="temporalfix-b2")
f.authenticate(case)
raw=memoryview(f.payload(case)).cast("B")
assert hashlib.sha256(raw).hexdigest()=="ac829b1004be0863f92247356bdb2d9b253f253e2885fdfc33d97a1ce3e4ee94"
sys.stdout.buffer.write(raw)
' | timeout 60 "$runner" --diagnose-resident 0 0x10de "NVIDIA GeForce RTX 4070 Ti" \
  "$here/artifacts/mnn-buffer-source/tfix.mnn" 26 270 480 11 68 120 >/dev/null 2>"$log"
