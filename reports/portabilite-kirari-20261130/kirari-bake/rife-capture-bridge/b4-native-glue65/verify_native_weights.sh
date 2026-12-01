#!/usr/bin/env bash
set -euo pipefail

if [[ $# != 3 ]]; then
  echo 'usage : bash verify_native_weights.sh paquet_nœud65 capture_nœud66 sortie' >&2
  exit 2
fi
here=$(cd -- "$(dirname -- "$0")" && pwd)
root=$(realpath -- "$here/../../../../..")
out=$3
mkdir -- "$out"
up="$root/build/chantier-nvidia/upgrade-11.5-20261130"
archive="$root/build/chantier-nvidia/graph-recipe-probe/production-v2"
modeldir="$archive/profile/profil/.cache/kirari/modeles"
manifest="$modeldir/rife_v4.25-fusion3-1088x1920-de0fb71ae50fe082-motion.rifefused"
receipts="$root/build/kirari-bake/rife-motion-runtime/rife-b4-stride2-cpu-v1/receipts-cpu.json"
capture_hashes="$root/build/kirari-bake/rife-motion-runtime/rife-b4-stride2-coop-rtx-v1/SHA256SUMS"
kernel="$up/build/src/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a"
prepare="$up/build/src/prepare/libkirari_prepare.a"
ir="$up/build/src/gpu/ir/libkirari_gpu_ir.a"
kernels="$up/build/src/kernels/libkirari_kernels.a"
native_weights="$up/build/src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt_kernels.dir/rife_native_weights.cu.o"
native_parser="$up/build/src/prepare/CMakeFiles/kirari_prepare.dir/rife_native.cpp.o"

model=$(python3 -B - "$manifest" "$receipts" "$archive" "$up" "$capture_hashes" "$2" "$out" <<'PY'
import hashlib
import json
from pathlib import Path
import sys

manifest, receipts, archive, up, capture_hashes, capture66, out = map(Path, sys.argv[1:])

def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()

def require(ok, message):
    if not ok:
        raise SystemExit(message)

receipt = json.loads(receipts.read_text())
require(digest(manifest) == receipt["manifest_sha256"], "manifeste différent de la capture 66")
lines = manifest.read_text().splitlines()
pieces = [line.split(maxsplit=1)[1] for line in lines if line.startswith("piece ")]
digests, = [line.split()[1:] for line in lines if line.startswith("digests ")]
require(lines[:4] == ["kirari-rife-fused 1", "output motion", "size 1088 1920", "reduce 8 8 4 2 1"],
        "recette du manifeste différente")
require(len(pieces) == len(digests) == 6 and pieces[5].endswith("-bloc4.onnx"), "B4 absent du manifeste")
model = manifest.parent / pieces[5]
require(digest(model) == digests[5] == "50b6112231c6142e985d45a6813efa3600c8018bad7ede0fb7186fa67ecc6810",
        "SHA-256 B4 ONNX différent")
link = json.loads((archive / "link.json").read_text())
require("src/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a" in link["argv"] and
        "src/prepare/libkirari_prepare.a" in link["argv"], "archives d'origine absentes de la liaison de capture")
require(digest(archive / "kirari_backend_tensorrt.so") == link["instrumented_sha256"], "module de capture différent")
require(digest(up / "cert-exact-stage/stage/kirari_backend_tensorrt.so") == link["baseline_sha256"],
        "module de référence différent")
hashes = {Path(path).name: value for value, path in (line.split(maxsplit=1)
          for line in capture_hashes.read_text().splitlines())}
for name in ("cuda_weights.u32", "bias.f32"):
    require(digest(capture66 / name) == hashes[name], f"capture 66 différente : {name}")
captures = (json.loads(line) for line in (archive / "captures.ndjson").open())
graph, = [item for item in captures if item["id"] == 2]
node, = [entry for entry in graph["nodes"] if entry["id"] == 65]
require("glue_stagedILi4ELb1ELb1ELi1ELNS2_3AccE0" in node["symbol"] and
        node["launch"] == {"grid": [60, 136, 1], "block": [128, 1, 1], "shared_bytes": 19824},
        "nœud 65 d'origine différent")
(out / "capture65.json").write_text(json.dumps(node, indent=2) + "\n")
print(model)
PY
)
ar p "$kernel" rife_native_weights.cu.o > "$out/archived-weights.o"
ar p "$prepare" rife_native.cpp.o > "$out/archived-parser.o"
cmp -- "$native_weights" "$out/archived-weights.o"
cmp -- "$native_parser" "$out/archived-parser.o"
python3 -B "$here/verify_packer_text.py" "$out/archived-weights.o" \
  "$up/cert-exact-stage/stage/kirari_backend_tensorrt.so" "$archive/kirari_backend_tensorrt.so" \
  > "$out/linked-code.log"
sha256sum "$manifest" "$model" "$archive/link.json" "$archive/kirari_backend_tensorrt.so" \
  "$up/cert-exact-stage/stage/kirari_backend_tensorrt.so" "$kernel" "$prepare" "$ir" "$kernels" \
  "$out/archived-weights.o" "$out/archived-parser.o" "$archive/captures.ndjson" "$capture_hashes" \
  "$1/glue65-weights.u32" "$1/glue65-bias.f32" "$1/glue65-slope.f32" \
  "$2/cuda_weights.u32" "$2/bias.f32" > "$out/provenance.sha256"

/opt/cuda/bin/nvcc -std=c++20 -O3 -DNDEBUG -arch=sm_89 \
  -I "$up/src/src" -c "$here/native_packer_bridge.cu" -o "$out/bridge.o" > "$out/nvcc.log" 2>&1
c++ -std=c++23 -O2 -Wall -Wextra -Wpedantic -Wshadow -Wconversion -Wsign-conversion -Werror \
  -Wno-missing-field-initializers \
  -I "$up/src/src" -isystem /opt/cuda/include "$here/verify_native_weights.cpp" \
  "$out/bridge.o" "$out/archived-weights.o" "$out/archived-parser.o" "$ir" "$kernels" \
  -o "$out/verify_native_weights" \
  > "$out/link.log" 2>&1
readelf -d "$out/verify_native_weights" | rg 'NEEDED' > "$out/dependencies.txt"
if rg -q 'cuda|nvidia' "$out/dependencies.txt"; then
  echo 'dépendance GPU inattendue' >&2
  exit 1
fi
"$out/verify_native_weights" "$model" "$1" "$2" | tee "$out/verification.log"
