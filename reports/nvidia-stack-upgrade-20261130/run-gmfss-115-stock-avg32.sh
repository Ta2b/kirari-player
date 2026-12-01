#!/usr/bin/env bash
# Ablation à cache vide : même graphe/route que stock B, avgTiming 8 → 32.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
base="$root/build/chantier-nvidia/upgrade-11.5-20261130"
runtime="$base/runtime-exact"
stock="$base/gmfss-wheel-fresh-stock-b"
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
attempt=${1:-b}
[[ $attempt =~ ^[a-z]$ && $# -le 1 ]] || exit 64
out="$base/gmfss-wheel-cold-avg32-$attempt"
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
runner="$prior/trt_fusion_run-115"
compare="$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/fusion_compare.py"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
export PYTHONDONTWRITEBYTECODE=1

exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for program in kirari trtexec nvcc trt_fusion_run-; do
  code=0; pgrep -x "$program" >/dev/null || code=$?
  [[ $code == 1 ]] || exit 75
done
read -r avail < <(df -B1 --output=avail "$base" | tail -n1)
((avail >= 3 * 1024**3)) || exit 75
mkdir -- "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/run.exit"' EXIT
sha256sum --strict -c "$stock/runtime.sha256" > "$out/runtime-check.log"
printf '%s  %s\n' \
  76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e "$model" \
  4f7b4e955dabf29986abbfa9c13dd5640f5d6562658fa41c9a10c413f8dd6852 "$runner" \
  71528d3d1b5bc9d4e925611625b9cd8785fbc1938997f38f96b6a6fb4934fdff "$compare" \
  be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a /opt/cuda/lib64/libcudart.so.13 \
  | sha256sum --strict -c - >> "$out/runtime-check.log"
oracle="$prior/oracle/oracle.json"
{
  printf '%s  %s\n' \
    40020180e00a5c93aa4bf31fcfe007a08a84b5293c780d63d67ac34334e45de6 "$oracle" \
    69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca "$prior/oracle/out.f32" \
    1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6 "$prior/oracle/out-trt113.f16"
  jq -er --arg dir "$prior/fusion-inputs" '.inputs | to_entries[] | "\(.value.sha256)  \($dir)/\(.key).f16"' "$oracle"
} > "$out/oracle-input.sha256"
sha256sum --strict -c "$out/oracle-input.sha256" > "$out/oracle-input-check.log"
nvidia-smi -q > "$out/gpu-before.log"
export LD_LIBRARY_PATH="$runtime"
cli="$runtime/trtexec"
"$cli" --help > "$out/trtexec-help.log" 2>&1
rg -q -- '--avgTiming' "$out/trtexec-help.log"
[[ ! -e "$out/timing.cache" ]]
flags=("--onnx=$model" --device=0 --avgTiming=32 --skipInference
       --tilingOptimizationLevel=0 --profilingVerbosity=detailed "--timingCacheFile=$out/timing.cache")
printf '%q ' "$cli" "${flags[@]}" > "$out/command.base"
printf '\n' >> "$out/command.base"

LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-prewarm" \
  timeout -k 15s 15m "$cli" "${flags[@]}" "--exportLayerInfo=$out/prewarm.layers.json" \
  > "$out/prewarm.log" 2>&1
[[ -s "$out/timing.cache" ]]
sha256sum "$out/timing.cache" > "$out/cache-before-final.sha256"
cp --reflink=auto -- "$out/timing.cache" "$out/timing-before-final.cache"
(
  ulimit -f 65536
  LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-build" \
    timeout -k 15s 2m "$cli" "${flags[@]}" --errorOnTimingCacheMiss \
      "--saveEngine=$out/final.engine" "--exportLayerInfo=$out/final.layers.json"
) > "$out/final.log" 2>&1
[[ -s "$out/final.engine" && $(stat -c %s "$out/final.engine") -le 67108864 ]]
cache_rc=0
sha256sum --strict -c "$out/cache-before-final.sha256" > "$out/cache-after-final.log" 2>&1 || cache_rc=$?
printf '%s\n' "$cache_rc" > "$out/cache-after-final.exit"
# Si TensorRT a réécrit le fichier, conserver les deux octets de preuve et
# mesurer quand même la parité diagnostique. Ne pas transformer ce cas en vert.
sha256sum "$out/timing-before-final.cache" "$out/timing.cache" > "$out/caches.sha256"

for phase in prewarm final; do
  jq -e -S '{io: ."I/O Tensors", layers: .Layers}' "$out/$phase.layers.json" > "$out/$phase.signature.json"
done
cmp "$out/prewarm.signature.json" "$out/final.signature.json"
jq -e -S '."I/O Tensors"|sort_by(.Name)' "$stock/final.layers.json" > "$out/stock.io.json"
jq -e -S '."I/O Tensors"|sort_by(.Name)' "$out/final.layers.json" > "$out/final.io.json"
cmp "$out/stock.io.json" "$out/final.io.json"
jq -r '.Layers[]|[.LayerType,.Name,.TacticValue,.TacticName,
  ([.Inputs[]?,.Outputs[]?]|map(.Datatype // "?")|join(","))]|@tsv' \
  "$out/final.layers.json" > "$out/precision-tactics.tsv"

LD_LIBRARY_PATH="$runtime:/opt/cuda/lib64" LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-run" \
  timeout -k 10s 2m "$runner" "$out/final.engine" "$prior/fusion-inputs" "$out/out.f16" 0 stream \
  > "$out/infer.log" 2>&1
rg -q -F "calling init: $runtime/libnvinfer.so.11" "$out"/loader-run.*
sha256sum "$model" "$out/final.engine" "$out/final.layers.json" "$out/out.f16" > "$out/output.sha256"
nvidia-smi -q > "$out/gpu-after.log"
parity_rc=0
"$py" "$compare" --oracle "$prior/oracle/out.f32" --baseline "$prior/oracle/out-trt113.f16" \
  --candidate "$out/out.f16" --out "$out/compare.json" > "$out/compare.log" 2>&1 || parity_rc=$?
printf '%s\n' "$parity_rc" > "$out/compare.exit"
jq -c --argjson cache_unchanged "$((cache_rc == 0))" \
  '{parity: .valid, cache_unchanged: ($cache_unchanged == 1), psnr_db: .candidate.psnr_db}' "$out/compare.json"
((parity_rc == 0 && cache_rc == 0))
