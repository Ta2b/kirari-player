#!/usr/bin/env bash
# Verdict numérique diagnostique du plan déjà construit, sans réécrire le cache modifié.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
base="$root/build/chantier-nvidia/upgrade-11.5-20261130"
built="$base/gmfss-wheel-cold-avg32-b"
runtime="$base/runtime-exact"
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
runner="$prior/trt_fusion_run-115"
compare="$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/fusion_compare.py"
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
plan="$built/final.engine"
out="$built/diagnostic-parity"
export PYTHONDONTWRITEBYTECODE=1

exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for program in kirari trtexec nvcc trt_fusion_run-; do
  code=0; pgrep -x "$program" >/dev/null || code=$?
  [[ $code == 1 ]] || exit 75
done
mkdir -- "$out"
trap 'rc=$?; printf "%s\n" "$rc" > "$out/run.exit"' EXIT
[[ $(<"$built/run.exit") == 1 ]]
rg -q 'timing.cache: FAILED$' "$built/cache-after-final.log"
rg -q 'errorOnTimingCacheMiss: Enabled' "$built/final.log"
rg -q '^&&&& PASSED TensorRT.trtexec.*\[b63\]' "$built/final.log"
cmp "$built/prewarm.layers.json" "$built/final.layers.json"
sha256sum --strict -c "$base/gmfss-wheel-fresh-stock-b/runtime.sha256" > "$out/check.log"
sha256sum --strict -c "$built/oracle-input.sha256" >> "$out/check.log"
printf '%s  %s\n' \
  865019ff380766541fd06e51b1f62df190dc173a4285e67d669ca9da1cf91065 "$plan" \
  4f7b4e955dabf29986abbfa9c13dd5640f5d6562658fa41c9a10c413f8dd6852 "$runner" \
  71528d3d1b5bc9d4e925611625b9cd8785fbc1938997f38f96b6a6fb4934fdff "$compare" \
  be114eaabb3f3251cf30b6e334be5e8c3cf1b12c0a11c17295a810dd83cc141a /opt/cuda/lib64/libcudart.so.13 \
  | sha256sum --strict -c - >> "$out/check.log"
for phase in "$base/gmfss-wheel-fresh-stock-b/final.layers.json" "$built/final.layers.json"; do
  jq -e -S '."I/O Tensors"|sort_by(.Name)' "$phase"
done > "$out/bindings.jsonseq"
jq -es 'length == 2 and .[0] == .[1]' "$out/bindings.jsonseq" > "$out/bindings.equal"
jq -r '.Layers[]|[.LayerType,.Name,.TacticValue,.TacticName,
  ([.Inputs[]?,.Outputs[]?]|map(.Datatype // "?")|join(","))]|@tsv' \
  "$built/final.layers.json" > "$out/precision-tactics.tsv"

LD_LIBRARY_PATH="$runtime:/opt/cuda/lib64" LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader-run" \
  timeout -k 10s 2m "$runner" "$plan" "$prior/fusion-inputs" "$out/out.f16" 0 stream \
  > "$out/infer.log" 2>&1
rg -q -F "calling init: $runtime/libnvinfer.so.11" "$out"/loader-run.*
sha256sum "$plan" "$built/final.layers.json" "$out/out.f16" > "$out/output.sha256"
rc=0
"$py" "$compare" --oracle "$prior/oracle/out.f32" --baseline "$prior/oracle/out-trt113.f16" \
  --candidate "$out/out.f16" --out "$out/compare.json" > "$out/compare.log" 2>&1 || rc=$?
printf '%s\n' "$rc" > "$out/compare.exit"
jq -e -c '{valid, psnr_db: .candidate.psnr_db, max_abs: .candidate.max_abs, p99_abs: .candidate.p99_abs}' "$out/compare.json"
