#!/usr/bin/env bash
# Pile 11.5/CUDA 13.5 isolée : même fusion et oracle authentifiés que le témoin raw 11.3.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
sdk="$root/build/chantier-nvidia/trt-11.5-candidat/TensorRT-11.5.0.63"
cli="$sdk/../raw-deb/trtexec"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
oracle="$prior/oracle"
[[ $(sha256sum "$cli" | cut -d' ' -f1) == af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85 ]]
[[ $(sha256sum "$model" | cut -d' ' -f1) == 76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e ]]
[[ $(sha256sum "$oracle/out.f32" | cut -d' ' -f1) == 69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca ]]
[[ $(sha256sum "$oracle/out-trt113.f16" | cut -d' ' -f1) == 1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6 ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?; [[ $rc == 1 ]] || exit 75
done
mkdir -p "$out/infer"
export LD_LIBRARY_PATH="$sdk/lib:/opt/cuda/lib64"
sha256sum "$cli" "$model" "$sdk/lib/libnvinfer.so.11.5.0" /opt/cuda/lib64/libnvrtc.so.13.5.37 /opt/cuda/lib64/libnvJitLink.so.13.5.37 > "$out/identity.sha256"
args=("--onnx=$model" --device=0 --stronglyTyped --skipInference --tilingOptimizationLevel=0 --profilingVerbosity=detailed "--timingCacheFile=$out/timing.cache")
env LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader" "$cli" "${args[@]}" "--exportLayerInfo=$out/prewarm.layers.json" > "$out/prewarm.log" 2>&1
[[ -s $out/timing.cache ]]
"$cli" "${args[@]}" "--saveEngine=$out/final.engine" "--exportLayerInfo=$out/final.layers.json" > "$out/final.log" 2>&1
[[ -s $out/final.engine && -s $out/final.layers.json ]]
stat -c '%s' "$out/final.engine" > "$out/engine-size.txt"
input_spec=""
while IFS=$'\t' read -r name hash; do
  path="$prior/fusion-inputs/$name.f16"
  [[ $(sha256sum "$path" | cut -d' ' -f1) == "$hash" ]]
  [[ -z $input_spec ]] || input_spec+=,
  input_spec+="$name:$path"
done < <(jq -r '.inputs|to_entries[]|[.key,.value.sha256]|@tsv' "$oracle/oracle.json")
(cd "$out/infer"; "$cli" "--loadEngine=$out/final.engine" "--loadInputs=$input_spec" --warmUp=0 --duration=0 --iterations=1 --dumpRawBindingsToFile > "$out/infer.log" 2>&1)
actual=("$out/infer/"*.output.*.raw)
[[ ${#actual[@]} == 1 && -f ${actual[0]} ]]
python3 - "$oracle/oracle.json" "$out/infer" <<'PY'
import hashlib,json,pathlib,sys
manifest=json.load(open(sys.argv[1])); d=pathlib.Path(sys.argv[2]); paths=list(d.glob('*.input.*.raw'))
def sha(p):
    with p.open('rb') as f: return hashlib.file_digest(f,'sha256').hexdigest()
assert len(paths)==9 and sorted(map(sha,paths))==sorted(x['sha256'] for x in manifest['inputs'].values())
for p in paths: p.unlink()
PY
py=/home/ta2b/.local/share/kirari-nvidia-tools/venv/bin/python
compare="$root/build/chantier-nvidia/gmfss-fusion-oracle-20261129/fusion_compare.py"
rc=0
"$py" "$compare" --oracle "$oracle/out.f32" --baseline "$oracle/out-trt113.f16" --candidate "${actual[0]}" --out "$out/compare.json" > "$out/compare.log" 2>&1 || rc=$?
printf '%d\n' "$rc" > "$out/compare.exit"
sha256sum "$out/final.engine" "$out/final.layers.json" "${actual[0]}" > "$out/output.sha256"
if [[ $(< "$out/engine-size.txt") -gt 67108864 ]]; then exit 65; fi
exit "$rc"
