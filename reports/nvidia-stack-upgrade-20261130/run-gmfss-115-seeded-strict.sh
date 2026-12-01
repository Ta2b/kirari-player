#!/usr/bin/env bash
# Pile 11.5/CUDA 13.5 isolée : copie de la semence 11.5 verte, sans nouvelle tactique autorisée.
# Le cache original n'est jamais transmis au constructeur. Premier passage sans plan sur disque.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
runtime="$root/build/chantier-nvidia/upgrade-11.5-20261130/runtime-exact"
cli="$runtime/trtexec"
lock="$root/build/chantier-nvidia/upgrade-11.5-20261130/src/tools/release/nvidia-vendor/tensorrt-linux-x64.lock"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
oracle="$prior/oracle"
seed="$prior/trt115/warm.cache"
seed_sha=847dfd767c9dcb097cd8162a18c7c5bf7057c82bbce9f5ef93dc483495df30b4
reference_layers="$prior/trt115/warm.layers.json"
[[ $(sha256sum "$seed" | cut -d' ' -f1) == "$seed_sha" ]]
[[ $(stat -c '%s' "$seed") == 595513 ]]
[[ $(sha256sum "$reference_layers" | cut -d' ' -f1) == 99b7119ab794e92c769484179207c00d3c5813a0df20dc448933b681de18f8a4 ]]
[[ $(sha256sum "$cli" | cut -d' ' -f1) == af9ed937b357eef04f7ce050f2a89cb8689ff407dc820ccb8653c5192b8ebb85 ]]
[[ $(sha256sum "$model" | cut -d' ' -f1) == 76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e ]]
[[ $(sha256sum "$oracle/out.f32" | cut -d' ' -f1) == 69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca ]]
[[ $(sha256sum "$oracle/out-trt113.f16" | cut -d' ' -f1) == 1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6 ]]
[[ $(jq '.inputs|length' "$oracle/oracle.json") == 9 ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?; [[ $rc == 1 ]] || exit 75
done
mkdir -p "$out/infer"
python3 - "$lock" "$runtime" > "$out/runtime.sha256" <<'PY'
import hashlib,pathlib,sys,tomllib
lock,root=map(pathlib.Path,sys.argv[1:]); rows=[f for f in tomllib.loads(lock.read_text())['vendor_file'] if f.get('arch','') in ('','sm89')]
assert len(rows)==8
for f in rows:
 p=root/f['name']
 with p.open('rb') as stream: digest=hashlib.file_digest(stream,'sha256').hexdigest()
 assert p.stat().st_size==f['size'] and digest==f['sha256'],p
 print(digest,p)
PY
export LD_LIBRARY_PATH="$runtime"
cp --reflink=never -- "$seed" "$out/timing.cache"
[[ $(sha256sum "$out/timing.cache" | cut -d' ' -f1) == "$seed_sha" ]]
sha256sum "$seed" "$reference_layers" "$out/timing.cache" "$cli" "$model" "$runtime/libnvinfer.so.11" "$runtime/libnvrtc.so.13" > "$out/identity.sha256"
args=("--onnx=$model" --device=0 --stronglyTyped --skipInference --tilingOptimizationLevel=0 --profilingVerbosity=detailed --errorOnTimingCacheMiss "--timingCacheFile=$out/timing.cache")
env LD_DEBUG=libs LD_DEBUG_OUTPUT="$out/loader" "$cli" "${args[@]}" "--exportLayerInfo=$out/prewarm.layers.json" > "$out/prewarm.log" 2>&1
[[ -s $out/timing.cache ]]
# Le plan froid n'a pas été sérialisé ; empêcher qu'un défaut du second passage ne prenne plus de 64 Mio.
(ulimit -f 65536; "$cli" "${args[@]}" "--saveEngine=$out/final.engine" "--exportLayerInfo=$out/final.layers.json") > "$out/final.log" 2>&1
[[ -s $out/final.engine && -s $out/final.layers.json ]]
stat -c '%s' "$out/final.engine" > "$out/engine-size.txt"
[[ $(< "$out/engine-size.txt") -le 67108864 ]]
[[ $(sha256sum "$seed" | cut -d' ' -f1) == "$seed_sha" ]]
sha256sum "$out/timing.cache" "$out/prewarm.layers.json" "$out/final.layers.json" > "$out/after-build.sha256"
python3 - "$reference_layers" "$out/prewarm.layers.json" "$out/final.layers.json" > "$out/inspector-compare.json" <<'PY'
import json,sys
ref,pre,final=[json.load(open(p)) for p in sys.argv[1:]]
def signature(x):
    def ios(l,k):
        return [(t.get('Datatype'),t.get('Format'),t.get('Dimensions')) for t in l.get(k,[])]
    return [(l['Name'],l['LayerType'],l.get('TacticValue'),ios(l,'Inputs'),ios(l,'Outputs')) for l in x['Layers']]
a,b,c=map(signature,[ref,pre,final]); A={x[0]:x for x in a}; C={x[0]:x for x in c}
print(json.dumps({'reference_layers':len(a),'prewarm_layers':len(b),'final_layers':len(c),
    'prewarm_final_exact':pre==final,'reference_final_exact':ref==final,
    'prewarm_final_tactics_formats':b==c,'reference_final_tactics_formats':a==c,
    'common_names':len(A.keys()&C.keys()),
    'different_tactics_on_common_names':sum(A[k][1:3]!=C[k][1:3] for k in A.keys()&C.keys())},indent=2))
PY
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
[[ $(sha256sum "$seed" | cut -d' ' -f1) == "$seed_sha" ]]
# Même un plan numériquement vert mais de tactiques différentes n'est pas une reproduction exacte du cache seed.
[[ $(jq -r '.prewarm_final_tactics_formats and .reference_final_tactics_formats' "$out/inspector-compare.json") == true ]] || exit 66
exit "$rc"
