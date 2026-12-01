#!/usr/bin/env bash
# Vrai backend raw : fusion GMFSS exacte, cache privé vide, oracle indépendant déjà authentifié.
set -euo pipefail
[[ ( $# == 2 || $# == 3 ) && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
backend=$(realpath -- "${3:-$build/src/gpu/cuda/backend}")
[[ $backend == "$build/src/gpu/cuda/backend" || $backend == "$root/build/chantier-nvidia/pinned-runtime-fixture-20261130/runtime" ]]
if [[ $backend != "$build/src/gpu/cuda/backend" ]]; then
  manifest="$backend/../manifest.json"
  while IFS=$'\t' read -r name hash; do
    [[ $(sha256sum "$backend/$name" | cut -d' ' -f1) == "$hash" ]]
  done < <(jq -r '.files[]|[.name,.sha256]|@tsv' "$manifest")
fi
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
model=/tmp/kirari-gmfss-conv-cache-final-20261129/profil/.cache/kirari/modeles/gmfss_fortuna_union_fusion-1920x1152-t2-8b50ad681f7c32ec.onnx
prior=/tmp/kirari-gmfss-reuse-abba.KKBK3Q
oracle="$prior/oracle"
inputs="$prior/fusion-inputs"
[[ $(sha256sum "$model" | cut -d' ' -f1) == 76b14e6b8fc49cc12b914f82bc8accfbc5ff0abc684b902ec056e762c1320f9e ]]
[[ $(sha256sum "$backend/trtexec" | cut -d' ' -f1) == d49f72d015be669c1ba584a3ed3bd02b245414f8b13073841c3d625daab56ac2 ]]
[[ $(sha256sum "$oracle/out.f32" | cut -d' ' -f1) == 69742bfc1a3486dde0944d896c6c672a59000927f42f34f24b84c305132332ca ]]
[[ $(sha256sum "$oracle/out-trt113-prewarm-product.f16" | cut -d' ' -f1) == 569a94c578e56f7a6d62b64dd7132c12064d48b9cfa0f596e09e70661a62d2f8 ]]
[[ $(sha256sum "$oracle/out-trt113.f16" | cut -d' ' -f1) == 1e7db161aaa5bc7a3ff985a80fc95d35ad5833016193674d1f778f712387e7f6 ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?
  [[ $rc == 1 ]] || exit 75
done
mkdir -p "$out/cache" "$out/infer"
sha256sum "$backend/kirari_backend_tensorrt.so" "$backend/trtexec" "$model" > "$out/identity.sha256"
abi=$(rg -o 'KIRARI_BOUNDARY_HASH=[^ ]+' "$build/compile_commands.json" | sort -u)
[[ $abi == KIRARI_BOUNDARY_HASH=0xf0c8ed2b280f0543ULL ]]
g++ -std=c++23 -O2 -Wall -Wextra -Werror -Wno-missing-field-initializers "-D$abi" \
  -I /tmp/kirari-rife-verdict-v3.9Xrwaa/src/src \
  "$root/reports/nvidia-builder-direct-implementation-20261129/gmfss-raw-product.cpp" -ldl -o "$out/build-proof" > "$out/compile.log" 2>&1
env LD_LIBRARY_PATH="$backend" "$out/build-proof" "$backend/kirari_backend_tensorrt.so" "$out/cache" "$model" > "$out/build-cold.log" 2>&1
plan=$(sed -n 's/^ARTIFACT=//p' "$out/build-cold.log")
[[ $plan == "$out/cache/"*.engine && -f $plan && -f $plan.sha256 && -f $plan.layers.json ]]
[[ $(stat -c %s "$plan") -le 67108864 ]]
grep -Fq 'préchauffage sans écrire de moteur' "$plan.build.log"
read -r expected size stamp < "$plan.sha256"
[[ $(sha256sum "$plan" | cut -d' ' -f1) == "$expected" && $(stat -c %s "$plan") == "$size" ]]
input_spec=""
while IFS=$'\t' read -r name hash; do
  path="$inputs/$name.f16"
  [[ $(sha256sum "$path" | cut -d' ' -f1) == "$hash" ]]
  [[ -z $input_spec ]] || input_spec+=,
  input_spec+="$name:$path"
done < <(jq -r '.inputs|to_entries[]|[.key,.value.sha256]|@tsv' "$oracle/oracle.json")
printf '%s\n' "$input_spec" > "$out/input-spec.txt"
(
  cd "$out/infer"
  env LD_LIBRARY_PATH="$backend" "$backend/trtexec" "--loadEngine=$plan" "--loadInputs=$input_spec" \
    --warmUp=0 --duration=0 --iterations=1 --dumpRawBindingsToFile > "$out/infer.log" 2>&1
)
actual=("$out/infer/"*.output.*.raw)
[[ ${#actual[@]} == 1 && -f ${actual[0]} ]]
# Vérifier les copies de liaisons avant de retirer uniquement ces duplications de preuve.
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
for arm in cold warm; do
  if [[ $arm == cold ]]; then reference="$oracle/out-trt113-prewarm-product.f16"; else reference="$oracle/out-trt113.f16"; fi
  rc=0
  "$py" "$compare" --oracle "$oracle/out.f32" --baseline "$reference" --candidate "${actual[0]}" \
    --out "$out/compare-$arm.json" > "$out/compare-$arm.log" 2>&1 || rc=$?
  printf '%d\n' "$rc" > "$out/compare-$arm.exit"
done
# Le cold historique était déjà rouge sur la porte absolue 73 dB. Cette mesure séparée
# ne qualifie pas un plan : elle détecte seulement une nouvelle régression due au constructeur.
jq '. as $r | {historical_cold_nonregression:(
  all(range(0;3); $r.candidate.psnr_db[.] >= $r.baseline.psnr_db[.] - 0.25) and
  (.candidate.max_abs <= 1.10*.baseline.max_abs) and (.candidate.p99_abs <= 1.10*.baseline.p99_abs) and
  (.candidate.min >= 0 and .candidate.max <= 1)),
  strict_quality_gate:.valid, different_fp16_words}' \
  "$out/compare-cold.json" > "$out/cold-incremental.json"
sha256sum "$plan" "$plan.layers.json" "${actual[0]}" > "$out/output.sha256"
# Réutilisation du vrai plan à chaud sans nouveau lancement ; le verdict qualité reste distinct.
env LD_LIBRARY_PATH="$backend" "$out/build-proof" "$backend/kirari_backend_tensorrt.so" "$out/cache" "$model" > "$out/build-warm.log" 2>&1
grep -Fq 'REUSED=1' "$out/build-warm.log"
[[ $(sha256sum "$plan" | cut -d' ' -f1) == "$expected" ]]
