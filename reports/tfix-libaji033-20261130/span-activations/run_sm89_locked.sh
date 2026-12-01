#!/usr/bin/env bash
# Le créneau GPU appartient à l'orchestrateur ; CPU-only ne consulte jamais le pilote.
set -euo pipefail
usage() {
  echo 'usage : bash run_sm89_locked.sh --cpu-only BUILD NOM | --local-authorized BUILD NOM {smoke|qualify}' >&2
  exit 64
}
[[ $# == 3 || $# == 4 ]] || usage
mode=$1
case "$mode:$#" in
  --cpu-only:3) phase=cpu ;;
  --local-authorized:4) phase=$4; [[ $phase == smoke || $phase == qualify ]] || usage ;;
  *) usage ;;
esac
kit=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
repo=$(realpath -e "$kit/../../..")
build=$(realpath -e -- "$2")
[[ $build == /tmp/kirari-span-alias-sm89.* && $(dirname -- "$build") == /tmp ]]
[[ $3 =~ ^[a-zA-Z0-9][a-zA-Z0-9.-]{0,38}$ ]]
out="$kit/$phase-$3"
[[ ! -e $out && ! -L $out ]]
run="$build/kirari_span_fp8_run"
oracle="$build/tools/bench/span_native/justesse_cpu.py"
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
weights="$repo/build/lecteur-zml/src/app/models/onnx"
balanced="$weights/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
performance="$weights/2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
sharp="$weights/2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
nia="$repo/build/chantier-nvidia/nvof-nia7-grillage-lateral-20261128/source-endpoints-20261128/off-001.ppm"
positive=/home/ta2b/ajp-work/rendus-pause/clip-960.mkv
fp8="$repo/build/chantier-nvidia/release-stable-fp8-derived-20261129/2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-fp8c-b308e93c3dda3c4f.span8"
[[ $(<"$build/source.txt") == 6a7fe551b8b9d149272efc0d48335818050f08fb ]]
(cd -- "$build" && sha256sum --strict --check build.sha256)
printf '%s  %s\n' \
  b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c "$balanced" \
  7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716 "$performance" \
  72246eded3aab52f8d1a71613c0a1d900734b358d1820b62eb36f1ed376e1cf4 "$sharp" \
  42ec72e3c8d06d7fc57fbaf55d3990a72825673d7c48cecc741de031bfbfb98d "$nia" \
  898a797dc499335603ae31392c10f6ebe69b03b1078b2c4ec4e238115e7955dc "$positive" \
  9a70c48604eb925b99743bde994f0738228d67c4c4971d5abb0acf8c49878632 "$fp8" |
  sha256sum --strict --check -
[[ -x $run && -x $py ]]
if [[ $phase != cpu ]]; then
  exec 9</run/user/1000/kirari-banc-zml-1000.lock
  flock -n -x 9
  exec 8<"$repo/build/chantier-nvidia/rtx.lock"
  flock -n -x 8
  capability=$(nvidia-smi --query-gpu=compute_cap --format=csv,noheader,nounits)
  [[ $capability == 8.9 ]]
  compute_pids=$(nvidia-smi --query-compute-apps=pid --format=csv,noheader,nounits)
  if [[ -n $compute_pids ]]; then
    printf 'Prévol GPU : contextes compute présents, essai non lancé :\n%s\n' "$compute_pids" >&2
    exit 75
  fi
  # Éviter les surcharges héritées du shell et choisir l'unique carte contrôlée ci-dessus.
  unset KIRARI_AB_SPAN_L1_INPUT
  export CUDA_VISIBLE_DEVICES=0
fi
(( $(df -Pk /tmp | awk 'NR==2 {print $4}') >= 131072 ))
mkdir -- "$out"
tmp=$(mktemp -d /tmp/kirari-span-alias-input.XXXXXX)
input="$tmp/input.f32"
cleanup() {
  rm -f -- "$input"
  rmdir -- "$tmp"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
cp -- "$build"/{source.txt,build.sha256,bench.patch,versions.txt,A.ptxas.log,B.ptxas.log,A.resources,B.resources,A.sm89-sass.sha256,B.sm89-sass.sha256} "$out"
sha256sum "$kit"/{make_alias_bench_patch.py,check_alias_bench.py,prepare_fixture.py,run_sm89_locked.sh} > "$out/tools.sha256"
ffmpeg -version > "$out/ffmpeg-version.txt"

fixture() {
  local id=$1 h=$2 w=$3
  shift 3
  timeout -k 5s 180s "$py" -B "$kit/prepare_fixture.py" "$h" "$w" "$input" "$@" > "$out/fixture-$id.json"
}

negative() {
  local id=$1 model=$2 reason=$3 result=0
  shift 3
  KIRARI_AB_SPAN_GATE_CAT=0 timeout -k 5s 30s "$run" "$model" 2 2 "$input" /dev/null \
    --alias-output-f16 "$@" > "$out/reject-$id.log" 2>&1 || result=$?
  [[ $result == 2 ]] && rg -Fq -- "$reason" "$out/reject-$id.log"
}

if [[ $phase == cpu ]]; then
  fixture minimum 2 2
  # Ces trois contrôles s'arrêtent avant cudaGetDeviceProperties dans main().
  rejection='microbanc : --fp16, dense natif, sommes f16'
  negative wino "$balanced" "$rejection" --fp16 --alias-workspace alias --winograd
  negative f32 "$balanced" "$rejection" --fp16 --alias-workspace alias --acc32
  negative fp8 "$fp8" "$rejection" --alias-workspace alias
  fixture mire 34 62 --oracle "$oracle" --model "$balanced"
  fixture nia-mini 34 62 --video "$nia" --pts 0 --oracle "$oracle" --model "$balanced"
  fixture positive-mini 34 62 --video "$positive" --pts 6 --oracle "$oracle" --model "$balanced"
  fixture sharp-mini 34 62 --oracle "$oracle" --model "$sharp"
  fixture performance-mini 34 62 --oracle "$oracle" --model "$performance"
  fixture nia 1080 1920 --video "$nia" --pts 0
  fixture positive 1080 1920 --video "$positive" --pts 6
  printf '%s\n' "$out"
  exit 0
fi

telemetry() {
  nvidia-smi --query-gpu=timestamp,name,driver_version,compute_cap,temperature.gpu,power.draw,clocks.sm,memory.used \
    --format=csv,noheader,nounits >> "$out/gpu.csv"
}
telemetry
check() {
  local kind=$1 id=$2 model=$3 h=$4 w=$5 c=$6 fuse=$7 route=$8
  shift 8
  telemetry
  KIRARI_AB_SPAN_GATE_CAT=$fuse timeout -k 10s 360s "$py" -B "$kit/check_alias_bench.py" \
    "$kind" "$run" "$model" "$h" "$w" "$c" "$input" "$out/$id" --route "$route" "$@" |
    tee "$out/$id.jsonl"
  telemetry
}
sanitize() {
  local id=$1 h=$2 w=$3 fuse=$4 route=$5
  shift 5
  local buffer tool status failed
  for tool in memcheck initcheck racecheck synccheck; do
    failed=0
    for buffer in separate alias; do
      status=0
      KIRARI_AB_SPAN_GATE_CAT=$fuse timeout -k 10s 300s compute-sanitizer --tool "$tool" --error-exitcode 97 \
        "$run" "$balanced" "$h" "$w" "$input" /dev/null --fp16 --alias-workspace "$buffer" \
        --alias-output-f16 "$route" "$@" > "$out/$id-$buffer-$tool.log" 2>&1 || status=$?
      printf '%s %s %s %d\n' "$id" "$buffer" "$tool" "$status" >> "$out/sanitize-status.txt"
      [[ $status == 0 ]] || failed=$status
    done
    [[ $failed == 0 ]] || return "$failed"
  done
}

fixture minimum 2 2
negative compact-no-ring "$balanced" "n'a pas activé l'anneau compact" --fp16 --alias-workspace compact --band 0
negative compact-vertical "$balanced" 'dense FP16 sommes f16' --fp16 --alias-workspace compact --winograd-vertical
check parity tiny-direct "$balanced" 2 2 64 0 direct --expect-fused 0 --band 0
check parity tiny-vertical "$balanced" 2 2 64 0 vertical --expect-fused 0 --band 0
sanitize sanitize-minimal 2 2 0 --no-winograd --band 0
fixture odd-half 34 62
check parity partial-direct "$balanced" 34 62 64 0 direct --expect-fused 0 --band 3 --cpu-oracle "$oracle"
check parity partial-vertical "$balanced" 34 62 64 0 vertical --expect-fused 0 --band 3
sanitize sanitize-partial-direct 34 62 0 --no-winograd --band 3
sanitize sanitize-partial-vertical 34 62 0 --winograd-vertical --band 3

fixture positive 1080 1920 --video "$positive" --pts 6
check parity full-positive-unrolled "$balanced" 1080 1920 64 1 vertical-unrolled --expect-fused 1
check parity full-positive-c2 "$sharp" 1080 1920 48 1 vertical-c2-direct --expect-fused 1
if [[ $phase == smoke ]]; then
  printf '%s\n' 'Smoke terminé ; aucun chrono de comparaison, aucune promotion.' "$out"
  exit 0
fi
check parity full-positive-unrolled-unfused "$balanced" 1080 1920 64 0 vertical-unrolled --expect-fused 0
check parity full-positive-direct-fused "$balanced" 1080 1920 64 1 direct --expect-fused 1
check parity full-positive-c48-direct-relu "$performance" 1080 1920 48 1 vertical-direct-relu --expect-fused 1
sanitize sanitize-full-unrolled 1080 1920 1 --winograd-vertical-unrolled
fixture nia 1080 1920 --video "$nia" --pts 0
check parity full-nia "$balanced" 1080 1920 64 0 direct --expect-fused 0 --cpu-oracle "$oracle"
fixture positive-oracle 1080 1920 --video "$positive" --pts 6
check parity full-positive-oracle "$balanced" 1080 1920 64 0 direct --expect-fused 0 --cpu-oracle "$oracle"
fixture odd-half-large 290 1826
for band in 1 31 127 128 0; do
  check parity "band-$band" "$balanced" 290 1826 64 0 direct --expect-fused 0 --band "$band"
done
fixture timing 1080 1920 --video "$positive" --pts 6
check compact-parity compact-parity "$balanced" 1080 1920 64 0 direct --expect-fused 0 --shared off --band 32
for config in '64 0 direct 0' '64 1 vertical-unrolled 1' '48 1 vertical-c2-direct 1' '48 1 vertical-direct-relu 1'; do
  read -r c fuse route expect <<< "$config"
  m=$balanced
  [[ $route != vertical-c2-direct ]] || m=$sharp
  [[ $route != vertical-direct-relu ]] || m=$performance
  tag="time-$c-$route"
  check abba "$tag" "$m" 1080 1920 "$c" "$fuse" "$route" --expect-fused "$expect" --rounds 5 --samples 300
  "$py" -B -c 'import json,sys; sys.exit(not json.loads(open(sys.argv[1]).readlines()[-1])["porte_locale_alias"])' \
    "$out/$tag.jsonl"
done
check compact time-compact "$balanced" 1080 1920 64 0 direct --expect-fused 0 --shared off --band 32 \
  --rounds 5 --samples 300
printf '%s\n' 'Porte locale seulement ; chaîne et pression mémoire restent à qualifier.' "$out"
