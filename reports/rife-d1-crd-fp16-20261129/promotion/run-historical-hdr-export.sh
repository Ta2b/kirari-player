#!/usr/bin/env bash
# B exclusivement la même recette que A ; restaure le verdict de banc après chaque campagne.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
scratch=/tmp/kirari-rife-verdict-v3.9Xrwaa
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
cd "$root"
cache=/tmp/kirari-rife-verdict-v3-rife425-seed-20261129/profil/.cache/kirari
stock="$cache/engines/rife-natif-c463857e0db2df9d.verdict"
candidate="$cache/engines/rife-natif-ad908aef831ed9ab.verdict"
# Valeur exacte de la recette stock du banc historique.
stock_sha=36d15eaead631e2efe6f35f4f23fe39d36ba3ecb2f14a95410a3db698b7afbd5
candidate_sha=50d0a5cd73842a64d19ae44b7bee42e628c00b72c10b9edcdd3eceba12730aa4
digest() { sha256sum "$1" | cut -d' ' -f1; }
[[ $(digest "$stock") == "$stock_sha" && $(digest "$candidate") == "$candidate_sha" ]]
guard() {
  local name rc
  for name in kirari trtexec nvcc; do
    rc=0; pgrep -x "$name" >/dev/null || rc=$?
    [[ $rc == 1 ]] || return 75
  done
}
install_copy() {
  local src=$1 dest=$2
  [[ -f $src && ! -e $dest.crd-ab-tmp ]]
  cp -- "$src" "$dest.crd-ab-tmp"
  mv -- "$dest.crd-ab-tmp" "$dest"
}
mkdir -p "$out"
cp -- "$candidate" "$out/candidate-original.verdict"
restore() {
  local rc=$?
  trap - EXIT
  (
    exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -x 9
    exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -x 8
    install_copy "$out/candidate-original.verdict" "$candidate"
    [[ $(digest "$candidate") == "$candidate_sha" ]]
  ) || exit 75
  exit "$rc"
}
trap restore EXIT
(
  exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
  exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
  guard
  install_copy "$stock" "$candidate"
)
[[ $(digest "$candidate") == "$stock_sha" ]]
py=/home/ta2b/.animejanai-tools/venv-gpu/bin/python
driver="$root/reports/rife-d1-crd-fp16-20261129/integration/chain_abba.py"
export_driver="$root/reports/rife-d1-crd-fp16-20261129/promotion/export_ab.py"
bin="$scratch/build/src/app/kirari"
models="$root/build/lecteur-zml/src/app/models"
video='/home/ta2b/Downloads/[MTBB] Shingeki no Kyojin S1 (BD 1080p)/[MTBB] Shingeki no Kyojin - 01v2 (BD 1080p) [0FE64CCD].mkv'
base=(--kirari "$bin" --models "$models" --video "$video" --private-cache "$cache" --model 425 --hz 165 --seconds 20 --start 220 --loss-jitter-per20s 2)
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1
# Le gain SDR à recette égale est déjà mesuré. HDR doit surtout ne pas régresser : deux cycles,
# p50/p95 <= +2 % chacun, porte pertes utilisateur <=2/20s et frais écartés stricte inchangés.
# Conserver le verdict strict d'amélioration du pilote et son code, même si HDR est seulement neutre.
rc=0
"$py" "$driver" "${base[@]}" --grade --system-hdr --require-hdr --out "$out/chain-hdr" > "$out/chain-hdr.log" 2>&1 || rc=$?
printf '%d\n' "$rc" > "$out/chain-hdr.exit"
[[ $rc == 0 || $rc == 1 ]]
jq -e '(.cycles|length)==2 and all(.cycles[]; .loss_gate and
  (.summary.B.median_ms <= 1.02*.summary.A.median_ms) and (.summary.B.p95_ms <= 1.02*.summary.A.p95_ms))' \
  "$out/chain-hdr/resultats.json" > "$out/chain-hdr-nonregression.json"
"$py" "$driver" "${base[@]}" --grade --system-hdr --require-hdr --trace --trace-arm B --out "$out/trace-B" > "$out/trace-B.log" 2>&1
export_args=(--kirari "$bin" --models "$models" --source "$root/build/chantier-nvidia/lot2-combine-export-20261128/source-cut.mkv"
  --private-cache "$cache" --model 425 --mode historical --verdict-a "$stock" --verdict-b "$candidate"
  --trace-proof "$out/trace-B/resultats.json" --out "$out/export")
"$py" "$export_driver" "${export_args[@]}" --validate-only > "$out/export-preflight.log" 2>&1
"$py" "$export_driver" "${export_args[@]}" --discard-verified > "$out/export.log" 2>&1
