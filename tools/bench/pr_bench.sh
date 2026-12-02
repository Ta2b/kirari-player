#!/usr/bin/env bash
# Banc GPU d'une branche contre sa base (ADR 0017 §7, « banc GPU automatique des PR ») : le lecteur et le module
# TensorRT construits des deux côtés dans un même arbre de construction, puis
#   images : un export sans perte du même clip par chaque côté, réduit à un framemd5 (identiques au bit ou non) ;
#   temps  : la lecture d'un clip sous nsys, en ABBA, le temps GPU total des noyaux de chaque passe.
# Le rapport (markdown) dit les deux ; il ne juge pas une baisse de temps voulue ni un changement d'image voulu.
#
#   tools/bench/pr_bench.sh REF [BASE]        REF : branche, commit ou pull/N/head ; BASE : origin/main
#
# Variables : KIRARI_BENCH_TREE (arbre git de construction, détaché à chaque côté), KIRARI_BENCH_BUILD (son dossier
# de construction CUDA Release), KIRARI_BENCH_DATA (réglages de lecture : play.toml, settings.toml),
# KIRARI_BENCH_CLIP (clip), KIRARI_BENCH_OUT (rapports), KIRARI_BENCH_LOCK (verrou du banc GPU),
# LD_LIBRARY_PATH (TensorRT). Un seul banc à la fois sur la carte : tout lancement GPU prend le verrou.
set -euo pipefail
REF=${1:?usage: pr_bench.sh REF [BASE]}
BASE=${2:-origin/main}
TREE=${KIRARI_BENCH_TREE:?arbre de construction}
BUILD=${KIRARI_BENCH_BUILD:-$TREE/build/linux-prefix-cuda-release}
DATA=${KIRARI_BENCH_DATA:?réglages de lecture}
CLIP=${KIRARI_BENCH_CLIP:?clip}
LOCK=${KIRARI_BENCH_LOCK:-$HOME/kirari-reports/gpu-bench.lock}
NAME=$(echo "$REF" | tr '/:' '__')
OUT=${KIRARI_BENCH_OUT:-$HOME/kirari-reports/pr-bench}/$NAME
mkdir -p "$OUT"
APP=$BUILD/src/app
MOD=$BUILD/src/gpu/nvidia/kirari_backend_tensorrt.so

build() {  # build SIDE REF : construit REF et range le lecteur et le module dans $OUT/SIDE
  local side=$1 ref=$2
  if [[ "$ref" == pull/* ]]; then
    git -C "$TREE" fetch -q origin "$ref"
    git -C "$TREE" checkout -q --detach FETCH_HEAD
  else
    git -C "$TREE" fetch -q origin
    git -C "$TREE" checkout -q --detach "$ref"
  fi
  git -C "$TREE" rev-parse --short HEAD > "$OUT/$side.sha"
  # Les copies d'un côté précédent sont plus récentes que les sources : sans elles, ninja relie bien ce côté-ci.
  rm -f "$APP/kirari" "$MOD"
  cmake --build "$BUILD" --target kirari kirari_backend_tensorrt -j 8 > "$OUT/$side.build.log" 2>&1
  mkdir -p "$OUT/$side"
  cp "$APP/kirari" "$OUT/$side/kirari"
  cp "$MOD" "$OUT/$side/kirari_backend_tensorrt.so"
}

install() {  # install SIDE : le lecteur et le module de ce côté à leur place dans l'arbre de construction
  cp "$OUT/$1/kirari" "$APP/kirari"
  cp "$OUT/$1/kirari_backend_tensorrt.so" "$MOD"
}

data() {  # data TAG : une copie neuve des réglages (le lecteur réécrit play.toml)
  rm -rf "$OUT/data-$1" && mkdir -p "$OUT/data-$1"
  find "$DATA" -maxdepth 1 -type f ! -name 'kirari.log*' ! -name 'resume.tsv*' -exec cp {} "$OUT/data-$1/" \;
}

images() {  # images SIDE : export sans perte du clip, réduit à son framemd5
  data "img-$1"
  flock "$LOCK" bash -c "$(declare -f install); OUT='$OUT' APP='$APP' MOD='$MOD' install $1 && \
    '$APP/kirari' --debug --data-dir='$OUT/data-img-$1' --mute --start=0 \
    --keys=1:export-lossless='$OUT/$1.mkv' '$CLIP' > '$OUT/img-$1.log' 2>&1" || true
  ffmpeg -v error -i "$OUT/$1.mkv" -map 0:v -f framemd5 - | grep -v '^#' | awk -F, '{print $NF}' > "$OUT/$1.framemd5"
  rm -f "$OUT/$1.mkv"
}

timing() {  # timing SIDE TAG : lecture sous nsys, temps GPU total des noyaux (ms)
  data "$2"
  flock "$LOCK" bash -c "$(declare -f install); OUT='$OUT' APP='$APP' MOD='$MOD' install $1 && \
    nsys profile --trace=cuda --cuda-graph-trace=node -f true -o '$OUT/$2' '$APP/kirari' --debug \
    --data-dir='$OUT/data-$2' --mute --fullscreen --start=0 '$CLIP' > '$OUT/$2.log' 2>&1" || true
  nsys stats -q -r cuda_gpu_kern_sum -f csv -o "$OUT/$2" "$OUT/$2.nsys-rep" > /dev/null 2>&1 || true
  python3 - "$OUT/${2}_cuda_gpu_kern_sum.csv" <<'PY'
import csv, sys
try:
    rows = list(csv.DictReader(open(sys.argv[1])))
    print(f"{sum(float(r['Total Time (ns)']) for r in rows) / 1e6:.0f}")
except OSError:
    print("nan")
PY
}

build A "$BASE"
build B "$REF"
images A
images B
same=$(cmp -s "$OUT/A.framemd5" "$OUT/B.framemd5" && echo oui || echo non)
diff_frames=$(paste "$OUT/A.framemd5" "$OUT/B.framemd5" | awk '$1 != $2' | wc -l)
a1=$(timing A A1); b1=$(timing B B1); b2=$(timing B B2); a2=$(timing A A2)
install A  # l'arbre retrouve la base
{
  echo "# Banc GPU : $REF ($(cat "$OUT/B.sha")) contre $BASE ($(cat "$OUT/A.sha"))"
  echo
  echo "Clip : $(basename "$CLIP"). Réglages : $(basename "$DATA")."
  echo
  echo "| | Base | Branche |"
  echo "|---|---|---|"
  echo "| Images identiques au bit | $same ($diff_frames images différentes sur $(wc -l < "$OUT/A.framemd5")) | |"
  echo "| Temps GPU des noyaux, ABBA (ms) | $a1, $a2 | $b1, $b2 |"
  awk -v a1="$a1" -v a2="$a2" -v b1="$b1" -v b2="$b2" \
    'BEGIN { a = (a1 + a2) / 2; b = (b1 + b2) / 2; if (a > 0) printf "| Écart moyen | | %+.1f %% |\n", 100 * (b - a) / a }'
} | tee "$OUT/rapport.md"
