#!/usr/bin/env bash
# GPU bench of a branch against its base ("automatic GPU bench of PRs"): the player and the CUDA module built
# on both sides in one build tree, then
#   frames: a lossless export of the same clip by each side, reduced to a framemd5 (bit-identical or not);
#   time:   the playback of a clip under nsys, in ABBA, the total GPU time of the kernels of each pass.
# The report (markdown) gives both; it does not judge an intended drop in time nor an intended change of
# image. An export that fails or writes no frame makes the frames "not measured" and the script exit 1: an
# empty framemd5 on both sides would read as bit-identical. Two passes per side give a spread, not a verdict:
# a gain is "to confirm" under bench_summary.py's MIN_ROUNDS (5).
#
#   tools/bench/pr_bench.sh REF [BASE]        REF: branch, commit or pull/N/head; BASE: origin/main
#
# Variables: KIRARI_BENCH_TREE (git build tree, detached for each side), KIRARI_BENCH_BUILD (its CUDA Release
# build folder), KIRARI_BENCH_DATA (playback settings: play.toml, settings.toml), KIRARI_BENCH_CLIP (clip),
# KIRARI_BENCH_OUT (reports), KIRARI_BENCH_LOCK (GPU bench lock), LD_LIBRARY_PATH. Only one bench at a time on
# the card: every GPU run takes the lock.
set -euo pipefail
REF=${1:?usage: pr_bench.sh REF [BASE]}
BASE=${2:-origin/main}
TREE=${KIRARI_BENCH_TREE:?build tree}
BUILD=${KIRARI_BENCH_BUILD:-$TREE/build/linux-prefix-cuda-release}
DATA=${KIRARI_BENCH_DATA:?playback settings}
CLIP=${KIRARI_BENCH_CLIP:?clip}
LOCK=${KIRARI_BENCH_LOCK:-$HOME/kirari-reports/gpu-bench.lock}
NAME=$(echo "$REF" | tr '/:' '__')
OUT=${KIRARI_BENCH_OUT:-$HOME/kirari-reports/pr-bench}/$NAME
mkdir -p "$OUT"
APP=$BUILD/src/app
MOD=$BUILD/src/gpu/nvidia/kirari_backend_cuda.so

build() {  # build SIDE REF: builds REF and stores the player and the module in $OUT/SIDE
  local side=$1 ref=$2
  if [[ "$ref" == pull/* ]]; then
    git -C "$TREE" fetch -q origin "$ref"
    git -C "$TREE" checkout -q --detach FETCH_HEAD
  else
    git -C "$TREE" fetch -q origin
    git -C "$TREE" checkout -q --detach "$ref"
  fi
  git -C "$TREE" rev-parse --short HEAD > "$OUT/$side.sha"
  # The copies of a previous side are newer than the sources: without them, ninja does relink this side.
  rm -f "$APP/kirari" "$MOD"
  cmake --build "$BUILD" --target kirari kirari_backend_cuda -j 8 > "$OUT/$side.build.log" 2>&1
  mkdir -p "$OUT/$side"
  cp "$APP/kirari" "$OUT/$side/kirari"
  cp "$MOD" "$OUT/$side/kirari_backend_cuda.so"
}

install() {  # install SIDE: this side's player and module in their place in the build tree
  cp "$OUT/$1/kirari" "$APP/kirari"
  cp "$OUT/$1/kirari_backend_cuda.so" "$MOD"
}

data() {  # data TAG: a fresh copy of the settings (the player rewrites play.toml)
  rm -rf "$OUT/data-$1" && mkdir -p "$OUT/data-$1"
  find "$DATA" -maxdepth 1 -type f ! -name 'kirari.log*' ! -name 'resume.tsv*' -exec cp {} "$OUT/data-$1/" \;
}

images() {  # images SIDE: lossless export of the clip, reduced to its framemd5; false if not measured
  data "img-$1"
  rm -f "$OUT/$1.mkv" "$OUT/$1.framemd5"
  local exported=0
  flock "$LOCK" bash -c "$(declare -f install); OUT='$OUT' APP='$APP' MOD='$MOD' install $1 && \
    '$APP/kirari' --debug --data-dir='$OUT/data-img-$1' --mute --start=0 \
    --keys=1:export-lossless='$OUT/$1.mkv' '$CLIP' > '$OUT/img-$1.log' 2>&1" || exported=$?
  [ -s "$OUT/$1.mkv" ] && { ffmpeg -v error -i "$OUT/$1.mkv" -map 0:v -f framemd5 - || true; } \
    | { grep -v '^#' || true; } | awk -F, '{print $NF}' > "$OUT/$1.framemd5"
  rm -f "$OUT/$1.mkv"
  [ "$exported" -eq 0 ] && [ -s "$OUT/$1.framemd5" ]
}

timing() {  # timing SIDE TAG: playback under nsys, total GPU time of the kernels (ms)
  data "$2"
  rm -f "$OUT/$2.nsys-rep" "$OUT/${2}_cuda_gpu_kern_sum.csv"  # an earlier run's time is not this pass's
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
measured=1
images A || measured=0
images B || measured=0
if [ "$measured" -eq 1 ]; then
  same=$(cmp -s "$OUT/A.framemd5" "$OUT/B.framemd5" && echo yes || echo no)
  diff_frames=$(paste "$OUT/A.framemd5" "$OUT/B.framemd5" | awk '$1 != $2' | wc -l)
  frames="$same ($diff_frames different frames of $(wc -l < "$OUT/A.framemd5"))"
else
  frames="not measured: an export failed or wrote no frame (img-A.log, img-B.log)"
fi
a1=$(timing A A1); b1=$(timing B B1); b2=$(timing B B2); a2=$(timing A A2)
install A  # the tree goes back to the base
# Checked here, not in awk: gawk reads "nan" as 0 and halves that side's mean, mawk does not.
timed=1
for pass in "$a1" "$a2" "$b1" "$b2"; do
  [[ "$pass" =~ ^[1-9][0-9]*$ ]] || timed=0
done
{
  echo "# GPU bench: $REF ($(cat "$OUT/B.sha")) against $BASE ($(cat "$OUT/A.sha"))"
  echo
  echo "Clip: $(basename "$CLIP"). Settings: $(basename "$DATA")."
  echo
  echo "| | Base | Branch |"
  echo "|---|---|---|"
  echo "| Bit-identical frames | $frames | |"
  echo "| Kernel GPU time, ABBA (ms) | $a1, $a2 | $b1, $b2 |"
  # Two passes per side: the spread of each side next to the mean difference, never a verdict.
  if [ "$timed" -eq 1 ]; then
    awk -v a1="$a1" -v a2="$a2" -v b1="$b1" -v b2="$b2" 'function abs(x) { return x < 0 ? -x : x }
      BEGIN { a = (a1 + a2) / 2; b = (b1 + b2) / 2
        printf "| Mean difference | spread %.1f %% | %+.1f %% (spread %.1f %%), to confirm: 2 passes per side, under 5 |\n",
          100 * abs(a1 - a2) / a, 100 * (b - a) / a, 100 * abs(b1 - b2) / b }'
  else
    echo "| Mean difference | not measured (a pass gave no kernel time: A1.log, A2.log, B1.log, B2.log) | |"
  fi
} | tee "$OUT/report.md"
[ "$measured" -eq 1 ] && [ "$timed" -eq 1 ] || exit 1
