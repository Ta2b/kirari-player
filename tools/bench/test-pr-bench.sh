#!/usr/bin/env bash
# pr_bench.sh without a GPU: git, cmake, flock, nsys, ffmpeg and the player are stand-ins in PATH. An export
# that fails must give "not measured" and exit 1, never "bit-identical" on two empty framemd5 files; two good
# exports give a verdict on the frames. A lost nsys pass gives no mean difference and exits 1 too. Run by rules.yml.
set -euo pipefail
here="$(cd "$(dirname "$0")" && pwd)"
work="$(mktemp -d)"
trap 'rm -rf "$work"' EXIT
fail() { echo "test-pr-bench: $*" >&2; exit 1; }

mkdir -p "$work/bin" "$work/tree" "$work/build/src/app" "$work/build/src/gpu/nvidia" "$work/data"
stub() { printf '#!/usr/bin/env bash\n%s\n' "$2" > "$work/bin/$1"; chmod +x "$work/bin/$1"; }
stub git 'case " $* " in *" rev-parse "*) echo abc1234;; esac; exit 0'
# The build "makes" a player that exports when KIRARI_FAKE_EXPORT=ok, and fails otherwise.
stub cmake 'b="$2"; printf "#!/usr/bin/env bash\nfor a in \"\$@\"; do case \$a in --keys=*export-lossless=*) out=\${a#*export-lossless=};; esac; done\n[ \"\$KIRARI_FAKE_EXPORT\" = ok ] || exit 3\n[ -z \"\${out:-}\" ] || printf frames > \"\$out\"\n" > "$b/src/app/kirari"; chmod +x "$b/src/app/kirari"; : > "$b/src/gpu/nvidia/kirari_backend_cuda.so"'
stub flock 'shift; exec "$@"'
stub nsys '[ "$1" = stats ] || exit 0; while [ $# -gt 1 ]; do [ "$1" = -o ] && o=$2; shift; done; [ "${o##*/}" != "${KIRARI_FAKE_LOST_PASS:-}" ] || exit 1; printf "Total Time (ns)\n1000000\n" > "${o}_cuda_gpu_kern_sum.csv"'
stub ffmpeg 'printf "#format\n0,0,0,1,6220800,d41d8cd98f00b204e9800998ecf8427e\n"'
: > "$work/clip.mkv"
run() {
  PATH="$work/bin:$PATH" KIRARI_BENCH_TREE="$work/tree" KIRARI_BENCH_BUILD="$work/build" \
    KIRARI_BENCH_DATA="$work/data" KIRARI_BENCH_CLIP="$work/clip.mkv" KIRARI_BENCH_OUT="$work/out" \
    KIRARI_BENCH_LOCK="$work/lock" bash "$here/pr_bench.sh" topic main
}

if out=$(KIRARI_FAKE_EXPORT=broken run 2>&1); then fail "a failed export exits 0: $out"; fi
grep -q "not measured" <<<"$out" || fail "a failed export is not reported as not measured: $out"
grep -q "| yes (" <<<"$out" && fail "a failed export reads as bit-identical: $out"
out=$(KIRARI_FAKE_EXPORT=ok run 2>&1) || fail "two good exports fail: $out"
grep -q "| yes (0 different frames of 1)" <<<"$out" || fail "two equal exports are not bit-identical: $out"
grep -q "to confirm" <<<"$out" || fail "two passes per side read as a verdict: $out"
if out=$(KIRARI_FAKE_EXPORT=ok KIRARI_FAKE_LOST_PASS=A1 run 2>&1); then fail "a lost nsys pass exits 0: $out"; fi
grep -q "| Mean difference | not measured" <<<"$out" || fail "a lost nsys pass still gives a difference: $out"
echo "test-pr-bench: an export or a pass that fails is not measured"
