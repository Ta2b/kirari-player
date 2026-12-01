#!/usr/bin/env bash
# Qualification du vrai backend raw, sans migration dans le cache utilisateur.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
cache="$build/tests/unit/backend_tensorrt/engines"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
runtime='11.3.0-headers-build99-cuda13050'
device='NVIDIA GeForce RTX 4070 Ti-sm8.9-734b8f770247bd1e82eb5a94bb031e31'
raw_sha=d49f72d015be669c1ba584a3ed3bd02b245414f8b13073841c3d625daab56ac2
seed="$root/reports/drba4k-plan-20261129/product/aji-timing-7ee0843189afc095.cache"
seed_sha=4545f14bbcbc5b7648ad5fa99ea38b8e81aac26be0f02f7c0abaad2a58c90ef2
digest() { sha256sum "$1" | cut -d' ' -f1; }
old=$(printf '%s\n%s' "$runtime" "$device" | sha256sum | cut -c1-16)
general=$(printf '%s\n%s\nraw-vendor:%s' "$runtime" "$device" "$raw_sha" | sha256sum | cut -c1-16)
classic=$(printf '%s\n%s\nDRBA4K classic 2\nraw-vendor:%s' "$runtime" "$device" "$raw_sha" | sha256sum | cut -c1-16)
[[ $old == 05582e8ec9ee3ff0 && $general == 0ce5e1c24ae49bda && $classic == 5bfbef6d06960c33 ]]
[[ -f $cache/aji-timing-$old.cache && -f $cache/aji-timing-$general.cache ]]
[[ $(digest "$seed") == "$seed_sha" && $(digest "$build/src/gpu/cuda/backend/trtexec") == "$raw_sha" ]]
plan="$cache/aji-v3-84a2ffe9e3be28796e16856c01e0be2b6450058a8491115d981d32aac50c3512.engine"
timing="$cache/aji-timing-$classic.cache"
[[ ! -e $timing && ! -e $plan && -f $plan.build.log ]]
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?
  [[ $rc == 1 ]] || exit 75
done
mkdir "$out"
cp -- "$plan.build.log" "$out/raw-cold-rejected.build.log"
cp -- "$seed" "$timing"
[[ $(digest "$timing") == "$seed_sha" ]]
printf '%s\n' "$timing" > "$out/seed-destination.txt"
sha256sum "$seed" "$timing" "$build/src/gpu/cuda/backend/kirari_backend_tensorrt.so" > "$out/identity-before.sha256"
rc=0
ctest --test-dir "$build" -R '^nvidia: kirari_backend_tensorrt_tests drba_fused$' -j1 -V --output-on-failure \
  --output-junit "$out/drba.xml" > "$out/drba.log" 2>&1 || rc=$?
printf '%d\n' "$rc" > "$out/drba.exit"
[[ $rc == 0 ]] || exit "$rc"
# Le test backend ne transmet pas son callback de journal au lecteur ; la publication du plan
# portable est postérieure à compact_check (builder.cpp), et l'Inspector doit être le témoin exact.
grep -Fq 'plan portable : kirari-prebuilt-v1-a3f3a6501773d729de5be3fe8cb595bd906a4804762bf9d76c59194ccb68e96e.engine' "$out/drba.log"
[[ -f $plan && -f $plan.sha256 && -f $plan.layers.json && $(stat -c %s "$plan") -le 24000000 ]]
[[ $(digest "$plan.layers.json") == 5d07b795cd6d218c3b35f0d3a29b82cccc55d991707de3666a4f4fcf53075084 ]]
read -r expected size stamp < "$plan.sha256"
[[ $(digest "$plan") == "$expected" && $(stat -c %s "$plan") == "$size" ]]
cp -- "$plan" "$plan.sha256" "$plan.layers.json" "$plan.build.log" "$timing" "$out/"
sha256sum "$out"/*.engine "$out"/*.cache "$out"/*.layers.json > "$out/artifacts.sha256"
