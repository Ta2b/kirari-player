#!/usr/bin/env bash
# Rejoue une mise à niveau locale sur les caches de tests uniquement. Aucun cache utilisateur touché.
set -euo pipefail
[[ $# == 2 && $1 == --local-authorized ]] || exit 64
root=/home/ta2b/Documents/Ultimate-Anime-VideoPlayer
build=/tmp/kirari-rife-verdict-v3.9Xrwaa/build
cache="$build/tests/unit/backend_tensorrt/engines"
out=$(realpath -m -- "$2")
[[ $out == "$root/build/chantier-nvidia/"* && ! -e $out ]]
old=aji-v3-0c7dc1cac7af116b5987221dc28f7dc11f4512492fcfdd32b81438e99a5da7e0.engine
raw=aji-v3-84a2ffe9e3be28796e16856c01e0be2b6450058a8491115d981d32aac50c3512.engine
timing=aji-timing-5bfbef6d06960c33.cache
files=("$raw" "$raw.sha256" "$raw.layers.json" "$raw.build.log" "$timing")
digest() { sha256sum "$1" | cut -d' ' -f1; }
exec 9</run/user/1000/kirari-banc-zml-1000.lock; flock -n -x 9
exec 8<"$root/build/chantier-nvidia/rtx.lock"; flock -n -x 8
for name in kirari trtexec nvcc; do
  rc=0; pgrep -x "$name" >/dev/null || rc=$?
  [[ $rc == 1 ]] || exit 75
done
mkdir "$out"
for file in "${files[@]}" "$old" "$old.sha256" "$old.layers.json"; do [[ -f $cache/$file && ! -L $cache/$file ]]; done
[[ $(digest "$cache/$raw") == 6fe39bbb385f40b58d7afd191100a079c770e240cd0a8f45a41dee3883d9a271 ]]
[[ $(digest "$cache/$old") == 3116195aa6e74b0430b6e2440e4738b5cdcc6b88db8b60f6d79cc60d43449092 ]]
sha256sum "$cache/$old" "$cache/$old.sha256" "$cache/$old.layers.json" > "$out/historical-before.sha256"
sha256sum "$cache/$raw" "$cache/$raw.sha256" "$cache/$raw.layers.json" "$cache/$timing" > "$out/raw-before.sha256"
hold=$(mktemp -d "$cache/.drba-raw-held.XXXXXX")
restore() {
  for file in "${files[@]}"; do
    if [[ -e $hold/$file ]]; then
      if [[ -e $cache/$file ]]; then mv -- "$cache/$file" "$out/unexpected-$file"; fi
      mv -- "$hold/$file" "$cache/$file"
    fi
  done
  rmdir "$hold"
}
trap restore EXIT
for file in "${files[@]}"; do mv -- "$cache/$file" "$hold/$file"; done
tests=(ctest --test-dir "$build" -R '^nvidia: kirari_backend_tensorrt_tests drba_fused$' -j1 -V --output-on-failure)
rc=0
"${tests[@]}" --output-junit "$out/legacy.xml" > "$out/legacy.log" 2>&1 || rc=$?
printf '%d\n' "$rc" > "$out/legacy.exit"
[[ $rc == 0 ]]
grep -Fq "moteur en cache $old" "$out/legacy.log"
for file in "${files[@]}"; do [[ ! -e $cache/$file ]]; done
sha256sum -c "$out/historical-before.sha256"
restore
trap - EXIT
sha256sum -c "$out/raw-before.sha256"
rc=0
"${tests[@]}" --output-junit "$out/raw-warm.xml" > "$out/raw-warm.log" 2>&1 || rc=$?
printf '%d\n' "$rc" > "$out/raw-warm.exit"
[[ $rc == 0 ]]
grep -Fq "moteur en cache $raw" "$out/raw-warm.log"
if grep -Fq "moteur en cache $old" "$out/raw-warm.log"; then exit 1; fi
sha256sum -c "$out/raw-before.sha256"
sha256sum -c "$out/historical-before.sha256"
