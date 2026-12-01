#!/usr/bin/env bash
# Relie uniquement le lanceur choisi à des objets CUDA déjà construits, sans utiliser la carte.
set -euo pipefail

here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
root=$(cd -- "$here/../../../.." && pwd)
u="$root/build/chantier-nvidia/upgrade-11.5-20261130"
a="$u/crd-targeted-build/crd-rife_native_glue.cu.o"
b="$u/rife-D1-staged-reader-20261130/rife_native_glue.cu.o"
weights="$u/crd-closure-build/objects/rife_native_weights.cu.o"
if ! sha256sum --check --status <<EOF
6abf650a8906a184c5e5b9871c6ac6eeeda2c0b891e6691c94bb12b5875d5841  $a
53ba53ceaf29a32393f02ee642ef8e278d2e05833994143af559a2ab4cbd0d32  $b
fa2d8cb953baed1699c6bf5bcf3bddfbf4bd6ff583bf0913e0430f37f47fe819  $weights
EOF
then
  printf '%s\n' 'Objet A, B ou emballeur de poids absent ou d’une autre campagne : refus.' >&2
  exit 1
fi

src="$here/probe.cu"
links=("$weights")
if [[ ${2:-parite} == banc ]]; then
  pick="$u/crd-closure-build/objects/rife_native_pick.cu.o"
  finish="$u/crd-closure-build/objects/rife_native_finish.cu.o"
  if ! sha256sum --check --status <<EOF
f840e91581cd9756f3404cd398826190655f1a6d0b8fae9256d06d3ea4fdeb10  $pick
0b970d562a65ca339386724ffa8b984b324c6bc6761197e97cc1cb48a22a1fbf  $finish
EOF
  then
    printf '%s\n' 'Objet convolution ou fin absent ou d’une autre campagne : refus.' >&2
    exit 1
  fi
  src="$here/benchmark.cu"
  links+=("$pick" "$finish" -lcrypto)
elif [[ ${2:-parite} != parite ]]; then
  printf '%s\n' 'Usage : build.sh [parent-sortie] [parite|banc]' >&2
  exit 1
fi

out=$(mktemp -d -- "${1:-/tmp}/kirari-rife-micro.XXXXXX")
/opt/cuda/bin/nvcc -std=c++20 -O2 -arch=sm_89 -Xcompiler=-Wall,-Wextra,-Werror \
  -I"$u/crd-src/src" -c "$src" -o "$out/probe.o"
for arm in A B; do
  if [[ $arm == A ]]; then glue=$a; else glue=$b; fi
  g++ "$out/probe.o" "${links[@]}" "$glue" -L/opt/cuda/lib64 -Wl,-rpath,/opt/cuda/lib64 -lcudart -o "$out/$arm"
done
printf '%s\n' "$out"
