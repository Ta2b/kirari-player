#!/usr/bin/env bash
set -eu
if [[ $# != 2 ]]; then echo 'Usage: build.sh DOSSIER_ACPP DOSSIER_DE_SORTIE' >&2; exit 2; fi
here=$(cd "$(dirname "$0")" && pwd)
install=$(realpath "$1")
out=$(realpath -m "$2")
mkdir -p "$out"
flags=(--acpp-targets=generic -std=c++17 -O3)
# Une distribution Conda de Clang peut avoir été construite avec un sysroot différent.
if [[ -n ${SYCL_GCC_INSTALL_DIR:-} ]]; then
  flags+=(--sysroot=/ --target="$(gcc -dumpmachine)" --gcc-install-dir="$SYCL_GCC_INSTALL_DIR")
fi
export LD_LIBRARY_PATH="$install/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
if [[ -n ${SYCL_PROBE_MATRIX:-} ]]; then
  "$install/bin/acpp" "${flags[@]}" -fsyntax-only "$here/matrix_probe.cpp"
else
  "$install/bin/acpp" "${flags[@]}" "$here/c64.cpp" -o "$out/c64-sycl"
fi
