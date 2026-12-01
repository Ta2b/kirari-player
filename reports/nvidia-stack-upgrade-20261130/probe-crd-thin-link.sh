#!/usr/bin/env bash
# Vérifie que l'archive mince remplace l'archive pleine dans le lien Ninja, sur les seuls objets stock.
# Seuls les journaux et l'archive mince privée persistent ; aucun module candidat n'est produit ici.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)
upgrade="$root/build/chantier-nvidia/upgrade-11.5-20261130"
stock="$upgrade/build"
out="$upgrade/crd-stock-thin-link-proof"
cache="$stock/CMakeCache.txt"
ninja=$(sed -n 's/^CMAKE_MAKE_PROGRAM:[^=]*=//p' "$cache")
archive=src/gpu/cuda/backend/libkirari_backend_tensorrt_kernels.a
module=src/gpu/cuda/backend/kirari_backend_tensorrt.so
linkdep=src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt.dir/link.d
thin="$out/${archive##*/}"
check="$out/${module##*/}"
[[ $# == 0 && -x "$ninja" && ! -e "$out" && ! -L "$out" ]]
bash "$root/reports/nvidia-stack-upgrade-20261130/config-build-crd.sh" --plan >/dev/null
avail=$(df -Pk "$upgrade" | awk 'NR==2 {print $4}')
(( avail >= 100 * 1024 ))
mkdir "$out"
export TMPDIR="$out"

raw=$("$ninja" -C "$stock" -t commands -s "$archive")
[[ $raw == *' && /usr/bin/ar qc '* && $raw == *' && /usr/bin/ranlib '* ]]
members=${raw#*' && /usr/bin/ar qc '}
members=${members%%' && /usr/bin/ranlib '*}
read -ra objects <<< "$members"
[[ ${objects[0]} == "$archive" && ${#objects[@]} -gt 2 ]]
objects=("${objects[@]:1}")
for i in "${!objects[@]}"; do
  [[ ${objects[i]} == src/gpu/cuda/backend/CMakeFiles/kirari_backend_tensorrt_kernels.dir/*.o ]]
  objects[i]="$stock/${objects[i]}"
  [[ -f ${objects[i]} && ! -L ${objects[i]} ]]
done
sha256sum "$cache" "$stock/build.ninja" "$stock/.ninja_deps" "$stock/.ninja_log" \
  "$stock/$archive" "$stock/$module" "${objects[@]}" > "$out/frozen.sha256"
printf '%q ' /usr/bin/ar qcsT "$thin" "${objects[@]}" > "$out/archive.cmd"
/usr/bin/ar qcsT "$thin" "${objects[@]}"
mapfile -t full_names < <(/usr/bin/ar t "$stock/$archive")
mapfile -t thin_paths < <(/usr/bin/ar t "$thin")
[[ ${#full_names[@]} == "${#thin_paths[@]}" && ${#thin_paths[@]} == "${#objects[@]}" ]]
for i in "${!objects[@]}"; do
  [[ ${full_names[i]} == "${thin_paths[i]##*/}" && ${thin_paths[i]} -ef ${objects[i]} ]]
done

raw=$("$ninja" -C "$stock" -t commands -s "$module")
[[ $raw == ': && /usr/bin/c++ '* && $raw != *$'\n'* && $raw == *' -shared '* && $raw == *'-Wl,--no-undefined '* ]]
cmd=${raw//"$linkdep"/"$out/link.d"}
cmd=${cmd//"$archive"/"$thin"}
cmd=${cmd//"$module"/"$check"}
printf '%s\n' "$cmd" > "$out/link.cmd"
trap '[[ ! -e $check ]] || unlink -- "$check"' EXIT
(cd "$stock"; bash -c "$cmd") 2>&1 | tee "$out/link.log"
sha256sum "$stock/$module" "$check" | tee "$out/modules.sha256"
cmp --silent "$stock/$module" "$check"
sha256sum -c --status "$out/frozen.sha256"
printf 'Stock: module bit-identique avec archive mince (%d objets).\n' "${#objects[@]}" | tee "$out/result.log"
