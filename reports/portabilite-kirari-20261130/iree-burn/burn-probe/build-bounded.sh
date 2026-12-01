#!/usr/bin/env bash
# Construction uniquement CPU, scratch tmpfs dédié, délai maximal 240 s.
# L'exception 5 Gio exige le runner généré et le prévol mémoire libre.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
project="$(realpath "${4:-$here}")"
scratch="$(realpath "${1:?dossier /dev/shm/kirari-burn-* déjà créé}")"
backend="${2:-flex}"
limit_gib="${3:-2}"
case "$scratch" in /dev/shm/kirari-burn-*) ;; *) exit 2;; esac
offline=()
case "$project" in "$here") ;; "$(realpath "$here/../burn-generated-runner")")
  (cd "$here/../artifacts/burn-generated" && grep -E '  (temporalfix|span|rife)\.(rs|bpk)$' SHA256SUMS | sha256sum -c -)
  offline+=(--offline)
  ;; *) exit 2;; esac
case "$backend" in flex|vulkan) ;; *) exit 2;; esac
case "$limit_gib" in 2|3) ;; 5)
  test "$project" = "$(realpath "$here/../burn-generated-runner")" || exit 2
  mem_available_kib="$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)"
  tmpfs_free="$(df -B1 --output=avail /dev/shm | tail -1 | tr -d ' ')"
  printf 'Prévol MemAvailable=%s KiB, tmpfs_free=%s octets\n' "$mem_available_kib" "$tmpfs_free"
  test "$mem_available_kib" -gt $((8*1024*1024)) && test "$tmpfs_free" -gt $((6*1024*1024*1024)) || exit 2
  ;; *) exit 2;; esac
test -d "$scratch" && test "$(stat -c %u "$scratch")" -eq "$(id -u)"
mkdir -p "$scratch/cargo" "$scratch/target" "$scratch/tmp"
export CARGO_HOME="$scratch/cargo" CARGO_TARGET_DIR="$scratch/target" TMPDIR="$scratch/tmp"
export CARGO_BUILD_JOBS=1 CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_INCREMENTAL=false
margin_mib=32
if [ "$limit_gib" -eq 5 ]; then margin_mib=128; fi
limit=$((limit_gib*1024*1024*1024 - margin_mib*1024*1024))
locked=()
if [ -f "$project/Cargo.lock" ]; then locked+=(--locked); fi
timeout --signal=TERM --kill-after=8s 240s cargo build --manifest-path "$project/Cargo.toml" \
  --no-default-features --features "$backend" "${locked[@]}" "${offline[@]}" &
job=$!
while kill -0 "$job" 2>/dev/null; do
  # Les pages allouées (et non les tailles apparentes) représentent la RAM tmpfs.
  bytes="$(du -sB1 "$scratch" | cut -f1)"
  if [ "$bytes" -ge "$limit" ]; then
    echo "Arrêt : quota scratch atteint ($bytes octets)" >&2
    kill -TERM "$job" 2>/dev/null || true
    break
  fi
  if [ "$limit_gib" -eq 5 ] && [ "$(awk '$1=="MemAvailable:" {print $2}' /proc/meminfo)" -lt $((6*1024*1024)) ]; then
    echo "Arrêt : MemAvailable sous 6 Gio" >&2
    kill -TERM "$job" 2>/dev/null || true
    break
  fi
  sleep 1
done
set +e
wait "$job"
rc=$?
set -e
du -sh "$scratch"
exit "$rc"
