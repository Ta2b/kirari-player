#!/usr/bin/env bash
# Mode éco du poste NVIDIA (CachyOS) pour les nuits confiées à l'agent : GPU plafonné en horloge et en puissance,
# processeur sans turbo et en économie d'énergie. Moins de watts, moins de bruit, et des horloges qui ne bougent
# plus sous charge, donc des écarts ABBA stables. Les temps absolus, eux, ne valent pas ceux du mode normal :
# toute promesse de temps réel se remesure en mode normal (docs/bancs.md).
#
#   sudo tools/bench/mode_eco.sh on [--sm=1200] [--pl=150] [--cpu-max=MHz]
#   sudo tools/bench/mode_eco.sh off
#   tools/bench/mode_eco.sh status          # « eco … » ou « normal », lu par les bancs
#
# --sm : plafond d'horloge SM en MHz (plancher 210 : la carte redescend au repos). À 1200 MHz, une RTX 4070 Ti
#   reste sous 150 W en charge pleine (déduit de sa courbe tension/fréquence, à vérifier au premier essai avec
#   « status ») : le plafond de puissance ne sert que de garde-fou et ne fait pas varier l'horloge.
# --pl : plafond de puissance en W, relevé au minimum que la carte accepte.
# Ventilateurs : non pilotés. Le pilote Linux ne les règle que par nvidia-settings sous X avec Coolbits ; à
# ~150 W la courbe d'usine reste basse d'elle-même.
# L'état d'avant est gardé dans /run/kirari-eco (effacé au redémarrage, comme les réglages eux-mêmes).
set -euo pipefail

STATE=/run/kirari-eco
SM=1200
PL=150
CPU_MAX=""

die() { echo "mode_eco : $*" >&2; exit 1; }
need_root() { [ "$(id -u)" -eq 0 ] || die "à lancer avec sudo"; }

# --- Ce qu'on lit et rétablit ---

boost_file() {
  if [ -f /sys/devices/system/cpu/intel_pstate/no_turbo ]; then echo /sys/devices/system/cpu/intel_pstate/no_turbo
  elif [ -f /sys/devices/system/cpu/cpufreq/boost ]; then echo /sys/devices/system/cpu/cpufreq/boost
  fi
}

gpu_query() { nvidia-smi --query-gpu="$1" --format=csv,noheader,nounits | head -1 | tr -d ' '; }

status() {
  if [ -f "$STATE/mode" ]; then cat "$STATE/mode"; else echo normal; fi
  if command -v nvidia-smi >/dev/null; then
    echo "GPU : $(nvidia-smi --query-gpu=clocks.sm,clocks.mem,power.draw,power.limit,temperature.gpu,fan.speed \
      --format=csv,noheader 2>/dev/null || echo indisponible)"
  fi
  command -v powerprofilesctl >/dev/null && echo "profil : $(powerprofilesctl get 2>/dev/null || echo ?)"
  local b; b="$(boost_file)"
  [ -n "$b" ] && echo "turbo ($(basename "$b")) : $(cat "$b")"
  [ -r /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq ] &&
    echo "processeur : plafond $(($(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_max_freq) / 1000)) MHz"
  return 0
}

# --- Passage en mode éco ---

on() {
  need_root
  command -v nvidia-smi >/dev/null || die "nvidia-smi introuvable"
  [ -f "$STATE/mode" ] && die "déjà en mode éco ($(cat "$STATE/mode")) ; « off » d'abord"
  mkdir -p "$STATE"
  chmod 755 "$STATE"
  {
    echo "pm=$(gpu_query persistence_mode)"
    echo "pl=$(gpu_query power.limit)"
    command -v powerprofilesctl >/dev/null && echo "profil=$(powerprofilesctl get)"
    local b; b="$(boost_file)"
    [ -n "$b" ] && echo "boost=$b:$(cat "$b")"
  } >"$STATE/sauvegarde"
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq; do
    [ -f "$f" ] && echo "$f:$(cat "$f")"
  done >"$STATE/plafonds-cpu"

  local min_pl
  min_pl="$(gpu_query power.min_limit)"
  min_pl="${min_pl%.*}"
  [ -n "$min_pl" ] && [ "$PL" -lt "$min_pl" ] && PL="$min_pl"

  # Persistance : sans elle, le pilote peut oublier les plafonds quand plus aucun client ne tient la carte.
  nvidia-smi -pm 1 >/dev/null
  nvidia-smi -pl "$PL" >/dev/null || die "plafond de puissance $PL W refusé"
  nvidia-smi -lgc "210,$SM" >/dev/null || die "verrou d'horloge refusé"

  if command -v powerprofilesctl >/dev/null; then powerprofilesctl set power-saver || true; fi
  local b; b="$(boost_file)"
  case "$b" in
    */no_turbo) echo 1 >"$b" ;;
    */boost) echo 0 >"$b" ;;
  esac
  if [ -n "$CPU_MAX" ]; then
    for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq; do echo $((CPU_MAX * 1000)) >"$f"; done
  fi

  echo "eco sm<=${SM}MHz pl=${PL}W cpu=sans-turbo${CPU_MAX:+,<=${CPU_MAX}MHz} depuis $(date -Is)" >"$STATE/mode"
  chmod 644 "$STATE"/*
  status
}

# --- Retour au mode normal ---

off() {
  need_root
  [ -f "$STATE/sauvegarde" ] || { echo "déjà en mode normal"; return 0; }
  local pm="" pl="" profil="" boost=""
  while IFS='=' read -r k v; do
    case "$k" in pm) pm="$v" ;; pl) pl="$v" ;; profil) profil="$v" ;; boost) boost="$v" ;; esac
  done <"$STATE/sauvegarde"
  nvidia-smi -rgc >/dev/null || true
  [ -n "$pl" ] && { nvidia-smi -pl "$pl" >/dev/null || true; }
  [ "$pm" = Disabled ] && { nvidia-smi -pm 0 >/dev/null || true; }
  [ -n "$profil" ] && { powerprofilesctl set "$profil" || true; }
  [ -n "$boost" ] && echo "${boost##*:}" >"${boost%:*}"
  while IFS=':' read -r f v; do [ -f "$f" ] && echo "$v" >"$f"; done <"$STATE/plafonds-cpu"
  rm -rf "$STATE"
  status
}

cmd="${1:-status}"
shift || true
for arg in "$@"; do
  case "$arg" in
    --sm=*) SM="${arg#--sm=}" ;;
    --pl=*) PL="${arg#--pl=}" ;;
    --cpu-max=*) CPU_MAX="${arg#--cpu-max=}" ;;
    *) die "option inconnue : $arg" ;;
  esac
done
case "$cmd" in
  on) on ;;
  off) off ;;
  status) status ;;
  *) die "on, off ou status" ;;
esac
