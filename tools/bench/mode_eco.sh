#!/usr/bin/env bash
# Mode éco du poste NVIDIA (CachyOS) pour les nuits confiées à l'agent : GPU plafonné en horloge et en puissance,
# processeur sans turbo et en économie d'énergie. Moins de watts, moins de bruit, et des horloges qui ne bougent
# plus sous charge, donc des écarts ABBA stables. Les temps absolus, eux, ne valent pas ceux du mode normal :
# toute promesse de temps réel se remesure en mode normal (docs/bancs.md).
#
#   sudo tools/bench/mode_eco.sh on [--sobre] [--sm=MHz] [--pl=W|min] [--cpu-max=MHz] [--cpu-w=W]
#   sudo tools/bench/mode_eco.sh off
#   tools/bench/mode_eco.sh status          # « eco … » ou « normal », lu par les bancs
#
# --sm : plafond d'horloge SM en MHz (plancher 210 : la carte redescend au repos). Assez bas pour que la carte
#   reste sous son plafond de puissance en charge pleine (déduit, à vérifier au premier essai avec « status ») :
#   le plafond ne sert que de garde-fou et ne fait pas varier l'horloge.
# --pl : plafond de puissance en W, relevé au minimum que la carte accepte (« min » : ce minimum).
# --cpu-max : plafond de fréquence du processeur en MHz ; --cpu-w : plafond PL1 (RAPL) en W.
# Par défaut (choix de Tatoub, décembre 2026 : bruit et chaleur au plus bas), le bridage le plus fort qui
#   fasse encore tourner les tests : SM ≤ 900 MHz, puissance au minimum de la
#   carte, processeur ≤ 2000 MHz et 35 W (le PL1 d'un i7-10700T). Plus silencieux, mais pas plus économe pour
#   un lot de travail donné : sous ~2 GHz, une Ada tourne déjà à sa tension plancher, sa consommation ne baisse
#   plus qu'avec la fréquence, et le reste du PC (~60 W) tourne d'autant plus longtemps. Les tests chronométrés
#   peuvent dépasser leur délai.
# --sobre : SM ≤ 1200 MHz, 150 W, processeur seulement sans turbo ; moins d'énergie par lot de travail.
# Ventilateurs : non pilotés. Le pilote Linux ne les règle que par nvidia-settings sous X avec Coolbits ; à
# ~150 W la courbe d'usine reste basse d'elle-même.
# L'état d'avant est gardé dans /run/kirari-eco (effacé au redémarrage, comme les réglages eux-mêmes).
set -euo pipefail

STATE=/run/kirari-eco
SM=900
PL=min
CPU_MAX=2000
CPU_W=35
RAPL=/sys/class/powercap/intel-rapl:0/constraint_0_power_limit_uw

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
  [ -r "$RAPL" ] && echo "processeur : PL1 $(($(cat "$RAPL") / 1000000)) W"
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
    [ -r "$RAPL" ] && echo "rapl=$(cat "$RAPL")"
  } >"$STATE/sauvegarde"
  for f in /sys/devices/system/cpu/cpu[0-9]*/cpufreq/scaling_max_freq; do
    [ -f "$f" ] && echo "$f:$(cat "$f")"
  done >"$STATE/plafonds-cpu"

  local min_pl
  min_pl="$(gpu_query power.min_limit)"
  min_pl="${min_pl%.*}"
  [ "$PL" = min ] && PL="$min_pl"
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

  if [ -n "$CPU_W" ]; then
    [ -w "$RAPL" ] || die "plafond RAPL indisponible ($RAPL)"
    echo $((CPU_W * 1000000)) >"$RAPL"
  fi

  echo "eco sm<=${SM}MHz pl=${PL}W cpu=sans-turbo${CPU_MAX:+,<=${CPU_MAX}MHz}${CPU_W:+,<=${CPU_W}W} depuis $(date -Is)" >"$STATE/mode"
  chmod 644 "$STATE"/*
  status
}

# --- Retour au mode normal ---

off() {
  need_root
  [ -f "$STATE/sauvegarde" ] || { echo "déjà en mode normal"; return 0; }
  local pm="" pl="" profil="" boost="" rapl=""
  while IFS='=' read -r k v; do
    case "$k" in pm) pm="$v" ;; pl) pl="$v" ;; profil) profil="$v" ;; boost) boost="$v" ;; rapl) rapl="$v" ;; esac
  done <"$STATE/sauvegarde"
  nvidia-smi -rgc >/dev/null || true
  [ -n "$pl" ] && { nvidia-smi -pl "$pl" >/dev/null || true; }
  [ "$pm" = Disabled ] && { nvidia-smi -pm 0 >/dev/null || true; }
  [ -n "$profil" ] && { powerprofilesctl set "$profil" || true; }
  [ -n "$rapl" ] && { echo "$rapl" >"$RAPL" || true; }
  [ -n "$boost" ] && echo "${boost##*:}" >"${boost%:*}"
  while IFS=':' read -r f v; do [ -f "$f" ] && echo "$v" >"$f"; done <"$STATE/plafonds-cpu"
  rm -rf "$STATE"
  status
}

cmd="${1:-status}"
shift || true
for arg in "$@"; do
  case "$arg" in
    --sobre) SM=1200; PL=150; CPU_MAX=""; CPU_W="" ;;
    --sm=*) SM="${arg#--sm=}" ;;
    --pl=*) PL="${arg#--pl=}" ;;
    --cpu-max=*) CPU_MAX="${arg#--cpu-max=}" ;;
    --cpu-w=*) CPU_W="${arg#--cpu-w=}" ;;
    *) die "option inconnue : $arg" ;;
  esac
done
case "$cmd" in
  on) on ;;
  off) off ;;
  status) status ;;
  *) die "on, off ou status" ;;
esac
