#!/bin/bash
# Enquête fluidité : captures en une passe (PC de Tatoub, 30 min). Une lecture par ligne, 20 s, réglages de Tatoub copiés.
set -u
E=$HOME/kirari-reports/enquete; cd "$E"
APP=$HOME/kirari/wt/lower/build/linux-prefix-cuda-release/src/app/kirari
CUDA=$HOME/kirari/wt/lower/build/linux-prefix-cuda-release/src/app/kirari_backend_cuda.so
BASE=$HOME/kirari-reports/oped/d-komi10   # play.toml/user.toml/settings.toml de Tatoub, Discord coupé
KOMI="/home/ta2b/Downloads/[Erai-raws] Komi-san wa Komyushou Desu - 01 ~ 12 (REPACK) [1080p NF WEB-DL AVC AAC][MultiSub]/[Erai-raws] Komi-san wa Komyushou Desu - 01 [1080p NF WEB-DL AVC AAC][MultiSub][BA572919].mkv"
MOUV=$HOME/kirari/clips/rezero-mouvement.mkv
log() { echo "[$(date +%H:%M:%S)] $*" | tee -a "$E/journal.txt"; }
prep() { local d=$E/d-$1; rm -rf "$d"; mkdir -p "$d"; cp $BASE/{play.toml,user.toml,settings.toml} "$d/"; shift; for s in "$@"; do sed -i "$s" "$d/play.toml"; done; }
smi() { nvidia-smi --query-gpu=timestamp,clocks.gr,clocks.mem,power.draw,utilization.gpu,temperature.gpu,pstate --format=csv -lms 200 > "$E/$1.smi.csv" 2>/dev/null & SMI=$!; }
run() { # TAG FICHIER DEBUT [options...]
  local tag=$1 file=$2 start=$3; shift 3
  smi $tag
  timeout ${TMO:-180} "$APP" --debug --data-dir=$E/d-$tag --mute --fullscreen --start=$start --seconds=${SECS:-20} --stats=$E/$tag.stats "$@" "$file" > $E/$tag.log 2>&1
  kill $SMI 2>/dev/null; wait $SMI 2>/dev/null
  log "$tag : $(grep -a 'fin :' $E/$tag.log | grep -o '[0-9]* images neuves, [0-9]* présentations, [0-9]* sautées, [0-9]* manquées') | $(grep -a 'cadence haute' $E/$tag.log | grep -o 'pertes de l.affichage [0-9]*.*pertes du GPU [0-9]*' ) | $(grep -a -o 'en mouvement[^;]*' $E/$tag.log | head -1)"
}
log "début ; $(nvidia-smi --query-gpu=name,driver_version --format=csv,noheader) ; noyau $(uname -r) ; gouverneur $(cat /sys/devices/system/cpu/cpu0/cpufreq/scaling_governor)"
# 1. La présentation seule
prep p0 ; run p0 "$KOMI" 300 --no-upscale --rife=0
prep p1 ; run p1 "$KOMI" 300 --no-upscale
prep p1sdr ; run p1sdr "$KOMI" 300 --no-upscale --sdr
# 2. La chaîne couche par couche (Komi, puis l'extrait de mouvement)
prep c1 "s/^stabilization = .*/stabilization = 'off'/" ; run c1 "$KOMI" 300 --rife=0
prep c2 "s/^stabilization = .*/stabilization = 'off'/" ; run c2 "$KOMI" 300 --rife=2
prep c3 "s/^stabilization = .*/stabilization = 'off'/" ; run c3 "$KOMI" 300
prep c4 ; run c4 "$KOMI" 300
prep c4b ; run c4b "$KOMI" 300
prep c5 ; run c5 "$KOMI" 300 --motion=drba
prep m4 ; run m4 "$MOUV" 0
prep m3 "s/^stabilization = .*/stabilization = 'off'/" ; run m3 "$MOUV" 0
prep c4sdr ; run c4sdr "$KOMI" 300 --sdr
# 3. Traces nsys de la chaîne complète et de la présentation seule
for t in n4:c4 n1:p1; do tag=${t%%:*}; src=${t#*:}; prep $tag; extra=""; [ $src = p1 ] && extra="--no-upscale"
  SECS=15 timeout 240 nsys profile -t cuda,nvtx,osrt --cuda-graph-trace=node --sample=none --cpuctxsw=none -o $E/$tag --force-overwrite true "$APP" --debug --data-dir=$E/d-$tag --mute --fullscreen --start=300 --seconds=15 --stats=$E/$tag.stats $extra "$KOMI" > $E/$tag.log 2>&1
  log "$tag (nsys) : $(grep -a 'fin :' $E/$tag.log | grep -o '[0-9]* présentations, [0-9]* sautées')"; done
# 4. Vulkan : avec et sans matrices, puis la rc.21 d'hier
mv $CUDA $CUDA.off
export XDG_CACHE_HOME=$HOME/kirari-reports/refonte/vk/ada-table/cache
TMO=420 ; prep v4 ; run v4 "$KOMI" 300
prep v4nm ; run v4nm "$KOMI" 300 --vk-no-matrix
mv $CUDA.off $CUDA
prep r21; smi r21; timeout 420 $HOME/Downloads/kirari-linux-x64/../kirari-linux-x86_64.appimage --data-dir=$E/d-r21 --mute --fullscreen --start=300 --seconds=20 --stats=$E/r21.stats "$KOMI" > $E/r21.log 2>&1; kill $SMI; log "r21 : $(grep -a "fin :" $E/r21.log | grep -o "[0-9]* images neuves, [0-9]* présentations, [0-9]* sautées")"
log "fin"
