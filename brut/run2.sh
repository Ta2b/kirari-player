#!/bin/bash
# Enquête, deuxième passe : présentation (protocole du fil principal, étape 1), étages manquants, Vulkan profilé.
set -u
E=$HOME/kirari-reports/enquete; cd "$E"
source <(sed -n '/^APP=/,/^log "début/p' run.sh | grep -v '^log "début')
SPAN_DIR=$HOME/ajp/models/onnx; RIFE_DIR=$HOME/ajp/models/rife
# 1. Présentation, chaîne complète de Tatoub
prep f165 "s/^fps_limit = .*/fps_limit = 165/" ; run f165 "$KOMI" 300
prep f82 "s/^fps_limit = .*/fps_limit = 82.5/" ; run f82 "$KOMI" 300
prep novrr ; run novrr "$KOMI" 300 --no-vrr
prep mailbox ; run mailbox "$KOMI" 300 --swap-mode=mailbox
prep nopresent ; run nopresent "$KOMI" 300 --no-present
prep novsync ; run novsync "$KOMI" 300 --no-vsync-index
prep noprecise ; run noprecise "$KOMI" 300 --no-precise-wait
prep fenetre ; run fenetre "$KOMI" 300 --windowed
kscreen-doctor output.DP-1.mode.3 >/dev/null 2>&1; sleep 3; log "écran : $(kscreen-doctor -o 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | tr ' ' '\n' | grep -E '^[0-9]+:3840x2160@.*\*')"
prep hz120 ; run hz120 "$KOMI" 300
kscreen-doctor output.DP-1.mode.2 >/dev/null 2>&1; sleep 3; log "écran : $(kscreen-doctor -o 2>/dev/null | sed 's/\x1b\[[0-9;]*m//g' | tr ' ' '\n' | grep -E '^[0-9]+:3840x2160@.*\*')"
# 2. Étages manquants
prep sperf "s/^stabilization = .*/stabilization = 'off'/" "s/^model = .*/model = '2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx'/" ; run sperf "$KOMI" 300 --rife=0
prep tfixseul ; run tfixseul "$KOMI" 300 --rife=0
prep lite "s/^stabilization = .*/stabilization = 'off'/" ; run lite "$KOMI" 300 --no-upscale --rife-model=$RIFE_DIR/rife_v4.22_lite.onnx
prep drbaseul "s/^stabilization = .*/stabilization = 'off'/" ; run drbaseul "$KOMI" 300 --no-upscale --motion=drba
prep gmfss360 "s/^stabilization = .*/stabilization = 'off'/" "s/^work_height = .*/work_height = 360/" ; run gmfss360 "$KOMI" 300 --no-upscale --motion=gmfss
# 3. Vulkan profilé, avec et sans matrices
mv $CUDA $CUDA.off
export XDG_CACHE_HOME=$HOME/kirari-reports/refonte/vk/ada-table/cache
TMO=300 ; prep vprof ; run vprof "$KOMI" 300 --profile-dispatches
TMO=300 ; prep vprofnm ; run vprofnm "$KOMI" 300 --profile-dispatches --vk-no-matrix
mv $CUDA.off $CUDA
log "fin passe 2"
