#!/bin/bash
set -u
E=$HOME/kirari-reports/enquete; cd "$E"
source <(sed -n '/^APP=/,/^log "début/p' run.sh | grep -v '^log "début')
prep pqoff ; KIRARI_AB_GRADED_PQ_PEAK=off run pqoff "$KOMI" 300
prep pqdelayed ; KIRARI_AB_GRADED_PQ_PEAK=delayed run pqdelayed "$KOMI" 300
prep swap3 ; KIRARI_AB_SWAP_DEPTH=3 run swap3 "$KOMI" 300
prep c4c ; run c4c "$KOMI" 300
prep f165 "s/^fps_limit = .*/fps_limit = 165/" ; run f165 "$KOMI" 300
log "fin passe 3"
