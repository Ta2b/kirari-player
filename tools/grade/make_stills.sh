#!/bin/bash
# The excerpts of the 12 episode shots of the ring grade's gate: for each "name, episode, second" line of
# EPISODES, 8 s of the episode starting 2 s before the shot, to FOLDER/name.mkv. The excerpts are re-encoded
# losslessly (FFV1): a copy (-c copy) would cut on the previous keyframe and the shot would no longer be at 2
# s in the excerpt; lossless re-encoding keeps every pixel and cuts to the frame. compare_shots.sh reads them
# through STILLS=FOLDER.
#   make_stills.sh episodes.tsv FOLDER
set -euo pipefail
episodes=${1:?episodes.tsv attendu (voir episodes.example.tsv)}
out=${2:?dossier de sortie attendu}
mkdir -p "$out"
count=0
while IFS=$'\t' read -r name file start; do
  [[ -z "$name" || "$name" == \#* ]] && continue
  if [[ ! -f "$file" ]]; then
    echo "$name: $file not found" >&2
    exit 1
  fi
  if ((start < 2)); then
    echo "$name: the shot must start at 2 s or later (it is at ${start} s), shots30.tsv places it 2 s into the clip" >&2
    exit 1
  fi
  from=$((start - 2))
  ffmpeg -nostdin -loglevel error -y -ss "$from" -i "$file" -t 8 -map 0:v:0 -c:v ffv1 -level 3 "$out/$name.mkv"
  echo "$name: $out/$name.mkv ($file at ${from} s)"
  count=$((count + 1))
done < "$episodes"
echo "$count clips in $out"
