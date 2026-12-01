#!/usr/bin/env bash
# Prépare le témoin HEVC Main10 sur CPU. Les codes proviennent d'une conversion SDR → PQ.
set -euo pipefail
if [[ $# != 2 ]]; then
  echo 'usage : bash make-p010-fixture.sh SOURCE_SDR_BT709 SORTIE' >&2
  exit 2
fi
source=$1
out=$2
mkdir -p "$out"
color=zscale=matrixin=709:transferin=709:primariesin=709:rangein=limited
color+=:matrix=2020_ncl:transfer=smpte2084:primaries=2020:range=limited:npl=100
select="select='eq(n,1)+eq(n,12)+eq(n,16)+eq(n,20)'"
ffmpeg -v error -y -hwaccel none -i "$source" -map 0:v:0 -an -sn -dn -filter_threads 1 \
  -vf "$select,settb=1/1000,setpts=N*200,$color,format=yuv420p10le" \
  -frames:v 4 -fps_mode passthrough -enc_time_base 1:1000 \
  -c:v libx265 -preset ultrafast -profile:v main10 \
  -x265-params 'lossless=1:bframes=0:keyint=4:min-keyint=4:scenecut=0:frame-threads=1:pools=2:log-level=error' \
  -color_range tv -colorspace bt2020nc -color_trc smpte2084 -color_primaries bt2020 "$out/main10-pq.mkv"
ffmpeg -v error -y -hwaccel none -i "$out/main10-pq.mkv" -frames:v 2 -fps_mode passthrough -pix_fmt p010le \
  -f rawvideo "$out/oracle.p010le"
ffprobe -v error -select_streams v:0 -show_entries \
  stream=codec_name,profile,width,height,pix_fmt,color_range,color_space,color_transfer,color_primaries:frame=pts_time \
  -of json "$out/main10-pq.mkv" > "$out/metadata.json"
python3 - "$out" <<'PY'
import array
import hashlib
import json
from pathlib import Path
import sys

out = Path(sys.argv[1])
metadata = json.loads((out / "metadata.json").read_text())
stream, = metadata["streams"]
expected = {
    "codec_name": "hevc", "profile": "Main 10", "width": 1920, "height": 1080,
    "pix_fmt": "yuv420p10le", "color_range": "tv", "color_space": "bt2020nc",
    "color_transfer": "smpte2084", "color_primaries": "bt2020",
}
pts = [f["pts_time"] for f in metadata["frames"]]
if stream != expected or pts != ["0.000000", "0.200000", "0.400000", "0.600000"]:
    raise SystemExit(f"métadonnées inattendues : {stream}, {pts}")
raw = (out / "oracle.p010le").read_bytes()
size = 1920 * 1080 * 3
if len(raw) != 2 * size or raw[:size] == raw[size:]:
    raise SystemExit("deux images P010 distinctes attendues")
words = array.array("H")
words.frombytes(raw)
if sys.byteorder != "little":
    words.byteswap()
if any(word & 63 for word in words):
    raise SystemExit("les six bits de remplissage doivent être nuls")
print(f"p010_octets={len(raw)} images=2 yuv_min={min(words) >> 6} yuv_max={max(words) >> 6} "
      f"sha256={hashlib.sha256(raw).hexdigest()}")
PY
