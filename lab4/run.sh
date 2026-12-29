#!/bin/bash
# run.sh [LIST] [SECONDS]: times the prebuilt shaders of k/ in turns on the first device. Reads the clocks, changes nothing.
cd "$(dirname "$0")"; g++ -std=c++20 -O1 -w bench.cpp -o bench -lvulkan || exit 1
( D=$(ls -d /sys/class/drm/card*/device/hwmon/hwmon* | while read h; do [ -r $h/freq1_input ] && echo "$(cat $h/power1_cap 2>/dev/null || echo 0) $h"; done | sort -n | tail -1 | cut -d' ' -f2)
  while :; do echo "sclk $(( $(cat $D/freq1_input) / 1000000 )) MHz $(( $(cat $D/power1_average 2>/dev/null || cat $D/power1_input) / 1000000 )) W"; sleep 0.1; done ) > clocks.txt 2>/dev/null & C=$!
timeout 40 ./bench ${1:-list.txt} ${2:-10} 2>&1 | grep -v conformant
kill $C; awk 'NR%10==0' clocks.txt | tr '\n' ';'; echo
