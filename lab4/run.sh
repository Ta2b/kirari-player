#!/bin/bash
# run.sh: times the prebuilt shaders of k/ on the first device, about 15 s in all. Reads the clocks, changes nothing.
cd "$(dirname "$0")"; g++ -std=c++20 -O1 -w vklab.cpp -o vklab -lvulkan || exit 1

run() { # name file split extra count free
  S="0=1,1=1,2=1,3=1,4=1,5=1,6=64,7=64,8=64,9=1,10=64,11=384,12=640,13=64,14=384,15=640,16=3,17=3,18=1,19=1,20=1,21=1,22=1,23=1,24=1,25=1,26=0x3dcccccd,27=0,28=0,29=0,30=4,31=128,32=1,35=1,41=$3,42=1,43=1${4:+,$4}"
  A=(); IFS=, read -ra KV <<< "$S"; for kv in "${KV[@]}"; do A+=(--spec "$kv"); done
  ./vklab k/$2.spv --name "$1" --sg 32 --full --runs ${RUNS:-40} --push 0,384,0,384,0,64,384,0,64,384,0,64,384,0,64 --groups 10 96 --count ${5:-9} $6 "${A[@]}" 2>&1 | grep -v conformant
}
probe() { ./vklab k/$1.spv --name "$1 $2 groups" --sg 32 --full --runs 12 --groups $2 1 --count 4 --free 2>&1 | grep -v conformant; }
( D=$(ls -d /sys/class/drm/card*/device/hwmon/hwmon* | while read h; do [ -r $h/freq1_input ] && echo "$(cat $h/power1_cap 2>/dev/null || echo 0) $h"; done | sort -n | tail -1 | cut -d' ' -f2)
  while :; do echo "$(date +%s.%N | cut -c7-14) sclk $(( $(cat $D/freq1_input) / 1000000 )) MHz $(( $(cat $D/power1_average 2>/dev/null || cat $D/power1_input) / 1000000 )) W"; sleep 0.1; done ) > clocks.txt 2>/dev/null & C=$!
t() { echo "@$(date +%s.%N | cut -c7-14)"; }
run warm-up base 1 "" 9 > /dev/null
t; for v in mma16 mma32 fma ldsline ldsmatrix buf16k buf1m; do probe $v 1024; done; t
for v in base inout notr wreg xreg wxreg ntwx quarter; do run "$v" $v 1; done; t
run "base split 0" base 0; run "base free" base 1 "" 9 --free
t; kill $C; echo; awk '{print}' clocks.txt | awk 'NR%4==0' | head -80
