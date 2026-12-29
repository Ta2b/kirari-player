#!/bin/bash
# $1: the tests
T=$1
export KIRARI_TEST_VULKAN_VALIDATION=off
q() { perl -e 'alarm shift; exec @ARGV' "$@"; }
v() { grep -vE "^	|info\]|^\[" | cut -c1-240; }
echo "== forms"; q 600 $T "[held_whole]" 2>&1 | v | tail -12; q 600 $T "[.artcnn_forms]" 2>&1 | grep -E "^==|^   cut|FAIL|explic|error|spill" -A1 | cut -c1-200
echo "== failures"; for t in "[drba_fused]" "KernelOps*"; do q 300 $T "$t" 2>&1 | v | grep -E "FAILED|with expansion|^\"|explicit" -A4 | head -70; done
echo "== graph"; q 300 $T "[.artcnn_bench]" 2>&1 | v | grep -E "==|SKIP" -A2 | tail -12
echo "== drba"; q 300 $T "[.drba_fused_bench]" 2>&1 | v | tail -40
echo "== rife"; q 300 $T "[.rife_fused_bench]" 2>&1 | v | tail -60
echo "== all"; KIRARI_AB_L=lab/all.txt q 1500 $T "[.lab_file]" 2>&1 | grep -E "^#|^  " | cut -c1-120
