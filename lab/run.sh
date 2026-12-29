#!/bin/bash
# $1: the tests
T=$1
export KIRARI_TEST_VULKAN_VALIDATION=off
q() { perl -e 'alarm shift; exec @ARGV' "$@"; }
v() { grep -vE "^	|info\]|^\[" | cut -c1-240; }
echo "== forms"; q 300 $T "[held_whole]" 2>&1 | v | tail -12; q 300 $T "ArtCNN's kernels: held weights*" 2>&1 | v | tail -12
q 300 $T "[.artcnn_forms]" 2>&1 | grep -vE "^	" | cut -c1-200 | tail -40
echo "== stages"; q 100 $T "[.stages_bench]" 2>&1 | grep "^=="
echo "== held"; KIRARI_AB_VK_RESIDENT=1 q 600 $T "[held_wino]" 2>&1 | v | tail -8
KIRARI_AB_VK_RESIDENT=1 KIRARI_AB_HELD_ONLY=1 KIRARI_AB_L=lab/all.txt q 900 $T "[.lab_file]" 2>&1 | grep -E "^#|^  |spill|rror" | cut -c1-160
