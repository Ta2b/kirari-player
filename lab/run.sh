#!/bin/bash
# $1: the tests
T=$1
export KIRARI_TEST_VULKAN_VALIDATION=off
q() { perl -e 'alarm shift; exec @ARGV' "$@"; }
echo "== parity"
for t in "[conv_held_wino]" "[drba_fused]" "[rife_fused]" "KernelOps*"; do echo "-- $t"; q 400 $T "$t" 2>&1 | grep -v "info\]" | tail -12; done
echo "== drba"; q 300 $T "[.drba_fused_bench]" 2>&1 | grep -E "==|DistilDRBA,|spill|refus|error" | cut -c1-200
echo "== artcnn"; q 300 $T "[.artcnn_bench]" 2>&1 | grep -vE "info\]" | cut -c1-200 | tail -40
echo "== stages"; q 200 $T "[.stages_bench]" 2>&1 | grep -E "==" | cut -c1-200
