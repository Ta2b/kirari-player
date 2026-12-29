#!/bin/bash
# $1: the tests
T=$1
export KIRARI_TEST_VULKAN_VALIDATION=off
q() { perl -e 'alarm shift; exec @ARGV' "$@"; }
echo "== all"; KIRARI_AB_L=lab/all.txt q 1500 $T "[.lab_file]" 2>&1 | grep -E "^#|^  " | cut -c1-120
