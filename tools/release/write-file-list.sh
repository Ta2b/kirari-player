#!/usr/bin/env bash
# Writes kirari-files.txt, the list of every file of a Linux package folder: an update removes the files a newer
# package no longer lists (update_swap.h), and check-production-package.py refuses a list that is not exact.
# To run last, once the folder holds all its files.
#
#   tools/release/write-file-list.sh <package folder>
set -euo pipefail

cd "${1:?package folder}"
find . \( -type f -o -type l \) ! -name kirari-files.txt | sed 's|^\./||' | LC_ALL=C sort > kirari-files.txt
