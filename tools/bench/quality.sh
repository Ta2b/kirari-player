#!/usr/bin/env bash
# The quality bench in one command, without a graphics card: downloads the shipped models if they are missing
# (tools/release/fetch-models.sh, checked by SHA-256), then measures each network against its FP32 reference
# and against the real image (tools/bench/quality/bench.py).
#
#   tools/bench/quality.sh [bench.py options]
#   tools/bench/quality.sh --video episode.mkv --md report.md
#
# Needs python3 with numpy, onnx and onnxruntime, ffmpeg, and 7z for the first download.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
CACHE="${XDG_CACHE_HOME:-$HOME/.cache}/kirari-release-models"
MODELS="$CACHE/modeles"
# Every time: fetch-models.sh keeps its archives in the cache and checks each model's SHA-256, so a cache with
# rife/ but without onnx/ (or a damaged file) is completed instead of failing on a missing file.
"$ROOT/tools/release/fetch-models.sh" "$MODELS" "$CACHE"
exec python3 -I "$ROOT/tools/bench/quality/bench.py" --models "$MODELS" "$@"
