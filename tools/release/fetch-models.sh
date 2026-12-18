#!/usr/bin/env bash
# The models downloaded and checked by their SHA-256. --production limits the public package to
# models-production.txt and checks that the folder contains no other:
#
#   <dest>/onnx/   SPAN AnimeJaNai HD V3.1 (Sharp1 and normal, Performance and Balanced), by the-database,
#                  stored in tools/span/models; CC BY-NC-SA 4.0 licence
#                  ArtCNN C4F32 and C4F16 wrapped in RGB, stored in tools/upscale/models;
#                  MIT licence
#   <dest>/rife/   RIFE 4.25 and 4.22 lite in fp16 (vs-mlrt's conversions), from the release
#                  models-rife-fp16-1 of animejanai-inference; RIFE is under the MIT licence
#                  DistilDRBA v2 lite in fp16, full flow and half flow (_s05), exported by the workflow
#                  export-interpolation-models.yml (tools/drba/export_distil_drba.py, from
#                  routineLife1/DistilDRBA db51bde, weights/v2_lite.pkl), from the release
#                  models-interp-1 of the releases repository; DistilDRBA is under the MIT licence
#                  GMFSS Fortuna Union in fp16 (pair and fusion), exported
#                  from vsgmfss_fortuna 1.0.0 and taken from models-interp-1; licences next to it
#   <dest>/temporalfix/  TemporalFix s1, s2 and s3 in fp16 (temporal stabilisation: light, normal,
#                  strong), from pifroggi/vs_temporalfix at a pinned commit; Apache 2.0 licence, its text
#                  next to it
#
#   tools/release/fetch-models.sh [--production] <dest> [cache-folder]
#
# The RIFE archive (322 MB, 7z) stays in the cache: a second call does not download it again.
set -euo pipefail

PRODUCTION=0
if [ "${1:-}" = --production ]; then PRODUCTION=1; shift; fi
MANIFEST="$(cd "$(dirname "$0")" && pwd)/models-production.txt"
selected() { [ "$PRODUCTION" = 0 ] || grep -Fxq -- "$1" "$MANIFEST"; }
[ "$PRODUCTION" = 0 ] || [ -s "$MANIFEST" ] || { echo "manifeste de production absent" >&2; exit 1; }
DEST="${1:?dossier de destination}"
CACHE="${2:-${XDG_CACHE_HOME:-$HOME/.cache}/kirari-release-models}"
# 7z (p7zip) or 7zz (7-Zip, Homebrew on macOS); sha256sum or, on macOS, shasum.
SEVENZ="$(command -v 7z || command -v 7zz || true)"
[ -n "$SEVENZ" ] || { echo "7z manquant (apt install p7zip-full, brew install sevenzip)" >&2; exit 1; }
if command -v sha256sum >/dev/null; then SHA256=(sha256sum); else SHA256=(shasum -a 256); fi
mkdir -p "$DEST/onnx" "$DEST/rife" "$DEST/temporalfix" "$CACHE"

# SPAN AnimeJaNai HD V3.1 (the-database, https://github.com/the-database/mpv-upscale-2x_animejanai): kept in the
# repository (0.7 and 2 MB each), next to their INT8 derivatives, and checked against their SHA-256.
SPAN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../span/models" && pwd)"
SPAN=(
  "72246eded3aab52f8d1a71613c0a1d900734b358d1820b62eb36f1ed376e1cf4 2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
  "dde763c8202cfebac5ec030ea6644f3ee339ea35bbda8a76e257405399552f0f 2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
  "7b804d87320f37b7269d6e27796046fbd975e95e2aa1f65d5557f52a36282716 2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16.onnx"
  "b308e93c3dda3c4f9f968295b2b7b8d1c0583a711bca53a08d51134d9d1cbd5c 2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16.onnx"
)
RIFE_URL="https://github.com/the-database/animejanai-inference/releases/download/models-rife-fp16-1/rife-fp16-1.7z"
RIFE_ARCHIVE_SHA=3fcf3429f3bb661d15c59aa58ed7ba28c0ca7f79e2388f8e0165dd8bbe0648f9
RIFE=(
  "de0fb71ae50fe082eb3903fd5cf752063dea5e9fd61e8bbf3c4577e11b877c9c rife_v4.25.onnx"
  "8b30b93ef8ab0b3cd1bb8905ad8b911eb887ff4b2900558eb1914d99568e2ca5 rife_v4.22_lite.onnx"
)
RELEASE_REPO="${KIRARI_RELEASE_REPO:-$(sed -n 's/^KIRARI_RELEASE_REPO=//p' "$(dirname "$0")/versions.env")}"  # the releases repository,
                                                                                                              # configurable
# DistilDRBA: the grid of its warps is in FP32 since a later export. Both SHAs are pinned here: a
# republication of models-interp-1 only changes the packages with a change to this file, hence with a
# measurement on the quality bench (whose model cache is keyed on this file).
INTERP_URL="${KIRARI_INTERP_MODELS_URL:-https://github.com/$RELEASE_REPO/releases/download/models-interp-1}"
INTERP=(
  "40bda3486348dd1ad33f728eeb669f5178e73051bd64ea10c767e0ab8cd17a50 distil_drba_v2_lite.onnx"
  "2a254537b573ff5777d7fe62336818c850313db8ab8b8e896ba496e06e5ea648 distil_drba_v2_lite_s05.onnx"
  "8a156ed4745a0bab614bb98eb7e9a55d0ab8b3cd745be9d996ec0f06f0bd7272 gmfss_fortuna_union_pair.onnx"
  "8b50ad681f7c32ece405bd6a950f2e509931b0acc62f0064ef8efaa0b988e4b3 gmfss_fortuna_union_fusion.onnx"
)

check() {  # sha256 file: a file with a wrong sum is deleted, so that no rerun takes it as good
  echo "$1  $2" | "${SHA256[@]}" -c --status - || { rm -f -- "$2"; echo "SHA-256 inattendu : $2" >&2; exit 1; }
}
fetch() {  # url file sha256: downloaded next to it, checked, then put in place; a failure leaves nothing in
           # its place
  rm -f -- "$2.part"
  curl -fsSL --retry 5 --retry-delay 5 -o "$2.part" "$1" || { rm -f -- "$2.part"; exit 1; }
  check "$3" "$2.part"
  mv -f -- "$2.part" "$2"
}

for entry in "${SPAN[@]}"; do
  read -r sha name <<<"$entry"
  selected "onnx/$name" || continue
  cp "$SPAN_DIR/$name" "$DEST/onnx/"
  check "$sha" "$DEST/onnx/$name"
done

archive="$CACHE/rife-fp16-1.7z"
if ! echo "$RIFE_ARCHIVE_SHA  $archive" | "${SHA256[@]}" -c --status - >/dev/null 2>&1; then  # not cached yet
  fetch "$RIFE_URL" "$archive" "$RIFE_ARCHIVE_SHA"
fi
for entry in "${RIFE[@]}"; do
  read -r sha name <<<"$entry"
  selected "rife/$name" || continue
  "$SEVENZ" e -y -bso0 -o"$DEST/rife" "$archive" "$name"
  check "$sha" "$DEST/rife/$name"
done

# ArtCNN C4F32 and C4F16, wrapped in RGB by tools/upscale/wrap_luma_rgb.py from ArtCNN_C4F32.onnx (SHA-256
# b1a11304…) and ArtCNN_C4F16.onnx (7a643629…) of Artoriuz/ArtCNN 0837e53: 190 and 51 KB, stored in the
# repository, next to their MIT licence.
ARTCNN_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../upscale/models" && pwd)"
ARTCNN=(
  "0f14a4cc990c5a00544fd8b939c35e2607d19ae872c4c4f31bc6e6b2dd643c12 2x_ArtCNN_C4F32_rgb_fp16.onnx"
  "0c9f39abf2d0a8cc899192771761cd3ad865aa3d0db1f95417e85c1f89c8b8fe 2x_ArtCNN_C4F16_rgb_fp16.onnx"
)
for entry in "${ARTCNN[@]}"; do
  read -r sha name <<<"$entry"
  selected "onnx/$name" || continue
  cp "$ARTCNN_DIR/$name" "$DEST/onnx/"
  check "$sha" "$DEST/onnx/$name"
done
# The MIT licence requires its text with every copy: it travels next to the models.
cp "$ARTCNN_DIR/ArtCNN-LICENSE.txt" "$DEST/onnx/"

# The INT8 SPANs (Performance notch under Vulkan, on cards with a fast INT8 kernel): derived from the four
# SPANs above by tools/span/quantize_span.py, stored in the repository (0.4 and 1 MB) with their receipt; CC
# BY-NC-SA 4.0 like their source.
SPAN_INT8=(
  "ed9f60e37a5f19654acffaf6596fb1c048bf4f9178bef7bc45ae57c958e761a8 2x_AnimeJaNai_HD_V3.1Sharp1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-dde763c8202cfeba"
  "1c38011728dea0b2dc181f0cc61cb2874ee4c9d29b67a56d201350d377b242e1 2x_AnimeJaNai_HD_V3.1Sharp1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-72246eded3aab52f"
  "219f7ee8b87b1762d0e2881608e5975f28064be5841f81f569403cf3d24552f5 2x_AnimeJaNai_HD_V3.1_Balanced_SPANF3_b8f64_unshuffle_fp16-int8-b308e93c3dda3c4f"
  "665b9920dd6cd3bb9359bf43ab30b55771ad1f962fdb5e0a7ffe224843cd9507 2x_AnimeJaNai_HD_V3.1_Performance_SPANF3_b5f48_unshuffle_fp16-int8-7b804d87320f37b7"
)
for entry in "${SPAN_INT8[@]}"; do
  read -r sha stem <<<"$entry"
  selected "onnx/$stem.onnx" || continue
  cp "$SPAN_DIR/$stem.onnx" "$SPAN_DIR/$stem.toml" "$DEST/onnx/"
  check "$sha" "$DEST/onnx/$stem.onnx"
done

# DistilDRBA's optional FP8 graphs stay out of the package.
for entry in "${INTERP[@]}"; do
  read -r sha name <<<"$entry"
  selected "rife/$name" || continue
  fetch "$INTERP_URL/$name" "$DEST/rife/$name" "$sha"
done
GMFSS_LICENCES="$(cd "$(dirname "${BASH_SOURCE[0]}")/../gmfss/licenses" && pwd)"
for licence in "$GMFSS_LICENCES/"*.txt; do
  selected "rife/$(basename "$licence")" || continue
  cp "$licence" "$DEST/rife/"
done

# TemporalFix (docs/temporalfix.md): the three strengths the menu offers; s0, weaker than s1, is not taken.
# The Apache 2.0 licence requires its text with every copy.
TEMPORALFIX_URL="https://raw.githubusercontent.com/pifroggi/vs_temporalfix/bc3d5d8b8bdf5ee3e785cc9a083fc6218dc91d63"
TEMPORALFIX=(
  "90deed0d4b672c918e112a760107455a9a1689db22b5b45311b23953ab3dd35f temporalfix_s1_v1.1_op18_fp16.onnx"
  "9d6c7f6f3d63ebe5b4db0d715f9760c949d7dc1fe8142fce48ccfedcca62a477 temporalfix_s2_v1_op18_fp16.onnx"
  "671aa090c89fa048dd3051551fe34f081291a902713831afedafa17fb7dda333 temporalfix_s3_v1_op18_fp16.onnx"
)
for entry in "${TEMPORALFIX[@]}"; do
  read -r sha name <<<"$entry"
  selected "temporalfix/$name" || continue
  fetch "$TEMPORALFIX_URL/vs_temporalfix/models/$name" "$DEST/temporalfix/$name" "$sha"
done
fetch "$TEMPORALFIX_URL/LICENSE" "$DEST/temporalfix/LICENSE.txt" ac39d19ec56e24af87037923712ca84d1a1125c04a9312069c6721f3b8b52921

cat > "$DEST/LICENCES.txt" <<'TXT'
Models shipped with the player

onnx/  AnimeJaNai HD V3.1 (SPAN), by the-database: Creative Commons BY-NC-SA 4.0
       (attribution, no commercial use, share alike).
       https://github.com/the-database/mpv-upscale-2x_animejanai
       Their "-int8-" variants (quantized to INT8 by kirari, tools/span/quantize_span.py)
       are derivative works, under the same CC BY-NC-SA 4.0 license.
       ArtCNN C4F32 and C4F16 (João Chrisóstomo), wrapped in RGB by kirari: MIT license
       (full text in onnx/ArtCNN-LICENSE.txt).
       https://github.com/Artoriuz/ArtCNN
rife/  RIFE 4.25 and 4.22 lite (Practical-RIFE, hzwer), vs-mlrt ONNX conversions
       turned into fp16 by animejanai-inference: MIT license.
       https://github.com/hzwer/Practical-RIFE
       DistilDRBA v2 lite (routineLife1, "neko"), converted to fp16 ONNX by kirari: MIT license.
       https://github.com/routineLife1/DistilDRBA
       GMFSS Fortuna Union (98mxr, VapourSynth port by HolyWu, GMFlow by Haofei Xu),
       converted to fp16 ONNX by kirari. MIT and Apache 2.0 licenses, full texts in rife/.
       https://github.com/98mxr/GMFSS_Fortuna
       https://github.com/HolyWu/vs-gmfss_fortuna
       https://github.com/haofeixu/gmflow
temporalfix/  TemporalFix s1, s2 and s3 (pifroggi), as published: Apache 2.0 license
       (full text in temporalfix/LICENSE.txt).
       https://github.com/pifroggi/vs_temporalfix

MIT License — Practical-RIFE and DistilDRBA

Copyright (c) 2021 hzwer (Practical-RIFE, https://github.com/hzwer/Practical-RIFE/blob/main/LICENSE)
Copyright (c) 2025 neko (DistilDRBA, https://github.com/routineLife1/DistilDRBA/blob/main/LICENSE)

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
TXT
if [ "$PRODUCTION" = 1 ]; then
  # Never recycle another folder as a production package, nor delete its files.
  if ! diff -u <(sed '/^#/d; /^$/d' "$MANIFEST" | LC_ALL=C sort) \
               <(cd "$DEST" && find . -type f -print | sed 's|^\./||' | LC_ALL=C sort); then
    echo "contenu des modèles différent du manifeste de production" >&2; exit 1
  fi
fi
echo "modèles : $DEST"
