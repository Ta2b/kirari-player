#!/usr/bin/env bash
# The CJK font the Linux package includes as a last resort (src/app/play/session/subtitle_fonts.h): Noto Sans
# CJK JP Regular, from notofonts/noto-cjk at tag Sans2.004, checked by its SHA-256; SIL OFL 1.1 licence (text
# in THIRD_PARTY_NOTICES.md). It serves subtitles and the interface when the system has no Japanese font
# (minimal installation). Windows and macOS always have one: their packages do not include it.
#
#   tools/release/fetch-fonts.sh <dest> [cache-folder]
#
# The file (16 MB) stays in the cache: a second call does not download it again.
set -euo pipefail

DEST="${1:?dossier de destination}"
CACHE="${2:-${XDG_CACHE_HOME:-$HOME/.cache}/kirari-release-fonts}"
if command -v sha256sum >/dev/null; then SHA256=(sha256sum); else SHA256=(shasum -a 256); fi
mkdir -p "$DEST" "$CACHE"

NAME=NotoSansCJKjp-Regular.otf
URL="https://raw.githubusercontent.com/notofonts/noto-cjk/Sans2.004/Sans/OTF/Japanese/$NAME"
SHA=68a3fc98800b2a27b371f2fb79991daf3633bd89309d4ffaa6946fd587f375b5

ok() { echo "$SHA  $1" | "${SHA256[@]}" -c --status -; }
if ! [ -f "$CACHE/$NAME" ] || ! ok "$CACHE/$NAME"; then
  curl -fsSL --retry 4 -o "$CACHE/$NAME.part" "$URL"
  ok "$CACHE/$NAME.part" || { echo "SHA-256 inattendu : $NAME" >&2; rm -f "$CACHE/$NAME.part"; exit 1; }
  mv "$CACHE/$NAME.part" "$CACHE/$NAME"
fi
cp "$CACHE/$NAME" "$DEST/$NAME"
echo "police CJK de repli : $DEST/$NAME"
