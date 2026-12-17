# Anime4K, partial copy

- Source: https://github.com/bloc97/Anime4K, branch `master` (v4.0.1 and its shader fixes), commit
  `7684e9586f8dcc738af08a1cdceb024cc184f426`.
- License: MIT (`LICENSE`, and each shader's header). The text is reproduced in `THIRD_PARTY_NOTICES.md`, shipped
  with the player.
- Contents: `LICENSE` and the nine mpv GLSL shaders the player embeds (`src/render/anime4k.h`): highlight clamping,
  Restore and Restore Soft, Upscale ×2 and Upscale Denoise ×2, each in M (Fast) and VL (Quality). No file is
  modified: each one is identical to upstream's at that commit, in the same folder.
- `FILES.sha256`: the SHA-256 of each copied file. The list of files is the one in this file.
- `tools/deps/anime4k-copy.sh --check` checks the copy against `FILES.sha256` (offline, run by the rules CI);
  `tools/deps/anime4k-copy.sh --upstream` compares it with upstream at the commit above;
  `tools/deps/anime4k-copy.sh <commit>` redoes the copy from another commit and rewrites the sums.
- These files are outside `src/`: the 800-line rule does not apply to an upstream copy (the VL shaders are about 870
  lines).
