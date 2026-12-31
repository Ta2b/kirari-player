# The text fonts of the interface themes

- Source: https://github.com/google/fonts, commit `d50d12f162efc7bde4ce60f64b03949c56c9f317`, folders `ofl/geist`,
  `ofl/figtree`, `ofl/roboto`, `ofl/notosans` and `ofl/inter`; `tools/ui/theme_fonts.py` holds the SHA-256 of each
  source file.
- License: SIL Open Font License 1.1 (`LICENSE.txt`, one text for the five). None reserves its font name.
- Use: the interface text of the themes, embedded in the player (`src/app/CMakeLists.txt`). `theme_fonts.py` reduces
  each variable font to the Latin, Greek and Cyrillic letters and to the weight axis. Inter is here for the titles
  alone, in the heavy weights that `third_party/inter` does not have; `tools/ui/osd_font.py`
  makes `InterBold.ttf` from it, the static bold of the on-screen statistics.
- SHA-256:
  - `Geist.ttf`: `d4c46128e2ab8275ab2f761a8ea4c391d91f17d4b321b4090d086d9a94477eb4`
  - `Figtree.ttf`: `ae5b17394c7c54cecda17db0efc4fd152849b0a3f482348b6953e1805891933d`
  - `Roboto.ttf`: `8fc25179aad8032d721c87763a1b9ccc71226b5c224515b7d4e83ab704930509`
  - `NotoSans.ttf`: `29ef9eeb16ae372244f8e98b402d1291ce6c7b5bde347a1d609bfd4c162043e0`
  - `Inter.ttf`: `f0c5b3b7fc1b5b70017b3ebbd81e681f92d359d5ba079a6d4a235d4a9893150f`
  - `InterBold.ttf`: `518c04aa1288bfba475815d83e784ab02ba58d2d0d0d478bce3125cd93fcc741`
  - `LICENSE.txt`: `8c6866171eb5272f2b502759bf5113a11b31bacd01ec01b4960e5d124c623877`
