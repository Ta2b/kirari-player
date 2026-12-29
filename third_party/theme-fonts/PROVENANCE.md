# The text fonts of the interface themes

- Source: https://github.com/google/fonts, commit `d50d12f162efc7bde4ce60f64b03949c56c9f317`, folders `ofl/geist`,
  `ofl/figtree`, `ofl/roboto` and `ofl/notosans`; `tools/ui/theme_fonts.py` holds the SHA-256 of each source file.
- License: SIL Open Font License 1.1 (`LICENSE.txt`, one text for the four). None reserves its font name.
- Use: the interface text of the themes, embedded in the player (`src/app/CMakeLists.txt`). `theme_fonts.py` reduces
  each variable font to the Latin, Greek and Cyrillic letters and to the weight axis.
- SHA-256:
  - `Geist.ttf`: `d4c46128e2ab8275ab2f761a8ea4c391d91f17d4b321b4090d086d9a94477eb4`
  - `Figtree.ttf`: `ae5b17394c7c54cecda17db0efc4fd152849b0a3f482348b6953e1805891933d`
  - `Roboto.ttf`: `8fc25179aad8032d721c87763a1b9ccc71226b5c224515b7d4e83ab704930509`
  - `NotoSans.ttf`: `29ef9eeb16ae372244f8e98b402d1291ce6c7b5bde347a1d609bfd4c162043e0`
  - `LICENSE.txt`: `e0a5c3f36200aae717ec6fb2a4f6321aa319fa84db8a1e79acde8bc74f3ee7bb`
