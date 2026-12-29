# The icons of the interface themes

- Sources, one set per theme; `icons.json` names the drawing behind each icon:
  - Fluent: Fluent UI System Icons, npm `@fluentui/svg-icons` 1.1.348. MIT.
  - Material and Minimal: Material Symbols, npm `@material-symbols/svg-400` 0.51.0. Apache 2.0.
  - Adwaita: `adwaita-icon-theme` 46.0. LGPL 3, or CC BY-SA 3.0, at the user's choice: taken under the LGPL. Four
    drawings (`=` in `icons.json`) come from GNOME's Showtime, whose files state CC0 1.0.
  - Salon: Phosphor Icons, npm `@phosphor-icons/core` 2.1.1. MIT.
  - Liquid Glass: Framework7 Icons 5.0.5, npm `@iconify-json/f7` 1.2.2. MIT.
  - Breeze: `breeze-icons` 5.115.0. LGPL 3 or later.
- Classic's icons are drawn in the code (`src/app/play/ui/overlay/acts.cpp`).
- Use: `tools/ui/theme_icons.py` turns `icons.json` into one font per theme, embedded in the player
  (`src/app/CMakeLists.txt`). The drawings are flattened to one outline each; Breeze's close button keeps its cross
  alone, enlarged.
- License texts: `LICENSES.txt`, shipped with the player as `licenses/theme-icons.txt`.
- SHA-256:
  - `icons.json`: `5afb350509190844a2a09e71c91b4624442220f17317817e1ad1c3326f935479`
  - `fluent.ttf`: `273be9e9d493d411e1a716dbde80f9810cac21ee82f0c508dbeaef7f55186dc0`
  - `material.ttf`: `1df7dcc2d82ea6edc718260b2585f2aa16fd5b2b8e33d71afb1f0d1e011e9ff2`
  - `minimal.ttf`: `7d70aa640c779415ffc5c16bc3a8f828e7626ffc07464dc28e95f04c91edaa51`
  - `adwaita.ttf`: `eb5332d190feacfe65cc44c3970f2a5dd41fc35b2b119e24d8572643d9b58447`
  - `salon.ttf`: `2966fcaf8f132074ca57851874e242d3864e14f8c79c369b7c3af5e4499849ff`
  - `glass.ttf`: `d84ef2af06b48ad462be8407a45475e2a63de7c87f0ebc885b78462b45922791`
  - `breeze.ttf`: `eff7205b104668e21db08ee7c74cec74118139077bf29ac2e510bb021d59e82e`
  - `LICENSES.txt`: `c20b0880482b24452df54e48ebf7f4707eaf68b6c772fb52b295d390e8c65d2e`
