# The icons of the interface themes

- Sources, one set per theme; `icons.json` names the drawing behind each icon:
  - Fluent: Fluent UI System Icons, npm `@fluentui/svg-icons` 1.1.348. MIT.
  - Material and Minimal: Material Symbols, npm `@material-symbols/svg-400` 0.51.0. Apache 2.0.
  - Adwaita: `adwaita-icon-theme` 46.0. LGPL 3, or CC BY-SA 3.0, at the user's choice: taken under the LGPL. Four
    drawings (`=` in `icons.json`) come from GNOME's Showtime, whose files state CC0 1.0.
  - Salon: Phosphor Icons, npm `@phosphor-icons/core` 2.1.1. MIT.
  - macOS and Liquid Glass: Framework7 Icons 5.0.5, npm `@iconify-json/f7` 1.2.2. MIT.
  - Breeze: `breeze-icons` 5.115.0. LGPL 3 or later.
- Classic's icons are drawn in the code (`src/app/play/ui/overlay/acts.cpp`).
- Use: `tools/ui/theme_icons.py` turns `icons.json` into one font per theme, embedded in the player
  (`src/app/CMakeLists.txt`). The drawings are flattened to one outline each; Breeze's close button keeps its cross
  alone, enlarged.
- License texts: `LICENSES.txt`, shipped with the player as `licenses/theme-icons.txt`.
- SHA-256:
  - `icons.json`: `2a3755e969d320cc2b1312e8e315b1486903029b9f514787cb19646151274e2b`
  - `fluent.ttf`: `cb9abb8f28accb135899e9e097ae3844853d6472cc2f9167ab427f74c0465745`
  - `material.ttf`: `d83214f8383ca4d843b8c1a344f8cc000ad805ddf04eb48923895862ad65c8e8`
  - `minimal.ttf`: `875f3b20e1c9eeee38dc13be9c3adce478d5d6b46096c1f3db1ba9e3b61074f0`
  - `adwaita.ttf`: `f8546adcc74b36c0d443e055500606d4394c27a97f27074281a7c2efde5343d8`
  - `salon.ttf`: `68906d1174b5dd0eb91b03646f152855ee0c2fed485292b61cf0e7d3139674b1`
  - `glass.ttf`: `4c4e07b6391231c4470f1c14ef22af7d1adcbb227f1c4933ac06b43f2bfd8cdd`
  - `breeze.ttf`: `76d249d3d32ae56a22c97e345a4ca70e864cf4a3ef566fbc9f5f39006de618c3`
  - `LICENSES.txt`: `c20b0880482b24452df54e48ebf7f4707eaf68b6c772fb52b295d390e8c65d2e`
