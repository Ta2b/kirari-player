# 3D LUTs (.cube) of the anime HDR grade

The anime HDR grade ([`anime-hdr.md`](anime-hdr.md)) runs the image through a stack of HDR 3D LUTs
(`anime_look_layers`, `src/app/play/screen/look_catalog.cpp`), applied by `anime-hdr-look.hook` after the grade and
before the true OLED black. The stack chains the LUTs, each one read as is and mixed at its intensity (19 fixed slots:
11 LUTs are used by default, 19 with the sliders at 100, the others are at intensity 0 and skipped; four textures, one
per file). The player always reads it through a 129-point table built on the GPU (`render/look_table.h`, `look_table`
set by `live/chain_hdr.cpp`): between two points, the table interpolates the whole stack instead of walking it, a few
PQ codes off at worst (12.7 out of 1,023 at 65 points, 7.5 at 129; hidden measurement `measure: deviation of the
composed table from the exact stack` in `tests/unit/render`), for four times less GPU. The exact stack, LUT by LUT
in the shader, only comes back if the GPU refuses the table. The files are read at the first HDR output and kept until
the player closes; an SDR output reads neither them nor the table. A look slider only changes intensities, and the table
is rebuilt on the GPU without reading anything again. `--bake-looks` writes a 65-point table, for another player.

A correction surrounds the stack ([`anime-hdr.md`](anime-hdr.md), "Levels on screen"): below RGB 48, a softened toe
replaces the bottom of the base LUT, which turned everything below RGB 16 black. The last pass brings the white the
stack carries towards 6,300 nits back to the "Surface white" setting (40 % of the display's peak by default), whatever
the contrast and highlight sliders.

## The stack
Four files from `data/luts/`, shipped in a `luts/` folder next to the player:

| Order | LUT | Intensity at setting 0 |
|---|---|---|
| 1 | `HDR grading base ver.9.0 33 point.cube` | 1 |
| 2 | `HDR-contrast-Enhancement-L.cube` | 3/7 of the contrast (×7 in all) |
| 3 | `Highlight-Enhancement-L.cube` | ×1.5 |
| 4 | `skin fix.cube` | 1 |
| 5 | `HDR-contrast-Enhancement-L.cube` | the remaining 4/7 of the contrast |

Two sliders (Video > Image > Advanced, LUT group: "LUT contrast" and "LUT highlights", `lut_contrast` and `lut_highlights`
in `[colors]` of `play.toml`, from −100 to 100) set the intensity of the contrast and the highlights: −100 removes the
LUT, 100 doubles its intensity. An intensity above 1 becomes whole LUTs, then a partial one (`look_mixes`, `render/grade_params.h`).

A file with the same name in the `luts` folder of the user's data (Linux: `~/.local/share/kirari/luts`) takes
precedence over the player's, from the next launch.

## Reading the files
- 3D LUTs, `LUT_3D_SIZE` from 17 to 65, `DOMAIN_MIN`/`DOMAIN_MAX` and `LUT_3D_INPUT_RANGE` read; a 1D LUT or an
  unreadable file is refused with a "look: ..." log line (`src/render/cube_lut.cpp`).
- These are HDR LUTs, graded in PQ BT.2020 codes: the image's PQ codes go straight into the LUT. On an SDR output, the
  stack is turned off.
- Some HDR LUTs output pure black outside their input gamut (a third of the cube for the base LUT). When a shipped LUT
  loads, those entries are copied from the nearest valid neighbor (the log says how many), so that interpolation does
  not darken the edge pixels.

## Removed
- Choosing and stacking looks in the menu, "home-made" looks, and their `play.toml` keys.
- The 51 other LUTs of the "HDR LUT ver.9.1" pack and the stack baked into one LUT (`HDR pile unique 65 point.cube`),
  which nothing loaded (0.10.0).
- The adaptive grade and its keys.

## Origin and license
See `data/luts/ATTRIBUTION.md`: author and license not given in the original archive, redistribution under the
repository owner's responsibility.
