# The menu and its tooltips

The settings menu follows Dolphin's (the GameCube and Wii emulator): full of technical options yet readable, with
tooltips that explain, then state the impact. This document says what we take from it, based on its source
(`Source/Core/DolphinQt/Config/Graphics/*Widget.cpp`, `Config/ToolTipControls`, `Config/ConfigControls`), and the
writing rule for ours. The code: `src/app/play/ui/menu` (`panel_tip.*`, `kPages` in `settings_panel.cpp`).

## The themes

General > Theme sets the whole interface: Classic (Kirari's own, the default), Fluent, Material, Minimal, Adwaita,
Living room, macOS, Liquid Glass and Breeze. It applies live, like the accent and the font. What the menu says does not
depend on it: one list of pages (`kPages`), one text per setting, nine ways to draw them.

Each one follows a real interface, named at the top of `ui/theme.h`, of its bar (`ui/overlay`) and of its home page
(`ui/home`): compare with that one before changing a shape. macOS is the version before Liquid Glass (15), Liquid
Glass is 27.

- `ui/theme.h` describes a theme: `Palette`, `Accent` and `Look` (where the panel opens and closes, where undo stands,
  the shape of a row, a switch, a slider, a list of pages). `theme_designs.cpp` holds the nine, one function each.
- `ui/menu/panel_rows`, `panel_toggle` and `panel_fields` draw the rows, switches and fields from the `Look`,
  `settings_layout` and `settings_strips` what surrounds them; no page asks which theme is in use.
- `ui/overlay` holds the bar over the video: one file per theme for its layout, and what they share in `parts` (zones,
  panels, progress bar), `acts` (buttons, and which ones to give up in a narrow window), `track_menu` and
  `picture_menu` (upscaling, stabilization, interpolation, HDR and saturation without opening the settings).
- `ui/home` holds the home page: one file per theme, on `home_page` (texts, buttons, progress, keys) and `home_stills`
  (the image where each video was left, read in the background). Classic's page stands beside the open menu.
- `ui/screen_frame` is the frame of the screens that own the window (first-launch wizard, calibration, update): a
  centred column on the theme's colour, a title, titled cards, the way back at the left and the main button at the right.
- The icons and the text fonts are in `third_party/theme-icons` and `third_party/theme-fonts`, made by `tools/ui`.
- Glass: ImGui does not blur what is under a panel, the renderer does. A pane (`theme::Pane`) travels in the draw list
  as a command (`ui/glass_shape.h`); `screen/glass_plan` says which ones read the picture, `screen/glass_pass` blurs it,
  bends it at the rim and lights the edge at each presentation. Fluent's acrylic, Material's capsules and Breeze's bar
  are the same pane, flat. `Pane::brightest` caps the light it lets through: white text stays at 4.5:1 on any picture.
  Where the picture cannot be read, a pane is a plain colour.

To add one: a `UiTheme` value and its key (`settings.cpp`), a design, an overlay file, a home page, its line in the
tooltip of the setting. `tests/unit/app/ui_theme_test.cpp` then checks its contrasts, its bar and its home page at five
window sizes and every page of the menu, in both languages.

## The shape of a setting

A setting shows what there is to choose without a click whenever the choices are few. Before adding one, take the
first line that fits:

| The value | Its control |
|---|---|
| on or off | a checkbox, `panel::checkbox` |
| one of two to nine short names | one segmented control, `panel::choice` |
| an amount | a slider with its value; its ends are named when the number says little |
| a colour | swatches of the usual ones, then "+" for any other (`color_field`) |
| a long or open set (fonts, languages, devices, resolutions, the themes) | a list, `panel::choice` with `Form::List` |
| a single value possible here | plain text, `panel::stated` |

`panel::choice` puts the choices beside the label, under it over the whole width when the names are too long, and
turns them into a list only when they fit nowhere: a translation or a narrow window must not hide the choices. The
star after a name is the recommended choice. Two settings that depend on each other stay in the same box, the main one
first (engine, then its version), and a name never repeats the title of its box. The code: `panel_choice.*`,
`panel_controls.h`.

A page must also be calm to look at. What makes it so, to check on a capture of the whole page:

- **one control per line, not a row of keys**: the choices share one track, in equal parts, and only the current one is
  filled;
- **one left edge for the fields of a box**: a name of one or two words, or it pushes the whole column to the right;
- **two columns of the same height**: move a box to the other column rather than leave half of it empty, and give two
  short settings one line (`panel::begin_grid`);
- **every control at the same edge in the themes with rows**: switches included, and what resets a whole group has a
  line of its own (`panel::group_reset`), or it reads as the last setting's;
- **no text that only repeats** a title, a control or the state it shows.

## What Dolphin does

**Layout.** Graphics settings fit in four tabs: General, Enhancements, Hacks, Advanced. Each tab is made of titled
groups of four to eight settings ("Embedded Frame Buffer (EFB)", "Texture Cache", "Shader Compilation"). The order
goes from the setting everyone touches (backend, resolution) to the troubleshooting one (Advanced > Debugging,
Experimental last). Hacks form a tab of their own, with a switch vocabulary ("Skip", "Ignore", "Defer"): you know you
are trading fidelity for speed.

**A setting is bound to its key.** Each checkbox is a `ConfigBool(label, Config::Info<bool>, layer)`: the label, the
INI key and its default value (`Info{{System::GFX, "Hacks", "EFBAccessEnable"}, false}`) in a single object. Reading,
writing and refreshing come from the shared `ConfigControl` class, and a setting that differs from the base is shown
in bold. Adding a checkbox takes one widget line, one key and one description. It is the model for the declarative
registry planned for our menu.

**The tooltip.** It opens after 300 ms (`TOOLTIP_DELAY`) in a balloon (`BalloonTip`), with the setting's name in bold
as its title (`SetTitle`) and the description (`SetDescription`). Descriptions are grouped in one `AddDescriptions()`
function per tab, separate from widget placement.

## Anatomy of a Dolphin tooltip

Three paragraphs, always in this order:

1. **What it does**, in one sentence, in the present tense, starting with an action verb: "Ignores any requests from
   the CPU to read from or write to the EFB."
2. **The cost and the gain**, concretely: what improves, what it costs (GPU, speed, waiting), what may break and how
   often. The quantifiers are honest and graded: "greatly", "slightly", "a small number of games", "rarely", "has no
   impact on performance". When an option rules out another, it says so ("If this setting is enabled, GPU Texture
   Decoding will be disabled").
3. **"If unsure, ..."** in an accent color: the value to keep when you do not know. Nearly every checkbox has it.

For a list, each choice has its line in bold with its cost in brackets ("**Bicubic** – [16 samples]"), then its use
("Good when rescaling between close resolutions"). For a grayed-out setting, the reason is added to the description
at display time ("The %1 backend doesn't support...", "disabled by Arbitrary Mipmap Detection"). Jargon is spelled
out once ("embedded frame buffer (EFB)"); a hack is called a hack.

## The rule for our tooltips

Our `panel::tip` already has Dolphin's layout: a bold title, a description, "Speed" and "Quality impact" lines, a
recommendation in blue, the apply mode in amber (`split_tip`). What changes is the writing:

- **Sentence 1, what it does**, for an anime viewer and not for an engineer: "Adds frames between the anime's
  frames", not "interpolates with optical flow". An acronym is spelled out the first time.
- **Sentence 2, what you see**, in experience terms: smoother, sharper, less flicker, a wait at first launch, a
  possible artifact and when (pans, burned-in text).
- **Numbers**, where Dolphin stays qualitative: `Speed:` and `Quality impact:` carry a measurement when there is one
  ("about −30 % frames per second on an RTX 4070 Ti at 1080p", "+400 MiB of video memory"), with the card. Without a
  measurement, a graded word ("negligible", "slight", "strong"), never an invented number. Video memory is a separate
  field when it matters (GMFSS, 4K).
- **Links between settings**: what the checkbox disables, what grays it out, on which card it appears.
- **`Recommended:`** on every setting, like Dolphin's "If unsure", with the condition when there is one ("on with an
  RTX 40").
- **The apply mode** comes from the entry (`panel::Apply`), not from the text: never write "after a restart" in the
  description.
- A list: one bold line per choice, its cost, its use, like Dolphin's resamplers.
- Short: three to six lines at a 28-character width. What does not fit goes into the documentation.

## For the declarative registry (planned, not built)

Each setting would become an entry: `play.toml` key, label, tooltip, page and group, display condition (for example "RTX
under CUDA", written once), reason for graying out, apply mode, and kind (setting or trial, trials going to
Advanced). Like `ConfigControl`, a shared function draws the checkbox, its tooltip and its badge from the entry, and a
setting that differs from the default can be shown in bold. A test checks that each entry has its translation, its
recommendation and its apply mode.
