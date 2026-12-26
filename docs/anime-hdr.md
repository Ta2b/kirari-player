# Anime HDR grade

One HDR: the anime grade. It changes colors and levels, pixel by pixel, and invents no detail: a global curve, the
same for the whole image and from one frame to the next. Shaders: `src/render/shaders/` (`grade-pass.glsl` and its
table `grade-table.glsl`; `emitters.hook` for the detector); output settings: `src/render/output_tune.h`.

## One pass and one table

The grade is one compute pass (`src/render/grade_pass.h`): the light of the source, the anime pass (lift, deep blacks,
contrast, saturation, shoulder), one read of a table, the true black, the clip at the display's peak. It works in tiles
of 64 × 32 pixels, each computing once the luminances the grain step reads around its pixels.

- **The table** holds what follows from a pixel's light alone, as a PQ code: the light and the saturation of colors,
  drawn from the curve of grays that the LUT stack, its softened toe ([`luts.md`](luts.md)) and the compression toward
  the display give; and half the slope the grain step puts the grain back with. 161 nodes a side, 16 bits a channel,
  33 MB, filled on the GPU at the first image, then after a change of LUT, slider or display. The clip at the peak stays
  in the pass: a corner would not survive the interpolation. On an SDR output, no table: the pass brings the grade back
  to SDR pixel by pixel.
- **Its axis** is a polynomial of the logarithm of the light, whose nodes fall on the grid of the 33-point LUTs, where the
  stack folds (`src/render/grade_axis.h`). Four of them: the brightest light of the grade picks the finest that covers
  it. A line between two nodes stays on one side of a bend: the fill moves each node against it by a twelfth of its
  second differences, which centers the error.
- **Two ways in**: straight from the source's image (`Grade::draw`, for the grade before the warp), or as a hook of
  libplacebo's renderer when there is more to do than curves and a matrix (deband, emitters, unusual transfer, tone or
  gamut mapping).
- **Accuracy**, against the whole grade in double precision (`tests/unit/render/grade_reference.h`; ΔE ITP, 1 is about
  the least one sees): 0.06 on average, under 0.62 for 99 % of the colors and 3.3 at most over a grid of 48³ colors,
  0.03 to 0.15 and 1.2 on a drawing with its grain and its lines, sliders moved included. On 18 frames of anime, 0.05
  to 0.16 on average and 0.20 to 0.96 for 99 % of the pixels.
- **Cost** for one 4K source, HDR with its looks: 0.56 ms on an L4 and 0.89 on a Tesla T4, both held at 900 MHz (3.25
  and 4.76 in six passes); 0.65 and 1.13 with the true black; 0.50 on an SDR output (L4). Filling the table took about
  8 ms there, once, when it walked the LUT stack. It no longer does with the sliders of the LUTs at 0, and walks it
  twice otherwise: on lavapipe, 1.8 s became 0.4, and 2.1 became 4.4 with a slider moved.

## Highlight and light detector

The old detection (block map, sparks, glows, memory, `--effect-*` trials) was removed (it left white blotches), then
redone from scratch on a smooth multi-scale Gaussian pyramid (`emitters.hook`), with no 8 × 8 grid and no temporal
memory, evaluated on the clean SDR BT.709 signal before the LUT stack:

- **A 1/4 → 1/64 pyramid, independent of resolution** (`AJG_EMIT_Q` at 1/4 of the image, capped at 480 × 270: beyond
  1080p, the source taps spread out accordingly, so 1080p, 1440p and 4K see the same field; then separable blurs
  `FINE` and `MED` at 1/4, `WIDE` at 1/16 and `FAR` at 1/64) carrying four channels: `maxRGB` level, BT.709
  luminance, an incandescent-core seed (`min(R,G,B) ≥ 0.64` with `maxRGB ≥ 0.92`, extended to pure neons and very
  saturated orange-yellow fire and beam cores) and a clear chromatic corona (including indigo/blue-violet magic auras,
  excluding peach/pink skin tones, daytime blue sky and azure clouds).
- **Three confidence paths at 1/4** (`AJG_EMIT_M0`, then separable Gaussian smoothing `AJG_EMIT_MASK`):
  1. *chromatic path*: a core inside a local corona (`FINE`/`MED`/`WIDE`), filling the center of large beams and
     explosions by continuous framing over two radii in `WIDE` (never jumping a dark area nor reading the global mean
     `FAR`), a colored halo seeded by a nearby core, and fire plumes; bright daytime shots, wide sunset skies and large
     full-screen flashes are filtered out;
  2. *achromatic white path*: very certain compact white lights (white lasers, orbs, headlights in a dark shot,
     `FINE.g ≥ 0.97`, local peak against `WIDE.g`), with no false positive on gaps in cloudy skies;
  3. *colored night path*: small colored lights without a white core in a dark scene (`WIDE` and `FAR` dark, high real
     luminance, no false positive on diffuse red clothes or faces).
- **Full-resolution refinement and HDR lift**: the last pass of `emitters.hook` modulates `AJG_EMIT_MASK` by the
  pixel's lightness (a sharp stop on ink lines and nearby skin) and adds a fine cold aura (green/cyan/magenta) around a
  thin core. The continuous mask (0 to 1) goes in the alpha channel to the grade's pass, which lifts the emitters, hue
  kept, into the headroom between `kwin_surface` (400 nits by default) and the display's peak (`kwin_peak`), with a soft
  shoulder above 88 % of the peak, then sets alpha to 1 again.

### Place in the video chain

The detector runs in `Grade`, always **after TemporalFix** (and after SPAN when SPAN is active), never on the raw
source:

- **HDR10 or SDR playback with motion RIFE or DistilDRBA** (without Anime4K or AV1 grain): the "grade before the warp"
  (`PlaceboSourceGrader`, `src/chain/run/upscale_span.cpp`) runs the full grade, highlight detector and HDR lift
  included, **once per source frame**, right after TemporalFix (and after SPAN when it is active) and before the warp.
  Without SPAN, it grades a copy of each source at the working size (`graded_copies`,
  `src/chain/run/upscale_shot.cpp`), TemporalFix included; DistilDRBA then uses its motion variant (same graph, final
  warp redone outside the network) so that the warp reads those copies. The interpolator then warps frames that are
  already graded, in the output's space (PQ BT.2020 in HDR10) (3 RGB channels, without carrying a 4th mask channel in
  the ring, while keeping the crest of fine sparks in motion).
  Its input is awaited on the host before the grade is submitted: submitted at once, the grade waits for CUDA in
  libplacebo's only queue, the screen's, and each composition sent meanwhile stays behind it. The host reads the
  semaphore's counter, because NVIDIA's driver under Linux wakes it up to 10 ms late (`semaphore_wait.h`). Images per
  second in motion, out of 165, median of four or five runs of 6 s (L4 at 900 MHz, about an RTX 4060; driver 580.82.07;
  1080p to 4K, TemporalFix at full size + SPAN b8f64 + RIFE 4.25 ×7, HDR grade with its looks): 70.5 by the driver's
  wait, 133.2 by a wait in the queue, 154.6 and 155.2 by the counter. Windows keeps the driver's wait: not measured.
  The flash limiter and sharpening stay on the screen, after that grade. In HDR10 they read the source's light back
  through its curve on grays (`src/render/grade_curve.h`) and act as on the path below: sharpened in PQ codes, a
  40 / 235 edge at 50 % rose to 1,010 nits on a 361-nit flat instead of 410 (lavapipe, shipped LUTs).
  So does the display's enlargement (`src/render/graded_scale.h`): libplacebo enlarges an HDR image in its PQ codes,
  and the same edge without sharpening, ×1.5, rose to 570 nits on a 360-nit flat instead of 388; it now gives 387.
- **Playback without the "grade before the warp"** (GMFSS, Smooth, RIFE in its image variant, `--rife-image` or under
  Vulkan without the fused engine, warp before SPAN, no interpolation, Anime4K or active AV1 grain) **and export**
  (`Grade::Target::Yuv`, `PREOUTPUT` pass before YCbCr encoding): the grade and the detector run on each presented or
  exported frame, after interpolation. Without interpolation, a frame presented again on screen reuses its kept
  composition.

On an SDR output too. Grading at every presentation cost 20 % of playback under Vulkan there (RTX 4070 Ti, Windows,
driver 621.14: 134.6 fps without the grade, 108.3 with). Measurement of the trial (same machine, Nia
Liston S01E06 at 300 s, 15 s per pass, five ABBA pairs): 97.9 → 111.0 fps on average (+13 %), winning in all five
pairs (+7.7 to +17.4); a first series on a local build gave +12 %. The card drifted from 90 to 107 fps without the
trial during the series: by the bench's strict rule, the control's spread exceeds the effect. Kept on the paired
analysis (t ≈ 7) and the mechanism: 357 sources graded once instead of 1,455 to 1,600 presentations. SPAN and
TemporalFix gain too (17.0 → 15.2–15.6 ms, 10.0 → 9.2 ms), with fewer graphics passes at the same time.

A source is graded before the screen reaches its shot: the first one of a shot takes the previous shot's grade. In SDR,
it only differs by `fs_apl`, hence by `tm_top`, which only bends the top of the range (above 90 % of the surface white,
`ajt_curve`): less than 0.5 % difference up to the surface white, and nothing above it without the highlights, which
are off in SDR (`emit_strength = 0`). Measured: under a software GPU (lavapipe, RIFE 4.22 lite, lamp clip, four cuts),
0 pixels change at the cuts; on the RTX 4070 Ti (4K capture of the first source after the cut at 5:07.93),
51.5 dB against the screen's grade, 98.3 % of pixels within 2 codes, RGB means within 0.07 code. Grading shots ahead
was therefore not kept.

Warping the mask separately as a 4th channel would add +33 % bandwidth on the tensors and risk misalignment at
occlusion boundaries, with no gain over the grade before the warp (main playback) and the measured cost per frame
(+0.028 ms in 4K).

### Cost, limits and diagnostics

- **Cost**: through the renderer, on an L4 at 900 MHz, 3.6 ms for a 4K source with it and 2.5 without (4.8 and 4.7 when
  the grade had six passes): its last pass writes the whole image again, with the mask in its alpha.
- **HDR10 output only**: on an SDR output or with `--no-hdr-metadata` (without `kwin_match`), the detector is not among
  the hooks.
- **Known limits**: achromatic white sources in bright daylight are deliberately treated with caution (to avoid any
  false positive on clouds, snow and white clothes).
- **Setting**: Video > Image > Brightness > "Bright lights (experimental)" (off by default: too many skins and whites
  taken for lights; grayed out on a source that is already HDR or on an SDR output), saved in `play.toml` under
  `[hdr]` (`bright_lights = true`), applied live. The old `emitters` key, written as on in every file, is ignored:
  everyone starts again with it off. A trial in the registry (`hdr.bright_lights`): kept, made the default or
  deleted once the false positives on skins and whites are judged on the 31 clips below.
- **Options (`--debug`)**: `--no-emitters` turns the highlights off for this playback only (the saved setting is not
  overwritten), `--emitters-mask` shows the mask's heat map (playback and HDR10 export, a diagnostic tool: no setting
  in the menu).
- **Checks**: `tests/unit/render/emitters_gpu_test.cpp` (276 GPU assertions) and visual validation on 31 varied anime
  clips.

## HDR or SDR output

It follows the system (`system_hdr`, `src/chain/plan/hdr_output.h`) from the opening of the window (`opening_hdr`),
on the home screen and during playback: read again at each change the system announces, and every 2 s on Windows, 10 s
elsewhere (`kPeakPollUs`), for a system that says nothing:

| Situation | Output |
|---|---|
| System HDR on, peak ≥ 350 nits | HDR10, anime grade |
| HDR off, or peak < 350 nits, or `--sdr` | graded SDR |

The SDR output is graded for a fixed peak of 1,000 nits, like the export, whatever the display's HDR peak.

Video > General > HDR: Auto (the default), On, Off (`hdr_wanted`). A source that is already HDR (PQ, HLG) is never
graded. `--hdr-metadata[=NITS]` (a tool) sets the SDR brightness KWin's compression is matched to, instead of reading
it from KDE. `--no-hdr-metadata` (fallback, until 2027-01-31) outputs without metadata and leaves the compression to
KWin (Windows: none); there is no measurement yet. Measurement plan: HDR10 captures with and without it under KDE and
Windows 11, on a 1,000-nit display; deleted at its date unless a capture shows the grade's compression losing to
KWin's.

"System HDR during playback" (`video.system_hdr`, off by default, `src/app/play/screen/playback_hdr.h`) turns on HDR for the window's display only at the start of a video, on a separate
thread, then restores it as it was: at the end of the video, when the display changes, when the option or the HDR output
is turned off, and at the next launch after a crash (`windows-hdr.txt`, or `system-hdr.txt` on Linux). The output switches to HDR10 at the next
reading, as for a manual switch. Three systems have a switch: Windows; KDE Plasma 6, through `kscreen-doctor`, which
turns the wide color gamut on with HDR (`kwin_hdr.h`); GNOME 48 and later, through Mutter's
`org.gnome.Mutter.DisplayConfig` (`mutter_hdr.h`). Elsewhere the box is grayed out.

## Levels on screen (HDR10, 1,000-nit display)

- Surface white as a % of the display's peak (`hdr.white_level`), 40 % by default (400 nits, the level of the old
  Auto), the top left to the lights. At equal saturation, higher whites wash the image out: from 400 to 690 nits, the
  Oklab chroma / lightness ratio of bright scenes drops by 20 % (25 frames, same grade, measured). From 20 to 100 %:
  lower, a calmer image, which spares OLED panels that dim large bright areas (ABL); higher, the curve relaxes towards
  identity and the top of the highlights clips at the peak. Never under the reference white (203 nits, or KDE's SDR
  white): 40 % of a 400-nit display would be 160 nits, darker than the desktop. The old keys (`surface_level`, as a %
  of the stack, and its Auto) are ignored.
- One curve for grays, and every color at its light (`curved_gray`, `output_tune.h`; `kg_vivid`, `grade-table.glsl`),
  always on, from the color of the pixel alone. The stack and the compression gave each level and each hue a light and a
  saturation of its own; colors now take theirs from a few smooth laws, and the stack only draws the curve of grays.
  Computed in double precision for a 1,000-nit display, 40 % of surface white:
  - *Grays*: their local contrast (slope in log) went from 0.9 at RGB 100 to 2.5 at RGB 160 and back to 1.0 at RGB 210.
    A face indoors stayed at its SDR level, and a gradient of skin or sky took steps of 2.7 ΔE ITP there (1.05 in the
    source). From RGB 40 to the source's white, the slope now goes in a straight line from 1.12 to 1.42: RGB 128 comes
    out at 60 nits (42 before, 39 in the source), RGB 160 at 127 (102), a shirt (RGB 243) at 509. The toe does not move,
    nor does the white: 1.5 times "Surface white" (600 nits by default), never above the display's peak. The curve is
    drawn on the look with its LUT sliders at 0; a slider moves a gray as much as it moves the look's.
  - *Colors* get the gain of a gray whose level lies between their luminance and their brightest channel (share 0.80,
    0.35 on skins). Pink hair (200, 130, 165) goes from 78 to 129 nits, blue hair from 74 to 123, a skin at dusk from 83
    to 128, a violet of magic from 106 to 117, the orange of a fire from 216 to 240. A paler color is never clearly
    darker than a vivid one of its hue.
  - *Dark vivid colors* (blood, night, magic) get up to 57 % more light than grays, the purer the more: with the same
    gain as grays, a red scene lost a third of its light. The stack's own light stood still from (0, 0, 140) to
    (0, 40, 140), 7.5 nits when the source rises by half, then jumped: 7.1 to 10.8 nits now. The purest reds and blues
    between RGB 60 and 100 lose 16 to 29 % of the light it gave them; violets of that level gain 5 to 32 %.
  - *Saturation*: the chroma over the lightness (Oklab) gains 1.8 times at most, 1.3 to 1.6 on skins and browns, about
    half as much in the dark. It slows down near the edge of P3, which only the purest colors of the source reach
    (`gamut_widening.h` says how much further P3 goes at each hue). The stack and a gamut expansion after it carried
    colors past P3, where the display cuts them and their shades: up to 19 % of the pixels of 18 frames of anime (sky,
    neons, night blue), none now. The average saturation of these frames stays within 0.93 and 1.07 times what it was,
    their light within 1.00 and 1.06.
  - *Browns in the dark* gain 1.2 to 1.3 times their chroma. The stack gave 2.2 to 3; a first limit stopped at RGB 45,
    and a leather chair (66, 39, 39) or a stone wall (64, 39, 31) still turned blood red at 1.9.
  - *Hues* are the source's: the stack turned a violet by 13°, a neon pink by 10, a flame by 7.
  - Two neighboring colors come out 3.2 times further apart than in the source at most (5.6 before, over a grid of 30³).
    Grain keeps its contrast in the source, and the chroma noise of flats comes out lower: 2.8 to 2.2 ΔE ITP on a brown
    leather, 1.9 to 1.6 in a golden hall.
- Extended colors, always full and without a setting (the HDR grade should use the display's gamut; Video > Image >
  Colors > "Anime grade", off, gives the source's colors). HDR output only.
- Pure black at 0 below RGB 4, a softened toe up to RGB 48.
- No per-shot exposure (it made the same set jump between two shots); in SDR, the highlight headroom still follows the
  shot, changed at the cut frame. `--no-anime-shots` (fallback) keeps it fixed in SDR as in HDR; no figure was
  recorded for the per-shot headroom, which is decided by 2027-01-31 by eye on the cut clips of
  `tools/bench/clips.toml` (`--snapshot` with and without it, SDR output).
- `tests/unit/render/grade_chain_gpu_test.cpp` checks these levels on the shipped LUTs.

## Export

The export keeps the grade (`export_grade`, `src/app/play/export/export_job.h`): HEVC, AV1 and lossless in HDR10 (PQ
BT.2020, 1,000-nit peak); H.264 in graded SDR BT.709. Its deep blacks follow the average key of the series, as in
playback: the median of the shots, known whole before the first frame (`graded_export`,
`src/app/play/export/export_grade.h`). No true OLED black, no flash limiter
([`flash-limiter.md`](flash-limiter.md)) and no per-shot curve in export.

The export grades each output frame, interpolated ones included, where playback with the "grade before the warp"
grades each source and warps graded frames; the Export panel says the highlights of interpolated frames can differ,
not measured. Kept (audit 5, G04): it is not precision given up for speed (grading every output frame costs more),
and it is the order playback itself takes in every chain listed above without the grade before the warp.

## Pre-analysis

`media/shot_probe.h` splits the video into shots ahead of playback (`media/shot_cutter.cpp`: a jump beyond 0.28 or
2.5 times the recent motion, a shot of at least 160 ms). The grade reads each shot's light from it, interpolation its
cuts.
