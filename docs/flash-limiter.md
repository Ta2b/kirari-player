# Flash limiter

"Limit rapid flashes" (`flash_guard`, on by default) dims, at display time, the whole image while it flashes enough
to trigger a photosensitive epileptic seizure. It applies to any source (SDR, PQ, HLG) and any output (HDR or SDR),
with the grade on or off. The checkbox is in Video > Image > Flashes, outside the HDR area that is grayed out on an SDR
output.

## What is dangerous

The rules are those of Electronic Arts' IRIS tester (ITU-R BT.1702, Harding tests), with thresholds 30 % lower: IRIS
judges for a television with a 200 cd/m² white, while an HDR display shows SDR white higher (265 cd/m² on a QD-OLED
panel) and its highlights far beyond. The night lightning of Re:Zero S4E18 (3:37) stayed at a 0.09 difference, under
IRIS's 0.1, and looked blinding.

- **A flash**: two opposite transitions of the image's mean luminance. A transition counts if the mean moves in one
  direction by at least 14 cd/m² (IRIS: 20) (differences accumulated over one second at most) and the darker of the two
  frames is below 160 cd/m²; a difference only counts if a quarter of the screen carries it, cells that moved in its
  direction by at least half of it, or by 7 cd/m² (half the threshold) when that is less: a moving background does not
  count, and a very bright core does not hide a full-screen flash (`media/flash_guard.h`, the IRIS transition).
- **Red flash**: the same on the mean of saturated red (R/(R+G+B) ≥ 0.8, (R−G−B)×320), threshold 14 (IRIS: 20).
- **Frequency**: more than three flashes in one second; or, over five seconds, four transitions per second held for
  four seconds (extended sequence, BT.1702 and IRIS).

## Where it is measured

- **Pre-analysis** (`media/shot_probe.h`): each frame read ahead gives a 16 × 9 grid of cells (`media/flash_cells.h`) in
  linear light, nits and red. The light is the source's (SDR white at 203 cd/m²), like IRIS: the grade amplifies a
  flash, it does not create one. It is that of the whole image, black bars included: brought back to the mean light the
  grade reads outside the bars, a still character on black flashed each time an ember near the edge moved the bars. In
  SDR, the curve is sRGB's, like IRIS: a 2.4 gamma taken to the mean light lost a quarter of the difference of dark
  grays and let the flashes of a night scene through (Re:Zero S4E18 at 3:38). `FlashGuard` judges, `FlashDimmer`
  (`media/flash_dimmer.h`) decides the frame's gain. The gains go to the shot cache (`shot_cache.h`, `kShotAnalysis`).
  In PQ and HLG, saturated red is measured on the sRGB code the point would have in SDR (BT.709 primaries, relative to
  SDR white): the PQ codes of a red fell under the 0.8 ratio.
- **Ingestion** (`media/live_scenes.h`): where the pre-analysis has not passed yet, the same on the 4 × 4 zones of the
  chain statistics, without red, with the delay of what is already shown. The zones take the source's curve (sRGB in
  SDR, as above) and are brought to the light of the whole image (`ShotFrame::screen_nits`): the measured mean times the
  share of the image outside the bars. A frame whose analysis is lost (late GPU readback) keeps the gain of the sequence
  around it.
- **Timestamps**: a repeated pts, or one behind the last by at most 0.5 s (a badly stamped stream), is skipped; a gap
  larger than 0.5 s, backward or forward, starts the history over (`pts_step`, `media/flash_guard.h`).
- **Variations**: the darker frame of a transition is the lowest of its whole variation; an opposite difference of the
  mean under 0.5 cd/m² (texture, not light) does not restart the variation.

## How it dims

- The whole image goes down by one gain for the whole sequence, the way Japanese broadcasters lower the light of a whole
  passage: the difference between the darkest and brightest frames of the sequence brought down to 10 nits, never below
  20 %. The frames of the next sequence, which the pre-analysis already sees, do not count. The gain only goes down
  until the end of the sequence; a flash too strong for 20 % is capped on top of that, frame by frame, at the bottom of
  the sequence plus 10 nits (10 for red), never below 2 %. The bottom is the one shown: in a red strobe, the red frame,
  under its own cap, is far darker than 20 % and the white one follows it down, its own red with it. A per-cell gain
  (the first version) made moving blotches; the whole image was chosen instead.
- The gain only lowers the light, the same on R, G and B: hue and lines are kept.
- Edges: the pre-analysis knows the sequence ahead (it delivers each frame 7.15 s after reading it, the time to
  conclude an extended sequence and go back to the cut before it). A known shot whose gains are still held back takes
  the lower of the pre-analysis and ingestion gains. Dimming starts from the cut that precedes the first dangerous transition by less
  than one second, otherwise from a 150 ms ramp. It ends at the cut that follows the last flash, so that the next shot
  is left alone; without a cut there, it holds one second after the last dangerous instant, then until a cut that
  comes less than 4 s later, otherwise it comes back up in 1 s. The ingestion, which does not see whether flashes go on
  after a cut, always keeps the hold. Two sequences less than 3 s apart make one. The light does not come back up
  between two bursts (Re:Zero S4E18 at 17:54), between two bright frames (a cap per frame) or before the end of the
  scene.
- The shot cache carries the analysis version (`kShotAnalysis`): it goes up with every change to the limiter,
  otherwise an already watched video keeps its old gains.
- On screen (`render/flash_dim.h`): a libplacebo hook on RGB, before Anime4K, sharpening and the grade, in linear
  light. The HDR10 grade stretches dark grays: the 10 nits left between two frames of the source could be shown as 21.
  The gain goes down until they are 14 at most over a dark frame of 32 nits (`graded_flash_gain`), by that much up to a
  gain of 0.4, by less above.
- A frame graded before the warp ([`anime-hdr.md`](anime-hdr.md)) reaches the screen with the light of its grade, not
  the source's the gains are computed on: applied to it as is, they left up to 146 nits of a flash between its two
  frames instead of 6 to 13 (lavapipe, shipped LUTs, peaks of 600 to 2,500 nits). In HDR10 the gain goes through the
  curve of the grade on grays (`render/grade_curve.h`), by the pixel's luminance: the light left is the one the grade
  gives the dimmed source (within 1 nit on grays, 4 on vivid colors). In SDR, the grade is close to the
  identity and the gain stays as is: 9 to 10 nits left either way at the default contrast, 15.4 at the most with
  "Contrast" at 200 %.
- An interpolated frame takes the lower of the gains of the two sources around it, up to the longest gap interpolation
  fills (`kMaxPairGapUs`, `core/frame.h`).
- The film of a telecined source is evened out for display from wherever playback started: its shots and its gains are
  dated by the file's own timestamps, the same for playback and for the pre-analysis. Of a drawing's duplicates, the two
  do not always drop the same one: the gain of a frame also holds over those the pre-analysis dropped after it.
- A source is looked up by its own timestamp, not by the vsync Fast mode shows it at on a fixed-rate display: one vsync
  before a cut, the first frame of the sequence would take the gain of the scene before it.

Judging the grade's light, a quarter of a 10° field (WCAG) and a Michelson contrast above 160 cd/m², cell by cell,
was tried and dropped: the ordinary motion of anime passed for flashes (Sintel: 490 s flagged out of 888) and some
cells were dimmed permanently. The IRIS transition and a single gain replace it.

The old limiter (grade peak capped at 250 nits for one second, HDR output only) is removed: it darkened the whole
image, reacted after the fact and let SDR, HDR sources and red flashes through.

## Limits

- The export does not apply it.
- A pure red that flashes against no red at all keeps a red difference above the threshold: only 0.05 % of its light
  would bring it under, and the image never goes below 2 %.
- The thresholds are television's (BT.1702): a very large, close display, or a very bright HDR display, is outside the
  standard's frame. The limiter remains a protection, not a medical guarantee.

## Checks

`tests/unit/media/flash_guard_test.cpp`, `flash_light_test.cpp`, `flash_dimmer_test.cpp`,
`tests/unit/render/flash_dim_gpu_test.cpp`. IRIS (EA, built separately, default settings) serves as an offline oracle.
The ends below date from when the hold ran past the cut that ends the flashes; they can now come up to a second and a
half sooner. Seven synthetic SDR clips at 640 × 360, 24 fps, two free animated films and two Re:Zero sequences:

| Clip | IRIS | kirari |
|---|---|---|
| Full-screen black/white, 5 Hz, 3 s | fail (flash) | dimmed from the first frame |
| Full screen, 2 Hz, 3 s | pass with warning | nothing |
| Extended sequence, 2.5 Hz, 7 s | fail (extended sequence) | dimmed from the second flash |
| Square of 25 % of the screen, 5 Hz | fail (flash) | dimmed |
| Saturated red against a gray of the same luminance, 5 Hz | fail (red) | dimmed |
| Dark flash 10 % ↔ 20 %, 5 Hz | pass | nothing |
| Square of 10 % of the screen, 5 Hz | pass | nothing |
| Sintel (Blender, 888 s) | pass with warning | 2 s dimmed (250.9–252.8 s) |
| Big Buck Bunny (Blender, 597 s) | pass with warning | nothing |
| Re:Zero S4E18, 3:30–4:05 (night) | fail (flash) 3:38–3:40, warning from 3:38 | 3:37.2–3:41.8 at 20 %, from cut to cut |
| Re:Zero S4E18, 17:50–18:30 | fail (flash) 17:54–18:01 | 17:53.8–18:05, 5 to 20 %, without coming back up |
