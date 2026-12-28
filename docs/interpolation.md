# Interpolation

The player creates frames between two source frames to follow the display's refresh rate.

| Motion engine | `[interpolation] engine` in `play.toml` | Compute engine |
|---|---|---|
| RIFE 4.25, RIFE 4.22 lite | `rife` | CUDA, Vulkan |
| DistilDRBA v2 lite | `distil_drba` | CUDA, Vulkan |
| GMFSS (Fortuna Union or AnimeRun), alone | `gmfss_union` | CUDA, Vulkan |
| GMFSS (NeuFlow v2), alone | `gmfss_union` | CUDA, Vulkan, up to 2560 × 1080 |

GMFSS has three versions (`interpolation.gmfss_version`): Fortuna Union, the default, and two on trial. All ship with the
player, each with its own two graphs beside RIFE's (`gmfss_fortuna_union_*.onnx`, `gmfss_animerun_*.onnx`,
`gmfss_neuflow_*.onnx`); the menu offers those that are there.

- **AnimeRun**: the same network with other weights, the same cost and the same fidelity to the exact calculation. Known
  defect of both, stronger with AnimeRun: a green veil on some flashes.
- **NeuFlow v2** estimates the motion in GMFlow's place, with a fusion trained again for it: a pair that follows takes
  16.4 ms instead of 39.9 at 1080p on an L4 at 900 MHz under CUDA, 12.8 instead of 24.4 on an R9700 under Vulkan, a
  created image as long. The network fails on larger pictures (`neuflow_fits`): there Fortuna Union plays, and a
  notice says it. Its wiring in GMFSS (one iteration at a sixteenth, eight at an eighth, half of the picture's size)
  is our reading of a closed one.

The decision is made by eye, in motion.

RIFE 4.26 and 4.25 lite are retired: a `rife_model` naming them falls back to 4.25 or 4.22 lite
(`src/chain/plan/interp_retired.h`). Fused RIFE no longer takes a block reduced beyond 1/8, nor 4.25 lite's
interleaved glue; `--rife-model` reads another file if padding to 32 is enough for it. RIFE/GMFSS blends are
abandoned (variable cadence).

The picture is padded to the multiple that the coarsest scale of each network asks for: 32 for RIFE (`kRifeAlign`), 64
for DistilDRBA and GMFSS (`kDrbaAlign`, `kGmfssAlign`).

Retired for a loss without a measured gain (audit 5, G04):

- DistilDRBA's flow at scale 0.5 (`distil_drba_v2_lite_s05.onnx`), taken from 2160 estimation rows: 3.8 to 4.4 dB
  less on a simple motion on the quality bench, a gain measured only on the processor (34 to 41 % less time), never
  on a card. DistilDRBA now estimates the whole flow at every size; the file is no longer shipped nor read.
- The per-pair scale (`interpolation.lighter_fast_pairs`, third notch of "Motion precision"): strong pairs estimated
  at half RIFE's size by a second engine. Frame by frame it lost 0.03 to 0.09 dB on strong pairs (processor, 13
  November 2026), but in playback on the RTX 4070 Ti it was judged clearly worse by eye (sharpness changing from one
  frame to the next at 165 Hz, the half size kept one pair too long after a fast pair, up to 12 dB on a calm one);
  its gain was never measured. The key is ignored in an old `play.toml`.
- The motion at 720p (`interpolation.motion_at_720p`, "Motion precision"): RIFE, DistilDRBA and GMFSS estimated
  their flow on a 720p copy beyond 720 working rows. Its GPU gain was never measured, slow pans could waver, and
  GMFSS there had no Vulkan counterpart, so the kernel verdict did not judge it (audit 6, H04). Motion is now
  always estimated at the working size; the key is ignored in an old `play.toml`.

## When it runs

- From 23.976 to 30 fps, within 0.5 % at both ends (`anime_rate`, `src/chain/plan/source_fit.h`). The average decides,
  once for the file: an episode that mixes 23.976 and 29.97 is interpolated from start to end, each pair over its own
  gap. A source at 50/60 or 12/15 fps plays without it, in playback as in export.
- SPAN upscales each source frame once; the network outputs a flow and a mask, and the warp deforms the upscaled
  frames at the output size.
- Held drawings (a frame identical to the previous one) do not run another pass; the cuts found by the pre-analysis
  stop interpolation.
- The signs an ASS script places source by source (one line per source, each with its `\pos`) follow the interpolated
  picture: their position, angles, scales, clip and colors are taken between the two sources (`src/subs/sign_glide.h`).
  A line that animates by itself (`\t`, `\move`, `\fad`) keeps the script's time. On a pan of 12 pixels per source at
  ×6, the sign was up to 6.15 pixels away from the picture; it is now under 0.1. Eight blurred signs that zoom and turn
  at once cost 3.3 ms per output frame in 1080p on a server CPU, 11.8 ms in 4K.

## Held drawings: three rhythms

A character drawn on twos moves over a background that moves at every image. RIFE and GMFSS offer three choices
("Held drawings" in the menu); DistilDRBA keeps poses by itself.

- **Keep poses** (the default): the method of DRBA, the ratio of each point's motion to the previous image to the sum
  of that and its motion to the next one. A point that was held in the previous pair keeps its drawing until the middle
  of this one, then takes the next; a point that moves regularly slides. RIFE reads the ratio when it warps
  (`kernels/spec/poses.h`). GMFSS scales the six motions of the pair by it before its fusion splats them
  (`kernels/spec/gmfss_poses.h`), the ratios computed once per pair from the motions at half size; its IFNet keeps the
  instant of the image. After a cut or a seek, the pair is warped plainly.
- **Plain warp**: every point at the instant of the image.
- **Smooth**: a whole image that repeats is one pair, from the held drawing to the next one, and its motion lasts the
  whole hold. Over a background that moves, no image repeats and it plays like the plain warp.

GMFSS on Re:Zero's drawings, a character on twos over a pan built with known images in between, exact network on the
processor, plain warp → poses kept: the character 15.2–18.8 → 23.9–30.5 dB, the background 1 to 5 dB more. The judgment
by eye, in motion, is still to come. Cost at 1080p on an L4 at 900 MHz: 0.058 ms per pair and 0.053 per created image
under CUDA, 0.066 and 0.045 under Vulkan.

The image after the next one does not help DRBA: on 32 pairs where the drawing is held, the result is the same. It
only changes the points whose speed changes (43 % of those that move), by 2 px in the median and 7 px at the 90th
percentile at 1080p, for an image of delay more (42 ms). Decision: not used.

## Auto mode

Fast (the default) has neither a multiplier nor a target rate: each frame goes out as soon as the GPU can deliver it at
the moment it will be seen, at a spacing at least equal to the measured service time × 1.10 (`src/core/free_rate.h`,
`free_grid.h`). A frame lost on screen widens that spacing (back-pressure); a card that cannot keep up at all turns
interpolation off for the video (`src/app/play/live/motion_cut.h`, "Turn off if the graphics card can't keep up"
checkbox). On a fixed refresh rate display, "Frame pacing" picks Highest rate (the default: the highest throughput, at
irregular intervals) or Steady (a whole number of refreshes between two frames); no effect with VRR. On an RX 6500 and a
60 Hz display: 50 fps with Highest rate against 30 with Steady (measured).

GMFSS estimates a pair's motion once, before its first image. That step is measured apart from an image
(`FreeRate::pair_cost`), and the plan is a number of images per pair: what fits between two sources, spread before the
source, which is shown as is (`FreeInputs::created`). Shared out over the images, the step held the plan at one image
per pair. Simulated on `free_rate.cpp` and `free_grid.cpp` with the times of an R9700 at 1280×768 (17.2 ms per pair, 9.2
per image), 23.976 fps at 165 Hz, one pair in seven held: 34 → 68 frames per second.

Only the display, the user's FPS limit and the card bound it: a pair holds up to 48 instants (`kMaxInstantsPerPair`,
`src/core/cadence.h`), more than a 1,000 Hz display asks for at 23.976 fps, with every engine, GMFSS included. Whole
player on an L4, 1080p source, displays simulated at a fixed refresh rate (`--display-hz`), frames per second in motion,
two runs each:

| Display | DistilDRBA, no upscaling | RIFE 4.25, no upscaling | DistilDRBA, small SPAN, HDR grade in 4K | RIFE 4.25, same |
|---|---|---|---|---|
| 360 Hz | 355, 355 | 351, 352 | 343, 342 | 271, 258 |
| 540 Hz | 528, 529 | 506, 436 | 357, 353 | 277, 290 |
| 720 Hz | 687, 687 | 554, 545 | 367, 367 | 296, 291 |

GMFSS was held at 48 fps by default. Small SPAN, HDR grade in 4K, 165 Hz, four alternated runs with that limit, then
without, frames per second in motion (never more losses without it):

| Working size | L4 held at 900 MHz, about an RTX 4060 | L4 at its free clock |
|---|---|---|
| 1080p | 25.0 → 31.6 | 27.6 → 35.7 |
| 720p | 31.1 → 42.3 | 40.8 → 50.9 |
| 540p | 42.2 → 54.4 | 47.9 → 82.6 |

A card that does not hold the chain at the size of the source works at a lower one, "Working resolution", with upscaling
(`work_height`) or without (`work_height_off`, the source's size unless the user lowers it): every stage then computes
the smaller image, which the display enlarges (`chain_work_size`). Whole player on a Tesla T4 held at 600 MHz, a slow
card, under Vulkan with matrices, 1080p source, 165 Hz, no upscaling, two runs each, frames per second in motion:

| Working size | DistilDRBA after the stabilization ("Normal") | RIFE 4.25 |
|---|---|---|
| 1080p | 42.4, 44.5 (142 and 102 frames lost) | 47.8, 47.8 |
| 720p | 107.9, 105.2 (none lost) | 115.4, 110.6 |
| 540p | 146.0, 143.3 (none lost) | 125.7, 125.2 |

On a fixed refresh rate, frames land on the display's refreshes, which the source frames miss. A card that keeps up
shows a source frame as is only when a refresh falls within 3 ms of it (`kSourceReachUs`), and interpolates at the
refresh otherwise. A card that does not keep up shows it as is at any refresh within half a period: one inference less
per pair, at the price of uneven steps in a pan. "Keeps up" reads the measured service time × 1.10 with its
back-pressure, the one that spaces the frames: it must fit in a refresh even with one more inference per pair (10 ms at
60 Hz, 5.2 ms at 165 Hz, for a 23.976 fps source), and half a period only comes back when it no longer fits at all
(`FreeGrid::source_reach`). VRR shows each source at its own instant and has neither. A source alone (cut, held drawing)
still goes to the nearest refresh. Simulated on `free_grid.cpp`, 23.976 fps, 20 phases of one minute, half a period → 3
ms; neither the look nor the load was measured on a card:

| Display | RMS error | Motion between two frames (even step) | Interpolated frames per second, an inference each at most |
|---|---|---|---|
| 60 Hz | 3.04 → 0.66 ms | 8.3–25.0 → 13.7–19.7 ms (16.7) | 36 → 51 |
| 120 Hz | 1.07 → 0.66 ms | 4.2–12.5 → 5.3–11.3 ms (8.3) | 96 → 103 |
| 144 Hz | 0.82 → 0.66 ms | 3.5–10.4 → 3.9–9.9 ms (6.9) | 120 → 123 |
| 165 Hz | 0.67 → 0.66 ms | 3.0–9.1 → 3.1–9.1 ms (6.1) | 141 → 141 |

A moving pair may thus end short of its last drawing and leave it to the next pair. If that one is held, its frame, the
same drawing, is shown at the next refresh instead of the one nearest to it; if it is cut, the drawing left out goes
first, at that refresh (`FreeGrid::resync_repeated`, `left_before`; with VRR too, after the minimum spacing). Simulated
with six moving pairs, then three held ones or a cut, in RMS error: 0.88 and 1.01 ms at 60 Hz (2.27 and 2.61 before),
0.57 and 0.65 at 120 Hz (0.92 and 1.05), 0.55 and 0.62 at 144 Hz (0.69 and 0.78), 0.54 and 0.61 at 165 Hz (0.55 and
0.62).

The calibration plays the chain on the card, with the stabilization the user chose but without the FPS limit (it
measures the card: its profile holds under any limit), and Auto follows what it holds
(`machine_calibration.h`); without matrix units, it measures ArtCNN C4F16, which Auto plays there. It tries SPAN + RIFE
first, from the estimated level's step, and replays a close miss but not a clear one: a card the table estimates right
is measured in one or two runs, usually one to two minutes. It always goes to its end, never cut for time: a card
hard to measure takes up to about six minutes (22 runs at worst). A card that holds the highest step is tried once
more there with the Quality models, also when only SPAN or only interpolation is wanted. On a display that shows no
frame in between (24 Hz), it measures SPAN alone and says that the display is why. Nothing is measured without the
user's go-ahead, and nothing asks for it at startup: like OBS's auto-configuration, the first-launch assistant offers
three ways (calibrate this PC, the card's estimate, or Custom settings by hand), then Video > General > "Calibrate now"
measures whenever the user likes. On a display already measured, the assistant offers to keep the profile Auto follows
in place of the estimate. Another stabilization since the measure is no reason to leave that profile (`covers` in
`src/chain/plan/auto_config.h`): its bounds may be too high or too low, the assistant says so and recommends measuring
again. When this display's profile no longer fits the machine (an older version, another card or
engine, on battery), Auto plays the card's estimate and a notice says so when a video opens, once per change and
profile (`calibration_offer.h`). Under Vulkan, a profile measured at another precision or with the other "Check the
kernels" is not followed either: Video > General says so. A new driver is not such a change: it rarely slows a card, so
the profile stays followed and nothing asks for a new measure. There is one profile per display, not per card: on a
laptop with two cards, calibrating on the other card replaces it, and the notice is heard once per card, not at every
launch. "Copy the results" puts the trials, their frame rates and losses in a Markdown table, to share, after a failed
measure too; nothing is sent. A manual setting switches to Custom and keeps the profile; "Back to the calibrated
profile", or Auto chosen in the list, returns to it with the choices it was measured with. On the
RTX 4070 Ti (4K 165 Hz display, driver 620.85.02, `kirari calibrate`, one pass), with full-size stabilization and
"Check the kernels" unchecked: CUDA holds the 1080p source with SPAN Balance and RIFE 4.25 (149 fps); Vulkan holds
720p (148 fps), not 1080p (6 to 15 fps). That run dates from when the unchecked box left SPAN with float sums, 26.6 ms
per frame instead of 15.4; SPAN now keeps its float16 sums there (19.4 ms against 15.5 with the box checked,
`engines.md`), and the calibration has not been run again. In playback under Vulkan, box checked, 1080p takes per
source frame 15.4 ms for SPAN and 12.6 ms for stabilization (the whole stage in playback; the network's window alone,
in the bench, takes 2.10 ms at half size and 7.30 ms at full size, `temporalfix.md`), plus 4.2 ms of RIFE per instant: without stabilization, 106 fps without loss; with it, 55.8 fps in
motion, but Fast drops to 30 fps in fights, where a fixed ×2 holds 48: nearly full, the GPU computes instants instead
of sources it could show. Since then, with VRR, the instant that would fall past a source gives way to the source:
with a step of about half a pair, Fast becomes a ×2 anchored on the sources, one inference per pair (simulated; not
measured in playback yet: `--stats` in a fight, the share of sources, and nsys for the RIFE inferences per pair).

## A single RIFE pass per calm pair

Beyond ×2, a pair whose motion stays under `kSingleRunMotion720` (15 px at 720p, scaled to RIFE's height; the 99.9th
percentile of the flow, `src/kernels/spec/warp.h`) takes one RIFE pass at the middle: the other instants are warped
from its flow and mask (`warp_blend_at`, `src/chain/run/upscale_motion.cpp`) instead of a pass at each instant. A
pair that moves more, or an instant whose extension from the middle passes the same threshold (`middle_reaches`),
runs RIFE again. The value is inherited from animejanai-inference-rtx. Each pair is decided on its own middle,
read back by the host at its first instant: decided on the previous pair, the first strong pair after a calm one kept
the instants warped from the middle (doubled outlines). The host wait it costs per pair is in the final log ("host
profile · wait from motion"); no card's figure is recorded here yet.

Loss, measured on the processor (`tools/bench/quality/rife_instants.py`, 13 November 2026): 40 sequences of four
different 1080p frames of Re:Zero animated on ones, pair (k, k + 3), truths k + 1 and k + 2 at t = ⅓ and ⅔, motion
estimated at 720p. On the calm pairs (0 to 15 px at 720p, the ones this rule serves), the instant derived from the
middle against RIFE at the instant: −0.26 dB on average and −8.04 dB on the worst instant of 32 with RIFE 4.22 lite,
−0.06 and −1.83 dB on 36 with RIFE 4.26 (since retired); RIFE 4.25 was not in the run. Gain: one pass instead of one
per instant, k − 2 passes saved per calm pair at ×k, each 4.2 ms at 1080p under Vulkan on the RTX 4070 Ti (Auto mode
above); the playback total is not measured.

Decision (audit 5, G04): kept as the default. Without it, ×6 on a 144 Hz display costs five RIFE passes per calm
pair instead of one, 21 ms of a 41.7 ms source period on the RTX 4070 Ti before SPAN and stabilization, and a
chain that runs late loses whole frames on screen. The menu says the loss and the pass saved beyond
×2. To revisit with RIFE 4.25 and nsys: the same bench with `--network rife_v4.25.onnx`, then `tools/bench/bench.sh`
on a calm clip at ×6 with the threshold at 0 in a build.

## Reference observations

GMFSS Union holds fast rotations and pans better to the eye; RIFE matches or beats it in PSNR.

## Trials and fallbacks

Each line of the registry (`src/app/play/player/trial_options.h`) that points here, with its measurement or, when
there is none, the one that decides. Options take `--debug`.

- **Pose instant from the flow** (CUDA, RIFE with kept poses). The warp computes the instant of kept poses once
  per flow point, then reads it bilinearly at each output pixel, where Vulkan and the CPU reference compute it at
  each pixel. Against the per-pixel instant: 65.5 dB at worst on the manifest clips, NMSE 3.8e-3 at worst on the
  drawing of `backend_motion_test` (threshold 1e-2); the instant blends foreground and background at the edges of
  held drawings when the output is larger than the flow. RTX 4070 Ti, nsys: −0.28 ms per warp; L4 at 900 MHz, 4K
  from a 1080p flow, the former kernels: 3.06 ms instead of 3.95. Measured on a second card, the per-pixel instant
  is removed (`--exact-pose-time` is read without effect).
- `--rife-image` (fallback, until 2027-01-31): RIFE outputs the image at each instant, the former path without
  the motion variant. Measurement plan: a `--snapshot` at the same PTS with and without it, RIFE 4.25 at 1080p,
  Vulkan and CUDA; deleted at its date unless the image variant shows a fault the motion variant cannot fix.
- `--smooth-drawings` (tool): the "Smooth held drawings" setting for one playback.
- `--no-skip-held` (fallback): an instant identical to the shown frame is written again. Skipping it, RTX 4070
  Ti, clip `rezero-fondu`, DistilDRBA, nsys: 4K copies to the ring 2,389 → 947, 403 ms less GPU time on the clip
  (about 7 %), warp and DistilDRBA unchanged, 4,206 frames presented instead of 5,628, none lost.
- `--shot-plan` (trial): Auto per shot, DistilDRBA on limited animation, RIFE on sakuga, TemporalFix only on
  grainy still shots. Its thresholds (`rhythm::`, `shot_plan::`) are set without measurement; it decides on an
  ABBA (`tools/bench/bench.sh`) and an eye judgment on the cut clips of `tools/bench/clips.toml`. They only act
  under this trial, off by default: default playback never uses a shot's rhythm, so they stay unmeasured until
  the trial's date, which decides them with it.
- Interpolation cuts: the pre-analysis shots decide, RIFE's measurement only where they do not cover the pair. Of
  30 disagreements judged frame by frame on Re:Zero, the cuts RIFE saw and the shots did not were flashes or
  impacts (10 out of 10), and RIFE missed 6 true cuts; the former fallback that left the cuts to RIFE alone is
  removed (`--no-shot-cuts` is read without effect). An impact stays in its shot for the grade, but it is not the
  same drawing: around it (`Shot::impacts`), RIFE's measurement decides again, without the rule that sets aside cuts
  in a burst. The export takes the same cuts: before its first frame, it waits for the rest of the analysis, at full
  speed (`open_whole_shots`; nothing to wait for a video already in the shot cache).
- `--no-probe-nvdec` (fallback, until 2027-01-31): the pre-analysis decoded in software at full size instead
  of NVDEC at 256 × 144. An interlaced or telecined track always is: its fields must stay whole. The hidden
  test `[.shot_nvdec]` expects NVDEC to find the 18 shots of the software analysis within one frame, light within
  3 %; not run yet in H.264 (its former clip, in FFV1, never reached NVDEC). Its time against software is not
  measured. Measurement plan: the pre-analysis time on that clip with NVDEC and with
  `--no-probe-nvdec`, read in the log.
- Display losses stay out of Auto's back-pressure: the former count, which held Auto mode near 107 fps on a 165
  Hz VRR display with the GPU at about 40 %, is removed (`--display-loss-pressure` is read without effect).
- `--swap-mode`, `--vrr-margin`, `--no-vrr` (tools): the swapchain's present mode, the margin under a VRR
  display's maximum, a fixed refresh rate with VRR armed. Diagnostic aids, accepted only with `--debug`: without
  them playback keeps FIFO, a 1 % margin and VRR when armed, and no decision on those defaults is pending (the
  swapchain depth is the trial, `KIRARI_AB_SWAP_DEPTH` below).
- `KIRARI_AB_SWAP_DEPTH=2|3` (trial): the swapchain depth. RTX 4070 Ti, 165 Hz VRR, four alternated runs on the
  same moving window: depth 3 holds 162.5–162.9 fps confirmed over 17 s against 156.5–160.4 at depth 2, skips
  fall from 42–63 to 2, the median from submission to display rises from 16.9–17.3 to 17.9–18.0 ms. The decision
  weighs those skips against one more millisecond of latency, on an ABBA of current main (depth 2 against 3,
  skips and latency), by 2027-01-31.
- `interpolation.fewer_fast_passes` ("Reuse the middle frame on long pans", trial, off): the instants of a strong
  pair near its middle are derived from it, as on a calm pair. At 24 fps to 144 Hz, 3 RIFE passes instead of 5
  under 45 px of motion at 720p, one under 22.5 px. Quality (`tools/bench/quality/rife_instants.py`, Re:Zero, 40
  sequences, t = ⅓ and ⅔): −0.26 to +0.46 dB on average, no worse on strong pairs than on calm ones. Playback speed
  not measured: `tools/bench/bench.sh` on a long pan, off then on.
- `kDistilDrbaInAuto` (compile-time gate, off): DistilDRBA enters Auto's Quality and Ultra tiers once the quality
  bench (`tools/bench/quality`) shows it at least as good as RIFE 4.25 against the true frame, at a time the card
  holds.
