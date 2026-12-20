# Interpolation

The player creates frames between two source frames to follow the display's refresh rate.

| Motion engine | `[interpolation] engine` in `play.toml` | Compute engine |
|---|---|---|
| RIFE 4.25, RIFE 4.22 lite | `rife` | CUDA, Vulkan |
| DistilDRBA v2 lite | `distil_drba` | CUDA, Vulkan |
| GMFSS Fortuna Union, alone | `gmfss_union` | CUDA, Vulkan |

RIFE 4.26 and 4.25 lite are retired: a `rife_model` naming them falls back to 4.25 or 4.22 lite
(`src/chain/plan/interp_retired.h`). Fused RIFE no longer takes a block reduced beyond 1/8, nor 4.25 lite's
interleaved glue; `--rife-model` reads another file with padding to 64. RIFE/GMFSS blends are abandoned (variable
cadence).

## When it runs

- Only at anime frame rates, 23.976 to 30 fps within 0.5 % (`anime_rate`, `src/chain/plan/source_fit.h`); a source at
  50/60 or 12/15 fps plays without it, in playback as in export.
- SPAN upscales each source frame once; the network outputs a flow and a mask, and the warp deforms the upscaled
  frames at the output size.
- Held drawings (a frame identical to the previous one) do not run another pass; the cuts found by the pre-analysis
  stop interpolation.

## Auto mode

Fast (the default) has neither a multiplier nor a target rate: each frame goes out as soon as the GPU can deliver it
at the moment it will be seen, at a spacing at least equal to the measured service time × 1.10 (`src/core/free_rate.h`,
`free_grid.h`). A frame lost on screen widens that spacing (back-pressure); a card that cannot keep up at all turns
interpolation off for the video (`motion_cut.h`, "Turn off if the graphics card can't keep up" checkbox). On a fixed
refresh rate display, "Frame pacing" picks Highest rate (the default: the highest throughput, at irregular intervals)
or Steady (a whole number of refreshes between two frames); no effect with VRR. On an RX 6500 and a 60 Hz display:
50 fps with Highest rate against 30 with Steady (measured).

The calibration plays the chain on the card, with the stabilization the user chose, and Auto follows what it holds
(`machine_calibration.h`); without matrix units, it measures ArtCNN C4F16, which Auto plays there. It tries SPAN + RIFE
first, from the estimated level's step, and replays a close miss but not a clear one: a card the table estimates right
is measured in one or two runs, usually one to two minutes. It always goes to its end, never cut for time: a card
hard to measure takes up to about six minutes (22 runs at worst). Nothing is measured without the user's go-ahead,
and nothing asks for it at startup: like OBS's auto-configuration, the first-launch assistant offers three ways
(calibrate this PC, the card's estimate, or Custom settings by hand), then Video > General > "Calibrate now" measures
whenever the user likes. When this display's profile no longer fits the machine (an older version, another card or
engine, on battery), Auto plays the card's estimate and a notice says so when a video opens, once per change and
profile (`calibration_offer.h`). A new driver is not such a change: it rarely slows a card, so the profile stays
followed and nothing asks for a new measure. There is one profile per display, not per card: on a laptop with two
cards, calibrating on the other card replaces it, and the notice is heard once per card, not at every launch. "Copy the
results" puts the trials, their frame rates and losses in a Markdown table, to share, after a failed measure too;
nothing is sent. A manual setting switches to Custom and keeps the profile; "Back to the calibrated profile", or Auto
chosen in the list, returns to it with the choices it was measured with. On the
RTX 4070 Ti (4K 165 Hz display, driver 620.85.02, `kirari calibrate`, one pass), with full-size stabilization and
"Check the kernels" unchecked: CUDA holds the 1080p source with SPAN Balance and RIFE 4.25 (149 fps); Vulkan holds
720p (148 fps), not 1080p (6 to 15 fps), because the unchecked box leaves SPAN with float sums: 26.6 ms per frame
instead of 15.4. In playback under Vulkan, box checked, 1080p takes per source frame 15.4 ms for SPAN and 12.6 ms for
stabilization (the whole stage in playback; the network's window alone, in the bench, takes 2.10 ms at half size and
7.30 ms at full size, `temporalfix.md`), plus 4.2 ms of RIFE per instant: without stabilization, 106 fps without loss; with it, 55.8 fps in
motion, but Fast drops to 30 fps in fights, where a fixed ×2 holds 48: nearly full, the GPU computes instants instead
of sources it could show.

## A single RIFE pass per calm pair

Beyond ×2, a pair whose motion stays under `kSingleRunMotion720` (15 px at 720p, scaled to RIFE's height; the 99.9th
percentile of the flow, `src/kernels/spec/warp.h`) takes one RIFE pass at the middle: the other instants are warped
from its flow and mask (`warp_blend_at`, `src/chain/run/upscale_motion.cpp`) instead of a pass at each instant. A
pair that moves more, or an instant whose extension from the middle passes the same threshold (`middle_reaches`),
runs RIFE again. The value is inherited: neither the loss nor the time saved is measured, and the Interpolation
panel says so beyond ×2.

To measure (RTX 4070 Ti, RIFE 4.25, ×3): the 42 pairs animated on ones of the `kBlendLawB` protocol, instants 1/3 and
2/3 between sources i and i + 3 against the true image, with the threshold as is and at 0 (a pass at each instant):
PSNR of the image, PSNR in the occlusions, worst block; and nsys in ABBA on playback for the ms per frame. Decision:
keep the threshold with its measured loss and gain written here, lower it, or remove the single pass.

## Reference observations

GMFSS Union holds fast rotations and pans better to the eye; RIFE matches or beats it in PSNR.
