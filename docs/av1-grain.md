# AV1 film grain

An AV1 source encoded with grain synthesis stores a denoised image and the grain parameters. The player always
removes this grain at decode: SPAN, the reuse of held drawings, TemporalFix and interpolation work on the clean image
(applied grain dropped the pairs SPAN reuses from 99 % to 82 %). The screen then puts back the grain the encoder
wanted, at its original size.

- **Film grain** setting (Video > Upscaling > Finishing, 0 to 100 %, `[upscaling] film_grain`, live): 0 % no grain, 100 % (the default) all of the
  encoder's grain.
- How (`src/render/film_grain.cpp`, a libplacebo hook on `RGB_INPUT`): the image is scaled down to the source size and
  converted back to YCbCr at its bit depth, libplacebo synthesizes the grain on it, the grained − clean difference is
  upscaled (Catmull-Rom), scaled by the slider and added. Interpolated frames get fresh grain, and so does a held
  drawing: the chain writes it again at each output, from the upscaled image it kept (`src/chain/run/upscale_fate.cpp`).
- Measured (RTX 4070 Ti, Re:Zero re-encoded to AV1 with grain): grain restored at 93 % of FFmpeg's, color-neutral,
  mean shifted by less than 0.2 level.
- Export: rendered by libplacebo, it removes the grain at decode and puts it back like the screen, at the same setting
  (`FrameExportSetup::grain_percent`). Direct writing by the gpu stage (`export_sink.h`, without libplacebo) does not
  take an AV1 source when the Film grain setting is above 0: rendering by libplacebo replaces it. Rejected: grain
  parameters carried in the exported file (SVT-AV1 table, NVENC pass, AFGS1 in T.35 metadata), which few players apply
  and which describe grain at the source size, not the upscaled image's.
- Measured (RTX 4070 Ti, driver 620.85.02, SVT-AV1 film-grain=12, SPAN + TemporalFix + RIFE + HDR grade chain,
  ABBA × 2): in playback, 158 fps in motion without grain against 144 with, p95 from 6.3 to 12.2 ms. Grain also turns
  off the grade before the warp: the screen then grades every frame (composition from 0.1 to 0.8 ms). For an HEVC
  export, same duration (9.3 s for 575 frames in 4K), a file 19 % heavier.
