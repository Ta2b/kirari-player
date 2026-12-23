# Anime4K

On a card that cannot run SPAN (iGPUs, small cards without matrix units), Anime4K
([bloc97/Anime4K](https://github.com/bloc97/Anime4K), MIT) upscales ×2 with mpv shaders, which libplacebo reads like
the grade's hooks: no network engine, nothing to build.

- The Anime4K engine in Video > Upscaling, Fast variant (M networks) or HQ (VL networks, about 4 times the cost)
  (`src/chain/plan/anime4k_choice.h`, `settings_upscale_engine.cpp`).
- Shaders copied as is into `third_party/anime4k/` (`PROVENANCE.md`, `tools/deps/anime4k-copy.sh --check`).
- The files of a mode are read as one shader (`anime4k_text`, `src/render/anime4k.cpp`), with one difference: the ceiling of
  `Clamp_Highlights` runs at the end of `MAIN` instead of `PREKERNEL`. There, libplacebo has the image in linear light or
  on a sigmoid: against a maximum measured on the encoded image, the ceiling darkened the flat areas of a window larger
  than ×2 (51 shown at 45.6, 102 at 90.5) and left the light halos of one smaller than ×2. Flat areas now keep their code
  within 1/255 at every size, and black lines on a flat of 153 overshoot by 6 codes at ×1.5 instead of 38 (mode A, M,
  lavapipe). Above ×2, the window's filter adds its own overshoot after it.
- Same rules as SPAN (working size, ×2), but applied by the screen at presentation, once per distinct frame; the
  export applies the same ×2. An HDR source plays and exports as without upscaling (`source_fit.h`): it keeps its
  size, within 4K, and libplacebo's scaling fits it to the screen.
- Not in Auto yet (`kAnime4kInAuto` off) until the small-card bench has spoken.
