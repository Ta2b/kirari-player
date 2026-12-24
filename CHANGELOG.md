# Changelog

Each version's details are in its release notes, on its [release page](https://github.com/Ta2b/kirari-player/releases)
(published releases only: older versions no longer have one).
The notes of the next version are written in `tools/release/notes/v<version>.md`, which the release uses as is. The
version comes from `project()` in `CMakeLists.txt`; `vcpkg.json` copies it (`tools/ci/check-version.sh`).

| Version | Highlights |
|---|---|
| 0.13.2 | [v0.13.2](https://github.com/Ta2b/kirari-player/releases/tag/v0.13.2): every CUDA kernel rewritten, two to six times faster on RTX 20 to 40 cards; videos open sooner; the corrections of audits 7 to 10 |
| 0.13.1 | [v0.13.1](https://github.com/Ta2b/kirari-player/releases/tag/v0.13.1): updates installed by the player itself (to install by hand once), calibration offered by the assistant and kept as a profile, English Windows installer |
| 0.13.0 | [v0.13.0](https://github.com/Ta2b/kirari-player/releases/tag/v0.13.0): no more TensorRT, native CUDA kernels and a bundled Vulkan engine, flash limiter, reworked HDR grade, redesigned interface, openings and endings, anime lists |
| 0.12.0 | [v0.12.0](https://github.com/Ta2b/kirari-player/releases/tag/v0.12.0) |
| 0.11.0 | v0.11.0: the chain follows the source, two audits, Anime4K, faster fused RIFE and SPAN, subtitles after a seek |
| 0.10.3 | [v0.10.3](https://github.com/Ta2b/kirari-player/releases/tag/v0.10.3): Windows and Vulkan fixes (ArtCNN, sharpness) |
| 0.10.2 | v0.10.2: 0.10.1 rebuilt (bundled ArtCNN model, macOS) |
| 0.10.1 | v0.10.1: commands replayed in a loop, Linux trtexec; did not build |
| 0.10.0 | v0.10.0: follow-up of the 0.9.1 audit, phases 1 to 5 |
| 0.9.1 | v0.9.1: fixes to 0.9.0, mostly on Windows |
| 0.9.0 | v0.9.0 |
| 0.8.0 | v0.8.0 |
