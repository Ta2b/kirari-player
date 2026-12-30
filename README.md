<p align="center">
  <img src="tools/release/linux/kirari.png" alt="Kirari Player logo" width="128" height="128">
</p>

<h1 align="center">Kirari Player</h1>

<p align="center">
  <strong>Real-time AI upscaling, anime-aware frame interpolation, and anime HDR grading — in a single native C++23 video player.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL%202.0-blue.svg" alt="License MPL 2.0"></a>
  <img src="https://img.shields.io/badge/version-0.13.2-informational.svg" alt="Version 0.13.2">
  <img src="https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows-lightgrey.svg" alt="Linux and Windows">
</p>

---

**Kirari Player** (`kirari`, from Japanese *きらり*, a crisp sparkle) is a desktop video player built **exclusively for anime**. Double-click an episode and play: no VapourSynth scripts, no mpv shader configs, no TensorRT first-run engine builds, and no external ML runtimes to install.

## Highlights

- **Built specifically for anime.** Every stage is tuned for 2D animation: models trained on anime, clean line art and flat fills, scene-cut and held-cel detection (no warping across cuts or static drawings), and interpolation restricted to the anime frame rates (23.976 to 30 fps, variable frame rate included).
- **Real-time AI upscaling.** ×2 upscaling with **AnimeJaNai** (SPAN) or **ArtCNN**, plus **Anime4K** GLSL shaders for lightweight and integrated GPUs. Optional **TemporalFix** pre-stabilization reduces grain and compression shimmer before upscaling.
- **Anime-aware frame interpolation.** **DistilDRBA v2 lite**, **RIFE** (4.22 lite / 4.25), or **GMFSS Fortuna Union**, up to your display's refresh rate (VRR-aware). **Auto** mode sizes the pipeline to your GPU, display, and video, stepping down gracefully when load spikes.
- **Anime HDR grading.** Converts SDR anime to HDR10 (PQ BT.2020) with a dedicated anime curve, wide-gamut P3 expansion, stable scene-to-scene brightness, and pure OLED blacks. Output automatically tracks your OS HDR state (or applies the same grade in SDR when HDR is off). *Bright lights*, a local highlight booster, is experimental and off by default.
- **Self-contained native GPU backends.** Custom hand-written **CUDA** Tensor Core kernels on NVIDIA RTX (zero NVIDIA DLLs shipped, instant startup without TensorRT compilation) and a native **Vulkan** compute backend for AMD, Intel, and older NVIDIA cards.
- **Everything you expect from a daily anime player.** Multi-threaded `libass` subtitles, preferred audio/subtitle language selection, intro/outro skip, resume list, next-episode playback, Discord Rich Presence, AniList & MyAnimeList sync, and experimental offline export to MKV/MP4/MOV (replaying the playback chain, without the flash limiter, true OLED black and per-display peak).

## GPU Support & Call for Testers

| GPU | Backend | Status |
|---|---|---|
| **NVIDIA RTX** (Turing / Ampere / Ada / Blackwell) | **CUDA** (native kernels, bundled) | Primarily developed & benchmarked on RTX 4070 Ti (Linux). When a video opens, a kernel verdict checks the output of every network loaded under CUDA (SPAN, TemporalFix, RIFE, DistilDRBA, GMFSS) against the Vulkan reference on synthetic frames, and falls back to Vulkan if anything disagrees; its thresholds are derived for SPAN and TemporalFix, measured on an L4 for the networks that interpolate. |
| **AMD, Intel, NVIDIA GTX** | **Vulkan** (compute shaders, bundled) | Tested on AMD Radeon RX 6500 (Linux): ArtCNN Light + DistilDRBA chosen by hand run at 50 fps (60 Hz display, Highest rate). Without matrix cores, Auto picks ArtCNN instead of AnimeJaNai from the Fast level up; a card at the Economy level, like the RX 6500, plays the video at its own size and frame rate (HDR grade only) until **Calibrate now** finds that it holds more. Not yet tested on Intel. |

> [!IMPORTANT]
> **Looking for AMD, Intel, Windows, and RTX 20/30/50 testers & benchmarks!**
> Most measurements so far come from two Linux machines: an RTX 4070 Ti and an AMD Radeon RX 6500. If you test Kirari on **AMD Radeon (RDNA 2/3/4)**, **Intel Arc / iGPU**, **Windows**, or **RTX 20/30/50**, please share your results using the [GPU Benchmark / Vulkan Autotune issue template](.github/ISSUE_TEMPLATE/benchmark.yml)!
> Running `kirari --debug --vk-autotune --stats=stats.csv your_episode.mkv` helps us build accurate per-architecture Vulkan preset tables for everyone. Close Kirari first: an open player would take the file and measure nothing. On an **RTX** card, choose Vulkan first in **Settings > Video > General > Backend**: CUDA is the default there, and this option measures nothing under it.

## Installation

Download the latest build from the [Releases](https://github.com/Ta2b/kirari-player/releases) page:

| Platform | Package |
|---|---|
| **Windows 10 / 11 (x64)** | `kirari-windows-x64-setup.exe` (installer) or `kirari-windows-x64.zip` (portable) |
| **Linux (x64)** | `kirari-linux-x86_64.AppImage` or `kirari-linux-x64.tar.gz` |
| **macOS 26+ (Apple Silicon), beta** | `kirari-macos-arm64-beta.dmg` or `kirari-macos-arm64-beta.zip`, from the release after 0.13.2-rc.13 |

- **GPU drivers:** update your graphics driver before first launch. Native CUDA kernels (NVIDIA RTX) require **NVIDIA driver 580.65+ on Linux** or **580.88+ on Windows** (CUDA 13 minimum); older drivers automatically fall back to Vulkan.
- **macOS (beta):** Kirari runs on Vulkan through KosmicKrisp, shipped in the app. The app is not signed by an Apple developer account: macOS refuses its first opening, then **System Settings > Privacy & Security > Open Anyway** allows it. It tells you about a new version but does not install it itself.

On first launch, a short setup wizard asks for your preferred languages and quality preferences, or keeps the recommended ones, then offers three ways to fit your PC: measure what it plays smoothly (usually one to two minutes), take the settings estimated for your card, or set everything yourself. Nothing is measured without your go-ahead; **Video > General > Calibrate now** measures again whenever you like, and Kirari tells you when a new card or engine, or an update that changes the engines, makes the last measure out of date. During playback, press **`p`** for settings, **`Tab`** for live stats, or run `kirari --help` for CLI options.

## Building from Source

Requires **CMake 3.28+**, **Ninja**, and a **C++23 compiler** (GCC 13+, Clang 20+, or MSVC 17.10+):

```sh
tools/deps/linux-from-source.sh ~/kirari-deps
export KIRARI_DEPS_PREFIX=~/kirari-deps
cmake --preset linux-prefix && cmake --build --preset linux-prefix
ctest --preset linux-prefix
```

- **CUDA backend (Linux, NVIDIA GPU):** use the `linux-prefix-cuda` preset.
- **Windows:** builds via vcpkg (`cmake --preset debug` / `windows-release`).
- **Contributing & Architecture:** read [`CONTRIBUTING.md`](CONTRIBUTING.md), [`CLAUDE.md`](CLAUDE.md) (maintainer guide: build, tests, layout, code rules), and [`docs/README.md`](docs/README.md) (architecture and design docs).

## Acknowledgements

- [the-database](https://github.com/the-database) for the **AnimeJaNai** models
- [hzwer](https://github.com/hzwer/Practical-RIFE) for **RIFE** · routineLife1 for **DistilDRBA** · 98mxr and HolyWu for **GMFSS Fortuna Union** · [João Chrisóstomo](https://github.com/Artoriuz/ArtCNN) for **ArtCNN** · [pifroggi](https://github.com/pifroggi/vs_temporalfix) for **TemporalFix** · [bloc97](https://github.com/bloc97/Anime4K) for **Anime4K**
- [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt)
- [libplacebo](https://code.videolan.org/videolan/libplacebo), [FFmpeg](https://ffmpeg.org), [libass](https://github.com/libass/libass), [SDL3](https://libsdl.org), and [Dear ImGui](https://github.com/ocornut/imgui)

## License

Source code is licensed under the **[Mozilla Public License 2.0](LICENSE)**. Bundled ML models keep their respective licenses: AnimeJaNai under **CC BY-NC-SA 4.0** (non-commercial), RIFE, DistilDRBA, ArtCNN, and Anime4K under **MIT**, GMFSS Fortuna Union under **MIT and Apache 2.0**, TemporalFix under **Apache 2.0**. The HDR LUTs in `data/luts` came without a named author or license (see [`data/luts/ATTRIBUTION.md`](data/luts/ATTRIBUTION.md)). Full attribution and notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
