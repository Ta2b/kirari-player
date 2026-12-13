<p align="center">
  <img src="tools/release/linux/kirari.png" alt="Kirari Player logo" width="128" height="128">
</p>

<h1 align="center">Kirari Player</h1>

<p align="center">
  <strong>Real-time AI upscaling, anime-aware frame interpolation, and anime HDR grading — in a single native C++23 video player.</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-MPL%202.0-blue.svg" alt="License MPL 2.0"></a>
  <img src="https://img.shields.io/badge/version-0.13.0-informational.svg" alt="Version 0.13.0">
  <img src="https://img.shields.io/badge/platforms-Linux%20%C2%B7%20Windows-lightgrey.svg" alt="Linux and Windows">
</p>

<p align="center">
  <strong>English</strong> · <a href="README.fr.md">Français</a>
</p>

---

**Kirari Player** (`kirari`, from Japanese *きらり*, a crisp sparkle) is a desktop video player built **exclusively for anime**. Double-click an episode and play: no VapourSynth scripts, no mpv shader configs, no TensorRT first-run engine builds, and no external ML runtimes to install.

## Highlights

- **Built specifically for anime.** Every stage is tuned for 2D animation: models trained on anime, clean line art and flat fills, scene-cut and held-cel detection (no warping across cuts or static drawings), and interpolation restricted to anime frame rates (23.976–30 fps).
- **Real-time AI upscaling.** ×2 upscaling with **AnimeJaNai** (SPAN) or **ArtCNN**, plus **Anime4K** GLSL shaders for lightweight and integrated GPUs. Optional **TemporalFix** pre-stabilization reduces grain and compression shimmer before upscaling.
- **Anime-aware frame interpolation.** **DistilDRBA v2 lite**, **RIFE** (4.22 lite / 4.25), or **GMFSS Fortuna Union**, up to your display's refresh rate (VRR-aware). **Auto** mode sizes the pipeline to your GPU, display, and video, stepping down gracefully when load spikes.
- **Anime HDR grading.** Converts SDR anime to HDR10 (PQ BT.2020) with a dedicated anime curve, wide-gamut P3 expansion, stable scene-to-scene brightness, and pure OLED blacks. Output automatically tracks your OS HDR state (or applies the same grade in SDR when HDR is off). *Note: the local highlight/emitter booster is currently being redesigned from scratch after the previous block-based detector was removed; the current grade uses a clean global curve.*
- **Self-contained native GPU backends.** Custom hand-written **CUDA** Tensor Core kernels on NVIDIA RTX (zero NVIDIA DLLs shipped, instant startup without TensorRT compilation) and a native **Vulkan** compute backend for AMD, Intel, and older NVIDIA cards.
- **Everything you expect from a daily anime player.** Multi-threaded `libass` subtitles, preferred audio/subtitle language selection, intro/outro skip, resume list, next-episode playback, Discord Rich Presence, AniList & MyAnimeList sync, and experimental offline export (replaying the exact same GPU pipeline to MKV/MP4/MOV).

## GPU Support & Call for Testers

| GPU | Backend | Status |
|---|---|---|
| **NVIDIA RTX** (Turing / Ampere / Ada / Blackwell) | **CUDA** (native kernels, bundled) | Primarily developed & benchmarked on RTX 4070 Ti (Linux). At startup, a kernel verdict checks SPAN output against Vulkan reference and automatically falls back to Vulkan if anything disagrees. |
| **AMD, Intel, NVIDIA GTX** | **Vulkan** (compute shaders, bundled) | Ships with full upscaling, interpolation, and TemporalFix support. **Tested on an AMD Radeon RX 6500** (RDNA 2, Linux, Mesa RADV, no matrix cores): DistilDRBA v2 lite ×2 keeps up in real time at 1080p (about 14 ms per frame) and RIFE 4.25 fits with little margin (about 29 ms); AnimeJaNai (SPAN) upscaling is far too heavy for real-time playback on such a card (about 120 ms per frame at 720p) but works for export. Not yet benchmarked on Intel, AMD RDNA 3/4, or under Windows. Anime4K shaders serve as the lightweight path for smaller/integrated GPUs. |

> [!IMPORTANT]
> **Looking for AMD, Intel, Windows, and RTX 20/30/50 testers & benchmarks!**
> Most measurements so far come from two Linux machines: an RTX 4070 Ti and an AMD Radeon RX 6500. If you test Kirari on **AMD Radeon (RDNA 2/3/4)**, **Intel Arc / iGPU**, **Windows**, or **RTX 20/30/50**, please share your results using the [GPU Benchmark / Vulkan Autotune issue template](.github/ISSUE_TEMPLATE/benchmark.yml)!
> Running `kirari --vk-autotune --stats=stats.csv your_episode.mkv` helps us build accurate per-architecture Vulkan preset tables for everyone.

## Installation

Download the latest build from the [Releases](https://github.com/Ta2b/kirari-player/releases) page:

| Platform | Package |
|---|---|
| **Windows 10 / 11 (x64)** | `kirari-windows-x64-setup.exe` (installer) or `kirari-windows-x64.zip` (portable) |
| **Linux (x64)** | `kirari-linux-x86_64.AppImage` or `kirari-linux-x64.tar.gz` |

- **GPU drivers:** update your graphics driver before first launch. Native CUDA kernels (NVIDIA RTX) require **NVIDIA driver 580.65+ on Linux** or **580.88+ on Windows** (CUDA 13 minimum); older drivers automatically fall back to Vulkan.
- **macOS:** currently unmaintained and no longer published.

On first launch, a short setup wizard asks for your preferred languages and quality preferences, and can calibrate the pipeline for your machine. During playback, press **`p`** for settings, **`Tab`** for live stats, or run `kirari --help` for CLI options.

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
- **Contributing & Architecture:** read [`CONTRIBUTING.md`](CONTRIBUTING.md), [`GUIDE.md`](GUIDE.md) (technical hand-over guide), and [`docs/README.md`](docs/README.md) (architecture and design docs; internal docs and code comments are written in French, UI strings in English).

## Acknowledgements

- [the-database](https://github.com/the-database) for **AnimeJaNai** and [mpv-AnimeJaNai](https://github.com/the-database/mpv-AnimeJaNai), where this project began
- [hzwer](https://github.com/hzwer/Practical-RIFE) for **RIFE** · routineLife1 for **DistilDRBA** · [pifroggi](https://github.com/pifroggi/vs_temporalfix) for **TemporalFix** · [bloc97](https://github.com/bloc97/Anime4K) for **Anime4K**
- [AmusementClub/vs-mlrt](https://github.com/AmusementClub/vs-mlrt)
- [libplacebo](https://code.videolan.org/videolan/libplacebo), [FFmpeg](https://ffmpeg.org), [libass](https://github.com/libass/libass), [SDL3](https://libsdl.org), and [Dear ImGui](https://github.com/ocornut/imgui)

## License

Source code is licensed under the **[Mozilla Public License 2.0](LICENSE)**. Bundled ML models keep their respective licenses: AnimeJaNai under **CC BY-NC-SA 4.0** (non-commercial), RIFE, DistilDRBA, and Anime4K under **MIT**, TemporalFix under **Apache 2.0**. Full attribution and notices are in [`THIRD_PARTY_NOTICES.md`](THIRD_PARTY_NOTICES.md).
