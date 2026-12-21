Kirari Player for Linux x86-64@PREVIEW@
=======================================

Contents
  kirari                       the player
  kirari_backend_vulkan.so     the Vulkan engine, for any GPU (AMD, Intel, NVIDIA)
  kirari_backend_cuda.so       the CUDA module, for NVIDIA RTX cards (the driver is enough, no NVIDIA file)
  lib/                         FFmpeg, libplacebo, SDL3, libass and their dependencies
  models/onnx/                 SPAN AnimeJaNai HD V3.1 (Sharp1 and normal, Performance and Balanced), ArtCNN C4F32
                               and C4F16
  models/rife/                 RIFE 4.25, 4.22 lite, DistilDRBA v2 lite and its half-flow variant (fp16)
                               GMFSS Fortuna Union (fp16)
  models/temporalfix/          TemporalFix s1, s2 and s3 (fp16), the temporal stabilization
  models/LICENCES.txt          model licenses (AnimeJaNai: CC BY-NC-SA 4.0; RIFE, DistilDRBA, ArtCNN: MIT;
                               GMFSS Fortuna Union: MIT and Apache 2.0; TemporalFix: Apache 2.0)

System packages (not shipped)
  A distribution with glibc @GLIBC@ or later (Ubuntu 24.04, Debian 13, recent Fedora and Arch).
  libstdc++, glib, fontconfig and freetype come from the system, like its drivers.
  Ubuntu, Debian: libvulkan1 mesa-vulkan-drivers libva2 libva-drm2 libva-x11-2
                  intel-media-va-driver
                  (intel-media-va-driver-non-free for encoding, not needed here)
  Fedora:         vulkan-loader mesa-vulkan-drivers libva intel-media-driver
  Arch:           vulkan-icd-loader vulkan-radeon libva intel-media-driver
  The open AMD driver (RADV, Mesa 24 or later) is recommended; the proprietary NVIDIA driver for NVIDIA.

Models
  Shipped in models/: nothing to install.
  Another file: --model=FILE.onnx and --rife-model=FILE.onnx.
  GMFSS Fortuna Union is selected in Video > Interpolation, under CUDA as under Vulkan (FP16 required).

Launch
  ./kirari play "episode.mkv" --fullscreen
  ./kirari play "episode.mkv" --stats=stats.csv
                                             cost per frame in a CSV file, to tune the chain (key Tab
                                             shows the live statistics on screen)
  The first launch shows the first-launch assistant (preferences and starting settings).

CUDA (NVIDIA RTX 20 cards and later)
  Faster than Vulkan on these cards: the kirari_backend_cuda.so module is in this archive and only needs the NVIDIA
  driver (no NVIDIA file is shipped). Without an RTX card, Vulkan is used, for any card.

4 GB GPUs (RX 6500, RX 6500M, RX 6400)
  Pick a light chain in the menu (key p, Video page: modest upscaling, 1080p), then go up if the statistics (key Tab) leave room.
  Plug the display into the graphics card. With an Intel iGPU enabled, the video is decoded by it (VA-API), which
  leaves the graphics card to SPAN and RIFE.

Uninstall
  ./kirari --unregister                       removes "Open with" and the default player
                                              (and the hidden entry that gives the GNOME dock Kirari's name
                                              and icon, set again at every launch)
  then delete this folder, and the player's data if you do not keep it:
  ~/.local/share/kirari/                      settings, logs
  ~/.cache/kirari/                            derived models, plans, shader cache
  (several GB possible; ~/.cache/kirari rebuilds itself, backups usually exclude it)
