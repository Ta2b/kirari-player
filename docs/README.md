# Documents

Start with [`CLAUDE.md`](../CLAUDE.md) at the root (the maintainer guide) and [`CONTRIBUTING.md`](../CONTRIBUTING.md).
The documents below are short and describe the current code.

| Document | Subject |
|---|---|
| [`ARCHITECTURE.md`](ARCHITECTURE.md) | Modules, threads, log, code rules |
| [`engines.md`](engines.md) | Vulkan, the CUDA backend, the kernel verdict, shipping the module |
| [`cuda-kernels.md`](cuda-kernels.md) | Our CUDA kernels, network by network: their shape, their time on the chips of an RTX 20 and of an RTX 40 |
| [`interpolation.md`](interpolation.md) | The motion engines, frame pacing, Auto mode |
| [`temporalfix.md`](temporalfix.md) | Temporal stabilization before SPAN |
| [`anime-hdr.md`](anime-hdr.md) | The anime HDR grade, bright lights, HDR or SDR output, the grade in export |
| [`luts.md`](luts.md) | The grade's 3D LUTs |
| [`anime4k.md`](anime4k.md) | Anime4K, shader upscaling for small GPUs |
| [`av1-grain.md`](av1-grain.md) | AV1 film grain removed at decode, put back on screen |
| [`flash-limiter.md`](flash-limiter.md) | The flash limiter: BT.1702 and IRIS rules, whole-image dimming at display time |
| [`menu-and-tooltips.md`](menu-and-tooltips.md) | The Dolphin-style menu, how tooltips are written |
| [`support.md`](support.md) | Log and crash dumps for a bug report |
| [`verifying-releases.md`](verifying-releases.md) | Checking a downloaded release against its signed manifest |
