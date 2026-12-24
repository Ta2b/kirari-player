# Architecture

The player starts from the settings in `play.toml` (`PlaySettings`, `src/app/play/settings/settings.h`; the file,
version 2, follows the table in `settings_schema.cpp`, one line per setting in menu order): `app` derives the chain
from them, opens the engines and starts the threads; the other modules execute what the chain asks of them.

## Modules

A module is one CMake target `kirari::<name>` (`kirari_add_module`), most often one folder of `src/`; some folders
hold several (`core`: `core`, `core_types`, `core_log`, `core_os`; `chain`: `chain_plan`, `chain_run`; `gpu`: the
interface and the backends). The graph is acyclic (`tools/ci/check-module-graph.py`): `app` depends on everything,
nothing depends on `app`; `kernels` is a leaf.

| Module | Role | Thread |
|---|---|---|
| `core`, `core_types`, `core_log` | Cadence, engine choice, key bindings, files; contracts between modules (`frame.h`, `ring.h`, `inbox.h`...); log channels | main / none |
| `media`, `av` | Demuxing, hardware decoding, timestamps, shot pre-analysis | source |
| `chain` | The chain: `plan/` decides (models, sizes, Auto, HDR), `run/` executes (the ring and the gpu stage, below) | onnx |
| `gpu` | Backends loaded at run time: `vulkan`, `nvidia` (CUDA backend, native kernels) | whoever calls them |
| `lower` | Representation of ONNX networks for Vulkan (import, passes, reference interpreter) | caller |
| `onnx` | Splitting and rewriting ONNX graphs, reading native-kernel weights, processes, SHA-256, paths | install |
| `kernels` | Kernel specifications and FP32 CPU references | none |
| `render` | libplacebo composition, grade, subtitles, OSD | main |
| `audio`, `subs`, `export` | SDL3 output and clock; libass; encoding and muxing | their own |
| `app` | SDL3 loop, menu, interface, threads | main |

Under `src/gpu/nvidia`: `nets/` (one folder per network: span, artcnn, rife, drba, gmfss, gmflow, tfix),
`kernels/conv` (the two shared convolution engines) and `kernels/warp`, `io/` (ingestion, ring, export), `sched/`,
`verdict/`.

Under `src/gpu/vulkan`: `compute/` (the base: device, memory, pipelines, recordings, queue), `shaders/`, and
`backend/`, laid out like `nvidia`: `nets/` (the fused rife, drba and tfix engines), `net/` (lowering a `lower` graph
into passes, program, weights, artifact), `tune/` (autotuner, pre-tuned tables, quality gate), `io/` (ingestion, ring,
slice, statistics), `sched/` (queue, deferred steps, clock), `device/` (card family and profile), `tools/`.

## Shared code

`src/lower` is the ONNX representation of the Vulkan engine (import, passes, CPU interpreter). `src/onnx` reads its
models through it, and so does the CUDA backend, which uses neither the passes nor the interpreter. Code shared
between networks lives with its backend, and is searched there before writing another copy:

- CUDA: `src/gpu/nvidia/kernels/` (`ptx.cuh`: `cp.async`, `ldmatrix`, `mma` and a quad sum over four lanes;
  `turns.cuh`: a barrier that the warps pass without stopping; `count.cuh`: what each warp is done with, for the others
  to wait on; `conv/`: a layer at a time by tiles, `conv_native` (`conv.cuh`), and networks whose weights stay in
  registers, run by bands (`net.h`), for new ones; `warp/`: bilinear sampling, warp and blend);
- GLSL: `src/kernels/glsl/` (`common.glsl`, `half.glsl`, `tensor.glsl`, `planes.glsl`) and the constants generated
  from `src/kernels/spec` (`glsl.cpp`);
- host: the weight readers of `src/onnx` (one layout conversion for all the native networks).

## The gpu stage

`UpscaleStage` (`src/chain/run/upscale_stage.h`) runs the chain on each decoded frame. It only orders the work of a
pair and gives each output its fate; one object per stage does the work and owns its tensors, engines and counters:

| Object | File | Owns |
|---|---|---|
| `StageShared` | `upscale_shared.h` | What every object reads: the settings, the lane, the two working frames, the frame waiting in the queue |
| `ShotEngines` | `upscale_shot.h` | The engines that serve the current shot |
| `SlotWriter` | `slot_writer.h` | The writes into the ring or the export's slots |
| `TemporalIngest` | `upscale_temporal.h` | TemporalFix's window, the debanding |
| `SourceAnalysis` | `upscale_analysis.h` | The source statistics in flight, the useful area |
| `PairJudge` | `upscale_pairs.h` | The verdict on each pair: cut, held drawing |
| `LookAhead` | `upscale_ahead.h` | The next frame, ingested and measured ahead |
| `SmoothHold` | `upscale_smooth.h` | The blended hold and its far frame |
| `SpanStage` | `upscale_span.h` | The upscaled frames, their reuse and tiles, the grade before the warp |
| `OutputGrid` | `upscale_grid.h` | The instants of the pair, the clock, late outputs |
| `RifePasses`, `RifeMotion` | `upscale_rife.h`, `upscale_motion.h` | RIFE's inputs; its motions, poses and passes queued ahead |
| `DrbaStage` | `upscale_drba.h` | DistilDRBA's three frames and its motion |
| `GmfssStage` | `upscale_gmfss.h` | GMFSS's graphs and its pair ahead |

An object reaches another only through its public functions, and the stage builds them in this order of dependency.

## The interpolation ring

The frames waiting for interpolation live in a ring of RGBA16 images. RGB10A2 halves its memory and bandwidth; it
stays under trial (`--ring-rgb10a2`, `--no-ring-rgb10a2`) until its banding is measured on the grade test shots.

## The export

The export replays the chain without a clock (`app/play/export`). Its frames reach the encoder by one of three
paths: NVENC through CUDA memory (the CUDA sink, or libplacebo's planes copied on the GPU), host buffers for the other
encoders, and libplacebo rendering straight into the Vulkan Video encoder's images. That last path never ran before
its trial (`--export-vulkan-frames`, AMD and Intel): it becomes the default if an AMD and an Intel export are
bit-identical to the host path with less time per frame, and is deleted otherwise.

## Presentation

The screen waits for the presentation feedback of each frame (`--present=wait`, the default, `present_level.h`),
taken by default after the on-screen check on the RTX 4070 Ti in November 2026, without a recorded figure.
`--no-present` (fallback) returns to the former open presentation; it is decided by 2027-01-31 on an ABBA
(`tools/bench/bench.sh --b="--debug --no-present"`, frames lost and latency, HDR10 at 165 Hz, RTX 4070 Ti). `--present=LEVEL` picks another level, a tool like `--pause-at=S`
(pauses on the same source frame from one run to the next, to compare two `--snapshot`) and `--one-lane` (a
single compute queue for GMFSS alone too, so the GPU profile gives each engine its own cost). A guard
(`present_watch.h`) relaunches the player on its video, as after a GPU loss, when a swapchain call holds more
than 4 s (it closes it on the home screen or after a second loss within the minute), timed on a clock that stops
during sleep; a second freeze with the same card and driver within a week turns presentation feedback off there
(`present-stall.txt`). Without feedback, the guard waits 30 s; under Wayland it is then off, because a hidden window
can hold a call as long as a freeze does.

## Threads

A thread is started by `start_thread()` (`core/thread.h`); an exception escaping it becomes `ThreadFailed` without
taking the process down. Each thread only waits on its `Inbox`. Threads: main (SDL, interface, rendering), source,
audio, subtitles, onnx (the GPU chain), and those of the backends. A computation that the player waits for, such as a
check at opening, is shared between the processors by `in_parallel()` (`core/parallel.h`).

## Log

spdlog through `kirari::core_log`: a module logs through `log_channel("<module>")`; `app` installs the sinks before
starting the threads; a backend writes through `BackendInit::log`.

## Code rules

- C++23 for the host, C++20 for `.cu`. Errors as `std::expected<T, Refusal>`; no exception crosses a module. No
  mutable variable at namespace scope; function-local statics are kept for once-only probes and caches. No `getenv`
  outside the exceptions `tools/ci/check-no-getenv.sh` lists (an option goes in `play.toml` or on the command line).
- Catch2 tests, one executable per module (`tests/unit/<module>`), under ASan, UBSan and TSan.
- Code taken from another repository: repository and commit at the top of the file, a parity test before changing it.
- The rules CI checks are listed in [`CLAUDE.md`](../CLAUDE.md).
