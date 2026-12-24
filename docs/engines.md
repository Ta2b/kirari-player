# Network engines

The player runs SPAN or ArtCNN (upscaling), TemporalFix (stabilization) and interpolation (RIFE, DistilDRBA,
GMFSS) on one of two backends, chosen at first launch or in Video > General and kept in `settings.toml`. An RTX
that arrives after the first launch is offered CUDA once, on the first video (`engine_offer`). The other way round,
a CUDA chosen on a machine where no RTX renders any more stays in `settings.toml`, even if the assistant is run
again: Vulkan plays, the menu and the report say so (`engine_to_open`), and CUDA plays again as soon as an RTX renders.

| Backend | Cards | Code |
|---|---|---|
| **CUDA** | NVIDIA RTX (Turing and later, with Tensor cores) | `src/gpu/nvidia`, module `kirari_backend_cuda` |
| **Vulkan** | all; the only one for AMD, Intel and the GTX 16 series | `src/gpu/vulkan`, module `kirari_backend_vulkan` |

An NVIDIA RTX card takes CUDA, any other card Vulkan. Vulkan is also the fallback: when the CUDA module does not
load, and when the verdict refuses its kernels. A native kernel that fails on a card is a bug to fix, not a
reason to keep another engine. An old `settings.toml` that says `tensorrt` reads as CUDA; the TensorRT packages of
earlier versions are purged at launch, in `<data>/backends/tensorrt` and in the folder chosen for them, with their
unfinished downloads.

## CUDA: our own kernels only

The module links neither TensorRT nor any NVIDIA library except cudart, statically: every network runs on our
kernels (`src/gpu/nvidia/nets/<network>`), with no engine build at first launch. Convolutions share
`kernels/conv` (`conv_native`). A kernel and its shape are chosen for every card and every size, by a rule drawn
from measurements, with no bench at load except SPAN's (below). An engine that interpolates runs once on zeros when it
is loaded: a card that refuses one of its kernels says so there. A model without native kernels is refused at load time.

- **SPAN**: native FP16, built for `75-real;86-real;89-real;120`. The resident Winograd (below), which an RTX 20
  computes with its own kernels; direct kernels for the f32 sums of the Quality notch. About 8.3 ms for 1080p → 4K
  on an RTX 4070 Ti before the resident Winograd, not measured on it yet. Turing is measured on a T4, not on an RTX
  20; Ampere and Blackwell are deduced, not measured (`nvidia_generations.cpp`).
- **ArtCNN** (`nets/artcnn`): the whole network in one launch, in f16 (below); the player passes an ".artcnn" copy of
  the ONNX.
- **RIFE, DistilDRBA, GMFSS, TemporalFix**: native only, with glue and tails fused into the convolutions, and
  CUDA graphs.

### SPAN's resident Winograd

`nets/span/resident.cuh`, `linear.cuh` and `resident.cu`, for b8f64 and b5f48 at every size:

- the 3 × 3 of the blocks by F(4, 3) on the rows and F(2, 3) on the columns: 24 products for eight pixels, against
  72. The transformed weights, 192 KB at 64 channels, stay in the registers of one block per SM, transformed on the
  card from the taps; the tiles go through shared memory, one in the products while the next one comes. It takes
  98 KB of shared memory per block, which an RTX 20 does not have;
- the rows of a cell at the points 0, ±3/4, ±3/2 and infinity: against ±1 and ±2, 2 to 3 dB closer to the f32 sums
  on saturated drawings with sharp edges, the images where the network amplifies roundings most, for 1 % more time;
- conv_1 is linear: its share of conv_cat is computed again from the image, ten times smaller than conv_1;
- the network goes down the image in waves, each layer one row behind the one it reads, on rings of a few more
  rows than a wave (`nets/span/band_plan.h`, replayed row by row by `span_ring_plan_test.cpp`). A layer finds its
  input in the L2, and throws away the rows that nobody reads after it ("What the L2 keeps", below); the work area
  is a third of the former one. The height of a wave comes from the L2, the SMs and the image; on an RTX 30, whose
  L2 holds a few rows, a single wave;
- its warps wait for the memory pipe more than for the products. So a launch asks for its weights in the order they
  are used, while its first tile comes in; the sums of a point are stored during the products of the next one; the
  copies go along the rows of the rings, where one address is enough; the end of a block asks for the weights of its
  1 × 1 a step early and takes half of its hyperbolic tangents during the products of the other half. The product that
  each move of a tile comes before was chosen on an L4 (`kPlans`);
- f16 sums in the blocks, f32 in conv_1, conv_cat and to_pixel, where most of the error of the f16 sums came from;
- a second form of these three layers, for the cards that sum in f32 at half the rate, the GeForce ones: conv_1 and
  conv_cat sum the products of a tensor or of the image in f16, and these sums in f32; to_pixel goes by the resident
  Winograd like the blocks, and back into pixels in f32 (`nets/span/pixel.cuh`). The values are taken around a middle,
  which the biases give back: 0.5 for the colours, and for the output of conv_cat what the network answers to a flat
  grey picture (`nets/span/centred.h`).

At load it is timed against the direct kernels (`nets/span/kernel_trial.h`) on an image of dithered edges, pure
colours and shadows, where it must give the same picture within 50 dB, kept from a gain of 2 % on, and judged
against the CPU computation like them. The second form is then timed against the first in the same way, and takes its
place only from a gain of 4 % on, as it costs about 3 dB: no list of cards, and one that nobody has measured keeps f32
sums unless it shows that they cost it. The four AnimeJaNai models at 480p, 720p and 1080p give 58 dB or more there,
60 dB or more in the second form.
The edges between its pure colours are soft, like those of a picture: on a hard-edged chequerboard of them, the
parity of two right f16 computations falls to 36 dB, and no threshold would tell a wrong one.

Measured on an L4 (AD104 like the RTX 4070 Ti, 58 SMs, driver 580.82.07) at 1,620 MHz, where its memory gives as
many bytes per SM cycle as that of the RTX 4070 Ti, with a rest between two launches that keeps it off its power
limit: `kirari_span_fp8_run --bench 20`, 1080p → 4K, five ABBA rounds, 95 % interval.

| | Resident | Vertical Winograd (RTX 4070 Ti only) | Direct, f16 sums |
|---|---|---|---|
| b8f64 | 9.04 ms | 14.88 ms (−39.4 ± 0.2 %) | 18.67 ms (−51.5 ± 0.1 %) |
| b5f48 | 4.40 ms | 7.13 ms (−38.4 ± 0.1 %) | 8.44 ms (−47.8 ± 0.1 %) |

At the other sizes, resident then direct, one run each: b8f64 1.85 and 3.70 ms at 480p, 4.03 and 8.03 at 720p,
6.30 and 12.7 at 900p, 16.1 and 32.9 at 1440p; b5f48 0.93 and 1.75, 1.96 and 3.77, 3.13 and 5.87, 7.92 and 14.8.
Measured since, in the module, five ABBA rounds: the rows thrown away, and waves that take the whole L2 instead of
0.8 of it, save 3.1 ± 0.5 % on b8f64 and 1.7 ± 0.3 % on b5f48 at 1080p (4.4 and 1.5 % at 900 MHz), 2.5 % and
nothing at 720p (1.3 and 3.7 %). Larger waves alone lose 4 to 5 % at this clock.
The shorter waits between the warps, measured after that, save 4.3 % on b8f64 and 4.9 % on b5f48 at 900 MHz (body of
the network at 1080p, 14.38 → 13.77 ms and 6.65 → 6.33 ms, five ABBA rounds), 4.2 to 5.0 % at 720p and 1440p (one
round); 1.8 ± 1.5 % and 3.2 ± 0.6 % at 1,620 MHz, with rests too short to keep the card off its power limit.
Dropped: all the blocks in one launch, by teams of SMs that follow each other down the image (5.7 % faster at 900 MHz,
17 to 24 % slower at 1,620), and named barriers between the warps instead of one for all (10 to 22 % slower).
The second form was measured at the f32 rate of a GeForce imitated on the L4, every f32 product issued twice, not on a
GeForce: at 900 MHz and 1080p, to the ring, b8f64 takes 14.35 ms instead of 15.43 and b5f48 6.87 instead of 7.64 (−7.0
and −10.1 %), to_pixel by the Winograd for 1.4 and 3.2 % of it (five ABBA rounds); 6 to 11 % less at 480p, 720p and 1440p.
Where f32 goes at the full rate it gains 1 to 4 %, and the f32 sums stay.
Dropped: this to_pixel in the waves of the body, on a ring of its input. It gains nothing at 900 MHz, 2.3 ± 0.7 % on b5f48
alone at 1,620 MHz, and the whole network would then wait for the slot of the display, not its last layer alone.
Left to measure on an RTX 4070 Ti, 30 and 50: `kirari_span_fp8_run MODEL 1080 1920 IN OUT --fp16 --winograd-resident
--bench 300` against `--winograd-resident-runs`, `--winograd-unrolled` and `--no-winograd`, then
`tools/bench/pr_bench.sh`.

Compute Sanitizer finds no error in it (L4: memcheck, synccheck, racecheck). racecheck warns about the steps of a
warp that write over what they have just read, the transform of the inputs and the products: each store depends on
every read of the warp, so the lanes need no `__syncwarp()` between them.

### SPAN on an RTX 20

`nets/span/turing_block.cuh`, `turing_linear.cuh` and `turing.cu`: the same network by other means, as a block of
threads has 64 KB of shared memory there, a product of the tensor cores takes eight inputs instead of sixteen, and
the L2 (3 to 6 MB) cannot hold the rings of the waves.

- The 3 × 3 of the blocks by F(4, 3) on the rows alone, at the same points: half of the products of a direct one.
  The transformed weights, 147 KB at 64 channels and 83 at 48, stay in the registers of one block per SM.
- Two kinds of warps: twelve that only multiply (nine at 48 channels), and three or four that only move: they take
  the sums of a tile of 32 × 3 pixels out, compute the gate, and bring the next tile in. Three buffers take turns.
  Each kind waits for the other at a barrier of its own, where the other says that it is done and goes on
  (`bar.arrive` and `bar.sync`): the products of a tile overlap the gate of the one before.
- The tensors are in the order of the operand of a product (`nets/span/lines.h`): a line of 128 bytes is a fragment
  of sixteen rows by eight columns, loaded and stored whole. A load costs the memory pipe of an SM two cycles per
  line that it touches, whatever it takes there (measured on a T4).
- conv_1, conv_cat and to_pixel share one kernel, in f32 sums. to_pixel writes whole lines, to its output as to the
  ring: two neighbouring lanes trade halves, so that each has eight neighbours of a row. The second form above gains
  nothing here: a product of eight inputs is too small for its additions (T4 at the f32 rate of a GeForce, 1080p: b8f64
  +0.4 %, b5f48 −0.9 %, for 1.5 to 2.3 dB).
- Each layer goes through the whole image, and the memory sets the pace: 5.1 GB for a 1080p picture at 64 channels, at
  237 GB/s (T4, `ncu`). Two things keep more of it in the L2: the SMs go down neighbouring strips side by side
  (`nets/span/shares.h`), so that the border that they share is still there, 11 % fewer bytes read at 1080p; and every
  other layer goes back up, so that it starts on what the one before wrote last, 2.3 % less time on the whole network.

T4 (40 SMs) at 900 MHz, driver 580.82.07, five ABBA rounds, direct kernels → these, 95 % interval of 0.3 points at
most:

| Per frame | 1280 × 720 | 1920 × 1080 |
|---|---|---|
| b8f64 | 41.5 → 10.9 ms (−74 %) | 92.1 → 24.2 ms (−74 %) |
| b5f48 | 18.4 → 5.3 ms (−71 %) | 40.0 → 12.0 ms (−70 %) |

The whole lines of to_pixel, and conv_1, conv_cat and to_pixel in strips side by side like the blocks, came after this
table: 1.5 ± 0.7 % less at 1080p for b8f64 and 3.4 ± 0.6 % for b5f48, 0.9 ± 0.3 % and 2.0 ± 0.9 % at 720p (T4, five
rounds).

A T4 is held at 70 W, which SPAN reaches: its clock then falls to about 735 MHz, whatever is asked for. A desktop RTX 20
has 160 W or more; its speed is still to be measured. The f32 sums of the direct kernels take three times as long as
these (T4). Compute Sanitizer finds no error (T4: memcheck, synccheck, racecheck).

### ArtCNN in one launch

`nets/artcnn/stream.cuh`, for the networks of 16 and 32 channels at every size, on every card. The whole network, from
the image in RGB to the image twice as large, is one launch of one block per SM: its layers give their rows to each
other in the shared memory of the block, where a layer of 32 channels wrote 133 MB at 1080p for the next one to read.

- The image is cut into strips of 64 columns (128 with 16 channels), that a block goes down two rows at a time. A strip
  alone gives 54 of them (118): the layers lack what is beyond its sides, and the ten others are computed twice.
- With 32 channels, an RTX 30 or 40 computes most of these only once. Strips side by side make a group, whose rows are
  cut into pieces: a block makes its rows of a strip, then the same ones of the strip on its right, for which it has
  kept the last columns of every activation (`seam.cuh`): 1,280 bytes for two rows, in the L2.
- Which rows of which strips a block makes is planned on the processor when the network opens (`plan.cpp`). Wide groups
  compute fewer columns twice, but have shorter pieces, each of which begins with seven stages that only serve the rows
  below: 13 groups for 32 strips on an L4 at 1080p. The stages of the sides of the image cost more, and how much is
  measured on each kind of card (`stream.h`).
- The twelve warps of a block are all at work together, two for each task, and wait for each other through counts,
  without a barrier: a layer gives its rows to the next one through shared memory. With 16 channels the tasks are the
  five layers and the image, whose warps read the rows to come while they write those that are done.
- With 32, the weights of a wide layer fill the registers of its warps (`points.cuh`): these do nothing but the products
  and leave the sums where the next activation will be. The warps of the first layer and those of the image make the
  activations there, each in an order that never changes: when they looked for what was ready, the network took 7 %
  longer (L4, 1080p). On an RTX 20, the last of the three comes from the warps that read it. Sixteen warps, four to a
  wide layer that finish its sums themselves, take a quarter longer on an L4.
- Most of what a warp gives leaves during later products, not between two units, for the tensor cores to have work.
- Two linear layers in a row are folded into one: the luma and the first two convolutions into a 5 × 5 from one channel;
  the last two into a 5 × 5 towards the four phases, with the path of the luma around the wide layers. A fold goes
  through pixels of its middle tensor that are outside the image, where the network has zeros: what it has too much
  depends on the pixels of the border only, and is taken away there.
- The three 3 × 3 of 16 or 32 channels by F(2, 3) on the rows and on the columns, 16 products for four pixels against
  36. Half of the additions of the way back are left to the products, a sum of products going on from what the additions
  before it gave: on an RTX 20, halves are added in the pipe of the tensor cores (measured on a T4; not on an L4).
- The last 5 × 5 as a product of polynomials down the rows: 6 products for the 10 of two rows.
- The transformed weights stay in registers, and nothing is spilled. With 32 channels a quarter of them has no room
  there: it is made again from the three others at each use.
- An RTX 20 gives 64 KB of shared memory to a block instead of 99: there, some activations have one buffer instead of
  two.

Time of an image (L4: 58 SMs, T4: 40, driver 580.82.07): the layers one by one, then this kernel; 95 % interval of 2
points at most:

| Card, clock, image | 32 channels | 16 channels |
|---|---|---|
| L4, 900 MHz, 1280 × 720 | 3.50 → 0.90 ms | 1.65 → 0.34 ms |
| L4, 900 MHz, 1920 × 1080 | 7.84 → 1.88 ms | 4.32 → 0.72 ms |
| L4, 900 MHz, 2560 × 1440 | 13.83 → 3.24 ms | 7.61 → 1.20 ms |
| T4, 900 MHz, 1280 × 720 | 6.91 → 2.48 ms | 2.96 → 0.95 ms |
| T4, 900 MHz, 1920 × 1080 | 15.40 → 5.30 ms | 6.25 → 2.05 ms |
| T4, 900 MHz, 2560 × 1440 | 27.21 → 9.33 ms | 11.06 → 3.49 ms |

The columns that the blocks keep are worth 5.2, 7.9 and 8.8 % of the time of an L4 with 32 channels, from the smallest
image to the largest (900 MHz, four passes each: 0.952 → 0.902, 2.038 → 1.877 and 3.549 → 3.237 ms). The kernel of the
others has nothing of this (`keeps_columns`, `stream.h`):

- an RTX 20 would take 11, 6 and 1 % longer (T4): its instruction cache misses twice as often;
- with 16 channels the strips are twice as wide: 4 % less at most (computed);
- an RTX 50: never measured. Both forms at the three sizes, on one, would tell.

The memory of the card does not slow this down at 900 MHz. At its usual clock, an L4 is at the limit of its 72 W with
this network, and goes as fast as the energy of an image lets it: there, a megabyte that leaves the L2 costs time. The
enlarged image, 50 MB at 1080p, would drive the columns out: it is written as the first to leave (`st.global.cs`), and
the last strip of a group throws its lines away once they are read (1 to 2 % less time there, 0.2 to 0.6 % more at 900
MHz). At 1,620 MHz without a rest, the columns are then worth 8 % at 1080p and 3 % at 1440p, where some of them still go
out, and nothing at 720p.

The products alone would take 0.52 ms on the L4 at 1080p and 900 MHz with 16 channels (deduced from their number). Not
measured on a GeForce.

Compute Sanitizer finds no error in it (L4 and T4: memcheck, synccheck, racecheck). racecheck does not follow an order made
by atomics: it judges the kernel with a barrier in the waits of its counts.

### What the L2 keeps

A result written in the L2 goes to the memory sooner or later, even if nobody reads it again. An L4 (48 MB,
measured with Nsight Compute) spares this only to a buffer rewritten again and again in less than half of its L2:
nothing goes out up to 20 MB, 12 MB per pass at 28, all of it from 40 on. Lines that are only read may take the
rest.

`discard.global.L2` (PTX, RTX 30 and later) throws a line of 128 bytes away; what it holds is then undefined until
something is written there. Two buffers of 16 MB made from each other in turn send out 17.5 MB per pass, 9.7 if
each launch first throws away what the one before has finished with (`kernels/discard.h`), 0.4 if each thread
throws away the lines that it has just read. It costs about 0.4 µs per MB at 900 MHz. Never thrown away: a line that
another launch still reads, or another tile of the same launch.

SPAN's waves and TemporalFix's windows are cut after this rule (`nets/tfix/bands.h`): the launch that follows throws away
what nobody reads any more, since a launch of its own for that costs 8 µs. A full-size window at 1080p on an L4 took 314
MB from the memory and sent 286 back; it now takes 251 and sends 82.

RIFE's blocks do the same where an instant writes more than the L2 holds (`RifeFusedEngine::spare_memory`). At 1080p the
memory gives 182 MB and takes 59 back, instead of 208 and 114. An L4 takes 4.6 % (RIFE 4.25) and 5.2 % (4.22 lite) less
time for the instant at 900 MHz, 8.4 and 8.9 % less at 1,620 MHz, where it has the ratio of compute to memory of an RTX
4070 Ti; at 1440p 2.0 to 2.3 %, and 3.2 to 3.7 % (five ABBA rounds). DistilDRBA, whose instant writes less, throws
nothing away. Neither does a card whose L2 has already sent these lines to the memory, an RTX 30 (`still_held`).

`st.global.cs` marks what it writes as the first to leave. ArtCNN's enlarged image goes out this way where the blocks
keep columns from a strip to the next: it leaves the L2 sooner or later, and would take these with it. Measured on an L4
at 1080p, for an image: the memory gives 11 MB and takes 63, against 15 and 67 without these columns, and 12 and 75 when
nobody throws them away. At 1440p some of them go out: 61 and 127, against 44 and 110.

A kernel that throws lines away is compiled twice, with its discards and without (`Both`, `kernels/discard.cuh`). In a
single version, the launches that had nothing to throw away jumped over them at their head, and took 0.3 to 0.4 µs
longer: 1 to 2 % of DistilDRBA and of SPAN. ptxas puts that code back at the head wherever the source, or the PTX, has it.

### Kernel verdict

When a video opens, every network loaded under CUDA (SPAN, TemporalFix, RIFE, DistilDRBA, GMFSS) and the
ingestion of the source's frames are judged against the same model or call under Vulkan in reference mode
(`gpu::kReferenceKernels`: the direct kernel of each layer, float sums). The inputs are synthetic frames at the
working size (flat areas, thin lines, gradient, grain, saturated flats, a moving disc); the CUDA side goes through
the playback paths: the ingestion of NV12 and P010 host frames (and of planar ones when NVDEC does not take the
source: 10-bit H.264, 4:4:4) in the source's colour, with the downscale filter and the debanding; for SPAN the ring
epilogue (`enqueue_ring`, with and without an output) and the moving tiles;
for interpolation two instants and two consecutive pairs (`rife_time`, `rife_frames`), the warp as played (filter,
poses, the law from the middle, the frames enlarged to twice the flow's size when SPAN plays), then the global motion on
its own, written into the ring,
DistilDRBA's call that only changes the instant and GMFSS's second pair. Not judged: the other formats a CPU decoder
hands over (8-bit planar 4:2:0, 4:2:2, 12-bit 4:2:0), among them an AV1 source on a card whose NVDEC does not take it;
the poses written straight into a ring slot, as playback does (`warp_blend_poses_ring`), seen towards a tensor only;
a pair after a still one. Every network loaded under CUDA is judged: the motion
at 720p, which GMFSS played without a Vulkan counterpart, is removed (audit 6, H04). A verdict's key also
holds the `KIRARI_AB_*` bench variables that change the CUDA kernels (`src/app/play/player/bench_env.h`). Each image
must pass every criterion: PSNR, worst 64×64 tile, worst row or column, mean shift of a plane and of a tile (level
shift, colour cast) and detail ratio (blur or added noise), and the distinct levels of the sky gradient (banding). All
come from one reading of the two images, as their tensors hold them (`measure_verdict`, one thread per plane).
The floors in `kernel_verdict.h` are 40 dB over the image and 25 on a tile, a row or a column, deduced for SPAN and
TemporalFix, measured for the networks that interpolate (below). A refusal moves the whole chain to Vulkan, with a
notice on screen and in the log; with a preset, the chain is derived again for Vulkan's tier before it loads there. A
CUDA backend that does not open moves it the same way. Without a Vulkan module to take over, the refused network's stage
goes (SPAN, TemporalFix or interpolation) until "Retry". A network the native side could not run is refused without being
kept, unless it lost the CUDA context on a kernel fault (kept as a crash); the networks after it are then left without a
verdict. A device lost while the CUDA chain loads is kept like one in playback. A device lost in playback with a CUDA
chain (`src/app/play/engines/cuda_loss.h`):
an error that names a kernel fault (illegal address, assert) on a screen that still answers is kept as our crash
for 30 days; a TDR or an error of the environment (timeout, 999, ECC) is kept as a first loss, and a second one
with the same chain within 30 minutes keeps it for 3 days; a loss on waking from sleep is not held. A kept crash
moves the chain (card, driver, module, SPAN model, size and the networks under CUDA) to Vulkan, with a relaunch
that says so; "Retry" in Video > General forgets the kept refusals and reopens CUDA. Verdicts are cached per card,
driver, CUDA and Vulkan modules, network, model, size and trials (`kernel-verdicts.tsv`; a full file drops its
passed verdicts, the least recently opened first, before its refusals and crashes); a missing Vulkan reference is
retried after a day, and a reference out of video memory, like a CUDA pass out of memory, is not kept (said on
screen). Opening cost, paid once per key: the build of each Vulkan reference, then, for RIFE 4.25 at 1080p on an L4 with
12 processors, 1.2 s of frames, passes and comparison. A kept refusal applies even with the check turned off, which is
done by `--no-kernel-check` or the Advanced checkbox "Check the kernels" (on by default), which also turns off the
Vulkan checks below. Code:
`src/app/play/engines/kernel_verdict.h`, `verdict_probes.h`, `verdict_judge.h` and
`src/app/play/live/chain_verdict.h`.

**The floors of the networks that interpolate** (L4, driver 580.82.07) lie between right kernels, at 52 sizes from
320 × 240 to 2560 × 1600 and with both filters of RIFE's warp, and fifteen faults put on purpose in one residual layer
of eight, from 480 × 360 to 1920 × 1080: a weight lost for sixteen channels, a channel 10 % too strong, the biases of
other channels, a slope lost, mirrored weights, the last column, row or cell not written, a cell at zero, the image read
two pixels too far, the wrong tensor, a layer not run. The lowest that right kernels keep, then the floor:

| | RIFE 4.25 | RIFE 4.22 lite | DistilDRBA | Global motion |
|---|---|---|---|---|
| Over the image | 52.6 dB, 48 | 51.7 dB, 48 | 65.2 dB, 58 | 72.7 dB, 60 |
| Worst tile | 35.6 dB, 32 | 35.7 dB, 32 | 49.8 dB, 40 | 68.4 dB, 50 |
| Worst row or column | 30.9 dB, 26 | 29.3 dB, 26 | 47.4 dB, 40 | 68.3 dB, 50 |
| Faults refused at each size | 13 to 15 of 15 | 14 or 15 of 15 | 12 to 14 of 15 | see below |

- RIFE's lowest are with the Catmull-Rom filter, playback's default, which sharpens deviations too: up to 2.4 dB under
  the bilinear one.
- Two faults pass at some sizes: a channel 10 % too strong in RIFE, which leaves at least 48.3 dB over the image and
  33.0 on a tile, and eight channels of a single pixel at zero, 50.6 and 34.4. At 480 × 360, two more change nothing in
  DistilDRBA.
- 25 dB on a tile let a wrong one through in a large image: among the two thousand tiles of a 4K one, it leaves 58 dB.
- The networks are judged without the global motion of playback's warps (`kernels/spec/warp_pan.h`). It replaces their
  motion all at once where the two are less than a pixel apart, and the rounding of a right kernel decides that for some
  pixels: with it, right kernels of DistilDRBA went down to 45.2 dB over the image, 56.1 at 1920 × 1080, and the chain
  went to Vulkan. It has images of its own: a slow pan, and a motion given to both sides, still but over a quarter of
  the frame, which goes against the pan. A warp that leaves the global motion out, takes it everywhere, forgets its
  fade, reverses it or finds a pan a tenth too short keeps at most 56, 46 and 44 dB there (imitated on the processor, at
  16 sizes).
- After SPAN, a motion warps frames twice as large: the check enlarges the pair's own. It drew the scene at that size,
  another image, whose cells and lines are elsewhere: two motions that differ where the pair is flat give the same image
  of it, and not of that one. Right kernels of RIFE 4.25 kept 50.5 dB there, 29.0 on a tile and 25.9 on a row or a
  column; they keep 59.2, 36.5 and 35.4 on the pair enlarged (bilinear).
- A strip narrower than half a tile, at the right or at the bottom, is judged with the tile beside it, for every
  network. At 800 × 450, 32 × 2 pixels were a tile of their own, on which right kernels of GMFSS kept 32.05 dB.
- Counting only the deviation that a shift of one pixel does not explain separates them no better: not kept.

**GMFSS's floors** are 45 dB over the image, 32 on a tile and 25 on a row or a column; 33, 24 and 17 for an image of
fewer pixels than 640 × 360. They were 40, 25 and 16, and told little: right kernels went down to 44.9, 26.5 and
20.0 dB, an earlier form of them, as right, was refused at 2560 × 1600, and a fault could leave 25 dB on a tile and
pass. Two causes:

- the Vulkan reference rounded GMFlow's positions to FP16 ("Fused networks", below). It is now as close to the exact
  pair (ONNX Runtime, FP32) as CUDA's kernels: 52.5, 61.7 and 58.6 dB at 640 × 360, 1280 × 720 and 1920 × 1080, against
  50.2, 60.7 and 58.7 (L4);
- the cells of the scene's sky were all alike: several motions are right there, a cell apart, and GMFlow, which compares
  a token with all those of the image, gave now one, now the other, by the smallest rounding. Each cell now has a colour
  of its own (`VerdictCells::kApart`), and its motion one answer. The other networks keep the former scene, on which
  theirs is as sure.

From 640 × 360 to 3440 × 1440, right kernels at 43 sizes on the L4 and five on a T4 keep at least 48.6 dB over the
image, 35.6 on a tile and 28.8 on a row or a column. Against them, 285 faults put on purpose, one at a time, in all the
stages of the network: an edge row or column not written, a cell or eight rows at zero, eight rows read one too far or
left from the wave before, a wave of rows lost or cut short, a splat lost, its sides swapped or its instant 0.03 off,
weights lost, mirrored or 10 % too strong. At 640 × 360, 1280 × 720 and 1920 × 1080 (L4), those refused, and the most
visible of those that pass, by the worst tile of what it changes in the right image:

| Stage | Refused | The most visible that passes | Its worst tile |
|---|---|---|---|
| GMFlow, features | 25 of 39 | sixteen inputs lost at a tap, 640 × 360 | 38.1 dB |
| GMFlow, transformer | 40 of 75 | last column not written, 1280 × 720 | 32.2 dB |
| GMFlow, matchings | 51 of 108 | last row not written, 1920 × 1080 | 32.2 dB |
| GMFlow, upsampling | 6 of 36 | eight rows left from the wave before, 1280 × 720 | 34.3 dB |
| Motions, MetricNet | 40 of 210 | eight rows left from the wave before, 1920 × 1080 | 32.2 dB |
| FeatureNet | 49 of 114 | eight rows at zero, 1280 × 720 | 32.3 dB |
| Splats | 27 of 39 | a wave of rows cut short, 1920 × 1080 | 40.0 dB |
| IFNet | 59 of 135 | last row not written, 1920 × 1080 | 32.1 dB |
| GridNet | 58 of 99 | a wave of rows read one away, 1920 × 1080 | 35.3 dB |

In all, 132, 109 and 114 of the 285 at the three sizes. On the former scene with this reference, right kernels go down
to 26.8 dB on a tile (2560 × 1440). Floors four decibels under them refuse 128 faults at 640 × 360 and 85 at
1920 × 1080, and let through one that leaves 22.8 dB on a tile.

Under 640 × 360, GMFlow has few tokens to find a motion with, and CUDA's rounding moves it more: at 640 × 272, 41 dB
against the exact pair, where Vulkan has 51. Right kernels at 14 sizes from 320 × 240 up keep 36.5, 28.1 and 20.8 dB.
The lower floors refuse 88 of the 285 faults at 384 × 288 and 79 at 640 × 272, and let none through that leaves less
than 24 dB on a tile.

### The encoder

RIFE, DistilDRBA and TemporalFix start with the same small network, once per image: a 3 × 3 of stride 2 from the three
colours to sixteen channels, two 3 × 3 that keep them, then a layer of their own, a transposed 4 × 4 for the first two,
a 3 × 3 for the third. The common engine made it in four launches, with three tensors in the card's memory between them.
One launch now makes the four layers (`kernels/conv/encoder.cuh`), and nothing between two of them leaves the shared
memory:

- a block per SM, whose warps each hold all the weights in their registers. It goes down strips of 128 columns, one row
  of every layer per step; between two layers there are only two to four rows;
- a row of inputs is read once: a warp adds it at once to the three rows of outputs that take it;
- a warp waits for its two neighbours only, whose columns it reads, at a barrier of its own;
- the rows of the image come to the L2 two steps ahead. Without this, the products waited for the card's memory a sixth
  of the time at 1080p (L4, 900 MHz).

The same launch writes the image as texels, which the blocks sample (below). DistilDRBA's sixteen channels of encoding,
and their mean by fours, do not leave room for the weights of its last layer in the registers: these stay in shared
memory. TemporalFix needs the reduced sizes of the image and of its encoding: a second launch makes the three
(`nets/tfix/frame.cu`), as six rows of pixels more do not fit in the first.

For a motion, this launch is all that reads the frames, and it takes them where the chain has them
(`KernelOps::rife_frames`), with zeros around: of the network's input, only the instant is written. The frames were
copied there first, two per pair for RIFE and four per image for DistilDRBA: with one image created in each pair, 7 % of
RIFE (4.25: 3.28 → 3.04 ms) and 26 % of DistilDRBA (1.65 → 1.22 ms) on the L4 at 900 MHz, 1080p. A network that gives an
image still warps the copies.

Common engine → this kernel, in ms: 900 MHz, driver 580.82.07, ABBA rounds, 95 % interval of 0.3 points at most on the
L4 at 1080p, of 2 elsewhere (3.3 for the smallest figure of the T4):

| Card, size | RIFE 4.25, pair | RIFE 4.22 lite, pair | DistilDRBA, trio | TemporalFix, a frame at full size | at half size |
|---|---|---|---|---|---|
| L4, 1280 × 720 | 1.92 → 1.73 | 1.86 → 1.67 | 0.87 → 0.89 | 0.32 → 0.17 | 0.12 → 0.08 |
| L4, 1920 × 1080 | 3.69 → 3.23 | 3.82 → 3.34 | 1.46 → 1.43 | 0.69 → 0.30 | 0.21 → 0.11 |
| L4, 2560 × 1440 | 7.24 → 5.90 | 7.39 → 6.09 | 2.26 → 2.24 | 1.31 → 0.51 | 0.35 → 0.17 |
| T4, 1920 × 1080 | 8.00 → 6.71 | 8.70 → 7.47 | 2.53 → 2.49 | 1.55 → 0.65 | 0.47 → 0.19 |

DistilDRBA works on an image reduced by four or by eight: half of what its encoder takes is the reading of the full one,
and a block has few rows to give after the first ones, which only fill its shared memory. At 720p this costs more than
the rest saves: 1.6 % of a trio, 0.3 % of one that follows another, which has a single image to encode.

### RIFE's assembly

Each block of RIFE reads up to 28 channels at the size of the image: the two images and their encodings warped by the
flow so far, the mask, the features and the flow of the blocks before. The former kernels wrote that input, enlarged
those tensors to full size, or read the images point by point: a third of an instant. The assembly (`nets/rife/glue.cuh`)
does the input of a block and its first convolution in one launch, and never writes the input:

- the texture units sample the images. The encoder writes them for that, twelve bytes per pixel: colours on ten bits,
  encodings on sixteen. A texture places a sample to 1/256 of a pixel. Colours on eight bits and encodings on ten would
  have cost 7 to 10 dB on the created image;
- the flows stay at the size of the blocks that found them, one table per size (1/8, 1/4, 1/2) to which every block of
  that size adds its own (`tables.h`): three interpolations per pixel at most, whatever the number of blocks;
- in each quarter of an SM, one warp samples and two multiply, a ring of a few rows in shared memory between them. The
  sampler keeps four sets of fetches on their way, so the products hide the time of the memory. Four such groups go down
  the image side by side: the second one to read a border finds it in the texture cache.

The engine keeps the images of its pair, 50 MB at 1080p; 34 MB of the lane's shared area are enough for the rest. These
images are read by every block, more than the L2 holds. Setting a part of it aside for them (persistent lines, which the
launch that writes a texel must ask for: a texture ignores the policy of its own launch) made a created image 2 to 3 %
faster alone, and the frame 0.5 to 1.1 % slower once SPAN runs between two pairs, at the ratio of compute to memory of an
RTX 4070 Ti: not kept.

The launches wait for this memory alone: on an L4 they take as long at 1,620 MHz as at 900. So the last three blocks go
over the images by quarters, back and forth (`rife::Walk`): from the right, from the left, from the right. Each starts
with what the one before read last, which a large L2 still holds, and the result has the same bits. A quarter costs each
SM the start of a strip, in all 2 % of the instant at 720p, where the L2 holds the images anyway: the blocks do so only
above four fifths of an L2 of 16 MB or more (`gains_back_and_forth`, `kernels/discard.h`), that is at 1080p on an RTX
4070 Ti, at 1440p on an RTX 4090. From the same side every time, quarters are slower than none. L4, driver 580.82.07,
three ABBA rounds for 4.25 at 1080p, two otherwise (at 1,620 MHz, the ratio of compute to memory of an RTX 4070 Ti):

| L4 | 4.25, instant | 4.25, pair | 4.22 lite, instant | 4.22 lite, pair |
|---|---|---|---|---|
| 1920 × 1080, 1,620 MHz | 1.907 → 1.833 ms (−3.8 %) | 2.039 → 1.977 ms (−3.0 %) | 1.980 → 1.902 ms (−4.0 %) | 2.093 → 2.010 ms (−4.0 %) |
| 2560 × 1440, 1,620 MHz | 3.977 → 3.786 ms (−4.8 %) | 4.295 → 4.085 ms (−4.9 %) | | |
| 1920 × 1080, 900 MHz | 2.785 → 2.756 ms (−1.1 %) | 2.960 → 2.929 ms (−1.0 %) | 2.901 → 2.864 ms (−1.3 %) | 3.047 → 3.005 ms (−1.4 %) |
| 2560 × 1440, 900 MHz | 5.130 → 4.963 ms (−3.3 %) | 5.433 → 5.269 ms (−3.0 %) | | |

Beside two images of SPAN the launches of a pair of 4.25 gain as much, 2.48 → 2.42 ms (1080p, 1,620 MHz, CUPTI). Tried
on top of it and not kept: the first block, which has no flow, on images that the encoder's texels are reduced to
beforehand (0.2 % of a pair at best); the images in the memory that the card compresses by itself (0.5 to 1 % on real
frames).

L4 and T4 at 900 MHz, driver 580.82.07, five ABBA rounds (three at 1920 × 800 and 2560 × 1440), former kernels →
assembly, 95 % interval of 0.2 points at most on the L4, 0.9 on the T4:

| Card, size | 4.25, instant | 4.25, pair | 4.22 lite, instant | 4.22 lite, pair |
|---|---|---|---|---|
| L4, 1280 × 720 | 2.35 → 1.79 ms (−24 %) | 2.75 → 2.20 ms (−20 %) | 2.22 → 1.72 ms (−22 %) | 2.60 → 2.13 ms (−18 %) |
| L4, 1920 × 800 | 3.43 → 2.56 ms (−25 %) | 4.04 → 3.18 ms (−21 %) | 3.36 → 2.62 ms (−22 %) | 3.97 → 3.22 ms (−19 %) |
| L4, 1920 × 1080 | 4.33 → 3.30 ms (−24 %) | 5.14 → 4.14 ms (−20 %) | 4.23 → 3.39 ms (−20 %) | 5.06 → 4.21 ms (−17 %) |
| L4, 2560 × 1440 | 7.41 → 5.89 ms (−20 %) | 9.18 → 7.81 ms (−15 %) | 7.24 → 5.98 ms (−17 %) | 9.01 → 7.89 ms (−12 %) |
| T4, 1280 × 720 | 5.19 → 3.90 ms (−25 %) | 6.08 → 4.84 ms (−20 %) | 4.79 → 3.69 ms (−23 %) | 5.68 → 4.63 ms (−18 %) |
| T4, 1920 × 1080 | 10.15 → 7.24 ms (−28 %) | 11.92 → 9.12 ms (−23 %) | 9.80 → 7.31 ms (−25 %) | 11.56 → 9.17 ms (−20 %) |

At the f32 rate of a GeForce (the same L4, every f32 product issued twice), the instant at 1080p goes from 4.54 to
3.53 ms for 4.25 (−22 %) and from 4.45 to 3.62 ms for 4.22 lite (−19 %).

### Residual layers

y = PReLU(x + β · 3 × 3(x)): RIFE 4.25 has 40 of them, 4.22 lite 32, DistilDRBA 24 and GMFSS's IFNet 32, which took
about half of the time of RIFE and DistilDRBA. They follow each other by eight, of 32 to 192 channels, on images of 60 ×
34 to 480 × 272 pixels at 1080p. Such a run is a chain (`residual::Chain`, `kernels/conv/residual.h`), which owns the
tensors its layers take in turns; at 96 channels it may hold several images, like the six of a window of
TemporalFix, whose first block has four of these layers (docs/temporalfix.md). On an image this small, bringing the
weights to the SMs takes as long as the products: a block keeps in its registers those of 16 or 32 outputs and goes over
its share of the image. Two kernels:

- 32, 64 and 96 channels (`residual.cuh`): Winograd in f16, F(2, 3) on the columns and F(4, 3) or F(2, 3) on the rows,
  3 or 4 products per pixel instead of nine. The two transforms are apart: a column of pixels is read and transformed
  once for all the cells that use it;
- 128 and 192 channels (`residual_direct.cuh`): the nine products. These are the first blocks, and a network amplifies
  their rounding noise the most: in GMFSS's IFNet at 1080p, −59 dB of it in the layers of the first block alone leave
  37 dB over the created image. The tensor cores add in f16 the products of one tap for 32 or 48 inputs; everything after
  that is in f32, with the weights of the model, and what a pixel loses when it is rounded goes to the next layer beside
  it. The noise is 1 to 4 dB under that of the former f32 layers. Winograd on the rows only, 20 % faster at 192 channels
  and 13 % at 128, had 6 to 9 dB more: not kept.

Most of the warps only multiply, four bring the image in and take the sums away. They wait for each other through counts
in shared memory (`kernels/count.cuh`), one of each kind per buffer; a barrier would hold the tensor cores until the last
warp comes. The tensors have a frame of zeros around the image: nothing is tested when they are read.

L4 (58 SMs) and T4 (40 SMs, the generation of the RTX 20) at 900 MHz, driver 580.82.07, five ABBA rounds (three for GMFSS
on the T4), former layers → these, 95 % interval of 0.1 points at most on the L4, 1 point on the T4 unless said:

| Card, size | RIFE 4.25, instant | RIFE 4.22 lite, instant | DistilDRBA, instant | GMFSS, created image |
|---|---|---|---|---|
| L4, 1280 × 720 | 3.17 → 2.34 ms (−26 %) | 2.92 → 2.21 ms (−24 %) | 2.48 → 1.35 ms (−45 %) | 16.70 → 15.30 ms (−8 %) |
| L4, 1920 × 1080 | 5.44 → 4.31 ms (−21 %) | 5.25 → 4.22 ms (−20 %) | 1.55 → 1.30 ms (−16 %) | 33.98 → 32.39 ms (−5 %) |
| T4, 1280 × 720 | 6.40 → 5.29 ms (−17 %) | 5.97 → 4.89 ms (−18 %) | 3.50 → 2.53 ms (−28 %) | 63.0 → 61.5 ms (−2 ± 1 %) |
| T4, 1920 × 1080 | 12.20 → 10.30 ms (−16 %) | 12.11 → 10.10 ms (−17 %) | 2.67 → 2.27 ms (−15 %) | 146.7 → 143.6 ms (−3 ± 7 %) |

The former layers sum in f32, which a GeForce does at half the rate of these data-centre cards. At that rate (the same L4,
every f32 product issued twice), the instant at 1080p goes from 7.13 to 4.53 ms for RIFE 4.25 (−36 %), from 6.90 to
4.43 ms for 4.22 lite (−36 %), from 2.16 to 1.38 ms for DistilDRBA (−36 %).

The image must not depend on which warp comes first. Eight layers of each shape at up to six sizes, replayed 300 times
at 2,040, 900 and 300 MHz on the L4, give the same bits. Compute Sanitizer's memcheck and synccheck find no error on
either card; racecheck does not follow an order made by atomics, and passes on the L4 with a barrier added to each wait
(`Count::wait()`) and before the writes that take the place of what the same warp has read.

### Counts on an RTX 20

The warps of most kernels wait for each other through these counts, to which each of the 32 lanes of a warp added one.
Later cards add for a whole warp with one instruction, 2.1 cycles of the SM (counted on an L4). An RTX 20 adds for one
lane after the other: 32 cycles, during which the loads of the other warps take twice as long (T4). A single lane takes
2.1 there: it counts for its warp, once the others have come and a fence is passed. The kernels of the later cards are
the same, bit for bit. T4 at 900 MHz, driver 580.82.07, two ABBA rounds (three for DistilDRBA), in batches of 40 to 75
ms: longer ones reach the 70 W of the card, whose clock then falls.

| Network | 1280 × 720 | 1920 × 1080 |
|---|---|---|
| ArtCNN, 32 channels | 3.10 → 2.48 ms (−20 %) | 6.65 → 5.30 ms (−20 %) |
| ArtCNN, 16 channels | 1.16 → 0.99 ms (−14 %) | 2.49 → 2.14 ms (−14 %) |
| RIFE 4.25, pair | 3.68 → 3.32 ms (−10 %) | 6.90 → 6.18 ms (−10 %) |
| RIFE 4.25, instant | 3.34 → 2.94 ms (−12 %) | 6.24 → 5.51 ms (−12 %) |
| RIFE 4.22 lite, pair | 3.51 → 3.21 ms (−9 %) | 7.03 → 6.40 ms (−9 %) |
| RIFE 4.22 lite, instant | 3.17 → 2.85 ms (−10 %) | 6.36 → 5.72 ms (−10 %) |
| DistilDRBA, trio | 1.58 → 1.46 ms (−8 %) | 2.50 → 2.26 ms (−10 %) |
| DistilDRBA, trio that follows | 1.41 → 1.29 ms (−9 %) | 2.23 → 2.00 ms (−10 %) |
| DistilDRBA, instant | 1.17 → 1.06 ms (−10 %) | 1.84 → 1.63 ms (−12 %) |
| TemporalFix at full size, without its encoder | 5.04 → 4.66 ms (−8 %) | 10.28 → 9.54 ms (−7 %) |
| TemporalFix at half size, without its encoder | 1.50 → 1.37 ms (−8 %) | 2.99 → 2.77 ms (−7 %) |

GMFSS takes as long as before (pair: 98.8 and 258 ms). SPAN and the encoder do not count this way: their warps meet at
barriers.

A warp that waits looks at the count again and again, and each look takes a turn of the scheduler and one of the shared
memory. A pause of 20 ns between two looks leaves these to the warps that have something to do: ArtCNN with 16 channels
takes 3.3, 4.0 and 3.9 % less on the T4, from 720p to 1440p (0.95, 2.05 and 3.49 ms, three ABBA rounds); 80 ns give the
same. The others come late instead, and look without a pause: ArtCNN with 32 channels would take 2 % more, RIFE 0.5 to
1.5 %, DistilDRBA and TemporalFix 2 %.

### Second convolutions and heads

Around its residual layers, a block has a 3 × 3 of stride 2, which doubles the channels of an image half as wide and half
as high, then a transposed 4 × 4 whose 52 outputs are the flow, the mask and the features of four points. The common
engine took three to nine times the time of their products there: many weights for few pixels. They have kernels that
keep these weights in the registers of a block per SM:

- the second convolutions (`kernels/conv/down.cuh`) of RIFE, DistilDRBA, TemporalFix and GMFSS's IFNet: the nine
  products. A warp makes 8 to 32 outputs whole. The teams of a block take the rows of a strip in turn, and each brings
  in its next one during the products of the one it is at;
- the heads of RIFE's fine blocks (`nets/rife/head.cuh`), by Winograd: the outputs of a same parity are a 2 × 2 convolution
  of the pixels, and F(2, 2) both ways makes nine products of the sixteen. The outputs are not written: four warps out of
  sixteen turn them into what the blocks after this one read (`tables.h`) or, after the last block, into the motion of the
  image, with the flows of all the blocks. `nets/rife/image.cu` makes the image from it where the network's own is asked
  for;
- the heads of its coarse blocks (`nets/rife/head_direct.cuh`): the sixteen products. Winograd would round more, where the
  network amplifies it.

L4 and T4 at 900 MHz, driver 580.82.07, five ABBA rounds (three at 1920 × 800 and 2560 × 1440), common engine → these
kernels, 95 % interval of 0.2 points at most on the L4, 1.3 on the T4:

| Card, size | 4.25, instant | 4.25, pair | 4.22 lite, instant | 4.22 lite, pair |
|---|---|---|---|---|
| L4, 1280 × 720 | 1.78 → 1.51 ms (−15 %) | 2.19 → 1.94 ms (−12 %) | 1.72 → 1.46 ms (−15 %) | 2.12 → 1.88 ms (−11 %) |
| L4, 1920 × 800 | 2.55 → 2.20 ms (−14 %) | 3.17 → 2.83 ms (−11 %) | 2.61 → 2.28 ms (−13 %) | 3.21 → 2.90 ms (−10 %) |
| L4, 1920 × 1080 | 3.29 → 2.90 ms (−12 %) | 4.12 → 3.73 ms (−10 %) | 3.38 → 3.03 ms (−10 %) | 4.20 → 3.86 ms (−8 %) |
| L4, 2560 × 1440 | 5.88 → 5.25 ms (−11 %) | 7.80 → 7.18 ms (−8 %) | 5.97 → 5.42 ms (−9 %) | 7.89 → 7.35 ms (−7 %) |
| T4, 1280 × 720 | 3.88 → 3.36 ms (−13 %) | 4.82 → 4.30 ms (−11 %) | 3.67 → 3.32 ms (−10 %) | 4.63 → 4.28 ms (−8 %) |
| T4, 1920 × 1080 | 7.53 → 6.76 ms (−11 %) | 9.83 → 9.01 ms (−8 %) | 7.61 → 6.84 ms (−10 %) | 9.65 → 8.93 ms (−7 %) |

DistilDRBA, which has the second convolutions alone, gains 4 to 5 % on an instant (L4), and GMFSS 1 % on a created image.
At the f32 rate of a GeForce (the same L4, every f32 product issued twice), the instant at 1080p goes from 3.52 to
3.00 ms for 4.25 (−15 %) and from 3.61 to 3.13 ms for 4.22 lite (−13 %).

### DistilDRBA

`DrbaFusedEngine` (`nets/drba`) shares with RIFE's engine the encoder, the residual chains, the second convolutions, the
heads and their tables. What is its own:

- the assembly (`nets/drba/glue.cuh`): the 58 inputs of the first block, the 109 of the next two and their first
  convolution. 57 of the 109 are fixed: the three reduced images and their encodings. Their share of the sums is computed
  once per trio and kept; an instant only adds that of the images warped by the flow so far, of the mask, the features
  and the flow. The sums go to f32 after each row of taps: 61 to 65 dB against the double-precision definition, where
  f16 everywhere gives 59 to 61;
- the end (`nets/drba/end.cu`): the last block's flow and mask, enlarged to the image;
- three images per call, of which playback brings one: at ×2 every trio starts one image after the one before. The engine
  keeps the encodings of the others (`nets/rife/ring.h`), when the player says that a call follows
  (`Engine::next_pair_follows`) or only changes the instant (`next_times_only`).

L4 (58 SMs) and T4 (40 SMs) at 900 MHz, driver 580.82.07, five ABBA rounds (three at 1920 × 800 and 2560 × 1440),
former engine → this one, 95 % interval of 0.3 points at most. *Next trio*: the one that starts an image further, which
is every trio at ×2; *instant*: one more image of the same trio:

| Card, size | Trio | Next trio | Instant |
|---|---|---|---|
| L4, 1280 × 720 | 1.60 → 0.88 ms (−45 %) | 1.60 → 0.77 ms (−52 %) | 1.30 → 0.61 ms (−53 %) |
| L4, 1920 × 800 | 2.18 → 1.21 ms (−45 %) | 2.18 → 1.02 ms (−53 %) | 1.75 → 0.77 ms (−56 %) |
| L4, 1920 × 1080 | 1.65 → 1.46 ms (−11 %) | 1.65 → 1.23 ms (−25 %) | 1.23 → 0.95 ms (−23 %) |
| L4, 2560 × 1440 | 5.07 → 2.27 ms (−55 %) | 5.07 → 1.92 ms (−62 %) | 4.00 → 1.51 ms (−62 %) |
| T4, 1280 × 720 | 2.92 → 1.57 ms (−46 %) | 2.92 → 1.41 ms (−52 %) | 2.44 → 1.17 ms (−52 %) |
| T4, 1920 × 1080 | 2.89 → 2.54 ms (−12 %) | 2.89 → 2.25 ms (−22 %) | 2.18 → 1.84 ms (−15 %) |

The former engine had kernels of its own at 1920 × 1088 alone, hence the smaller gain there. At the f32 rate of a GeForce
(the same L4, every f32 product issued twice), the instant goes from 1.31 to 1.00 ms at 1080p (−23 %) and from 1.35 to
0.64 ms at 720p (−52 %).

### GMFSS's networks

**FeatureNet, MetricNet and GridNet** (`nets/gmfss/network.cuh`), from the RTX 30 on, use the resident kernels
(`kernels/conv/net.h`), whose weights stay in the registers of one block per SM while the image goes through shared
memory:

- the 3 × 3 of 64 inputs and outputs, or of several times as many, by SPAN's Winograd (`winograd_layer.cuh`), 24
  products for eight pixels against 72; the others directly, down strips of the image (`strip.cuh`, `image.cuh`);
- by bands (`kernels/conv/bands.h`, replayed row by row by `conv_bands_test.cpp`): at 1080p a tensor of GridNet takes
  71 MB, and the memory carried it for longer than the SMs computed it. Its layers are cut into chains that go down
  the image a few rows at a time, each output a ring in the L2. The cuts and the height of the bands are those that
  take the least time, from the time of each kernel, the L2, the SMs and the memory of the card. An RTX 30, whose L2
  holds a few rows, keeps whole layers;
- its transposed 4 × 4 of stride 2 by the same Winograd (`winograd_double.cuh`): the outputs of a same parity are a 2 ×
  2 convolution of the pixels, F(5, 2) on the rows and F(3, 2) on the columns, 24 products for fifteen of them against
  60;
- GridNet's end, 64 to 256 channels, PixelShuffle, 64 to 3 colours, is linear: one convolution at load time, 26 times
  fewer products (`nets/gmfss/grid_tail.cuh`).

On an RTX 20, without the shared memory for it, the convolutions of `kernels/conv` in f32 sums, by the widest tile of
outputs (64, 32, then 16) that divides the layer's (`nets/gmfss/plan.cuh`), and GridNet's end by bands.

**The splats** (`nets/gmfss/splat.cu`), on every card: both sides push their image and their features by their motions,
225 MB of features at 1080p. For each created frame, an index of the six motions gives the sources that reach a pixel,
and their weights. The sums are then made for the few rows that a wave of GridNet is about to read, in the L2: the
pushed features are never written whole. Beyond 128 sources, a pixel has its sums made apart, by atomics.

**The IFNet** of the fusion (`nets/gmfss/ifnet_native.cpp`) is that of an earlier RIFE, on the images at half size: four
blocks, without encodings nor features, whose masks add up as the flows do. Its blocks are RIFE's: the assembly
(`nets/rife/glue.cuh`, `Net::kPlain`), then the same trunk (`nets/rife/trunk.h`), whose head leaves a table of flows and
one of masks. `ifnet_image.cu` makes the texels of the two images from their planes, then the image of the middle.
Before, each block had its input written in full, the common engine around its residual layers, and read again what all
the blocks before had given. At 1080p (images of 960 × 544), by created image: L4, 2.36 → 1.40 ms at 900 MHz (−40 %),
1.55 → 0.92 ms at 1,620 MHz (−40 %); T4, 4.44 → 2.94 ms (−34 %). Against ONNX Runtime in FP32, six pairs of real 720p
pictures at two instants (L4), its image has 71.2 to 81.3 dB, 74.2 on average, against 71.5 to 81.3, and 74.4, before.
f16 sums in the assembly of the last two blocks, as RIFE's, would leave 73.2 on average, for no time (L4).

**GMFlow's transformer**, 833 of the pair's 1,042 GMAC at 1080p, has kernels of its own from the RTX 30 on, one block
of eight warps per SM (`nets/gmflow/resident_transformer.cu`):

- the attention goes by regions rather than by masked windows (`windows.h`): the mask hid 44 % of the products of the
  shifted layers at the eighth, 12 % at the quarter. A warp keeps 32 queries and their sums in its registers, the keys
  and the values come through shared memory. It goes by turns (`attention_order.h`): the products by a tile of keys,
  then those by the values of the tile before, amid which the softmax is done, then the norm and the residual in the
  same kernel (`window_attention.cuh`). The warps wait for one another twice a turn, for the keys and for the values:
  with a single wait for both, the two that share the tensor cores stopped together. The queries and the keys are
  compared in 8 bits, each token with its own scale: twice as many products at a time as in FP16. The merge, which
  follows a sum of values, is in the weights that make them;
- q · Wk t is Wkᵀ q · t: the tokens themselves are the keys of both attentions, and the weights of the queries have Wkᵀ
  in them. Fourteen channels, far from zero in every picture, first lose a constant (`gmflow_attention_native.cpp`),
  which changes no softmax and leaves the 8 bits to the rest. The first attention of a block writes the queries of the
  second in the place of its own. What the two read is computed for a wave of regions, which takes five eighths of the
  L2, read, then replaced (`project.cuh`). The tokens change where they are;
- the MLP keeps 128 tokens in shared memory, fewer in its last pass if the image does not fill it, and brings them the
  weights by stages of 8 KB, the GELU of a slice between the products of the next one (`dense.cuh`, `stages.h`). It goes
  up the images, from what the last wave has left in the L2;
- the work of a launch is cut so that the SMs finish together (`shares.h`): a pass begun by one is finished by a later
  one, which adds up what the others left. The warps of a block take turns without stopping (`kernels/turns.cuh`).

`gmflow_windows_test.cpp` replays these orders on the host. An RTX 20 keeps the layers of `attention_net.cu` and
`mlp_net.cu`.

**GMFlow's backbone**, from the RTX 30 on, makes its 3 × 3 by the same resident Winograd, an image at a time
(`nets/gmflow/backbone_units.cu`). A layer normalizes and rectifies its input as it enters, and adds up what it writes
for the InstanceNorm that follows (`backbone_winograd.cuh`): the tensors go through the memory once, and those that do
not live together share their place in it (`backbone_net.cu`). The 7 × 7 (`backbone_stem.cuh`) and the layers of
stride 2 (`backbone_down.cuh`) go down strips, their weights in registers; the end of a residual block, which a 3 × 3
and a 1 × 1 of stride 2 alone read, is made with them in one launch and never goes to memory. The last 1 × 1 and the
3 × 3 that reads it, without an activation in between, are one 3 × 3. On an RTX 20 every layer is direct.

Its local matcher keeps in registers the tokens of four half rows, whose neighbours, nearly all the same, come once
through shared memory (`local_kernels.cu`): 1.80 → 0.23 ms at 1080p on an L4 (CUPTI). It weighs the displacements to
the neighbours, in f32. The graph weighs their positions, then subtracts the token's: in FP16, a position beyond 128 is
known to an eighth of a cell, half a pixel of the image that GMFlow reads. Vulkan runs the graph, with these sums in f32
(below).

**Its global matching and the propagation of its flow** (`nets/gmflow/resident_global.cu`), from the RTX 30 on, compare
each token with all those of an image as the transformer does: a warp keeps 32 queries and their sums, the keys come
through shared memory, the scores are products of 8-bit numbers and the softmax goes among them. A single exponent
reference serves every row. Rounding a key e adds q · e to its score, and the keys that count in a matching resemble the
query: k · e is taken off beforehand (`global_tokens.cuh`), which costs nothing in the loop and halves the error.

**Its convex upsampling** (`nets/gmflow/convex_mask.cuh`), from the RTX 30 on, goes from the hidden layer to the
enlarged flow without leaving the registers, sixteen cells per warp: what the flow gives to that layer, its ReLU, the
nine logits of a pixel, their softmax in f32. What the features give to it comes from the resident Winograd.

L4 (58 SMs, 900 MHz), two to five ABBA rounds: what the cards other than the RTX 4070 Ti ran at first (at 1440p, one
version later), then now. 95 % interval of 0.1 point at most, 0.2 on the fusion at 1920 × 800, 1.2 on the pair that
follows:

| Source | Pair (GMFlow, FeatureNet, MetricNet) | Pair that follows the one before | Splats and fusion, per created frame |
|---|---|---|---|
| 1280 × 720 | 43.97 → 20.38 ms | 17.69 ms | 45.21 → 14.10 ms |
| 1920 × 800 | 85.87 → 34.24 ms | 30.15 ms | 78.76 → 22.03 ms |
| 1920 × 1080 | 120.15 → 45.22 ms | 40.04 ms | 108.06 → 28.42 ms |
| 2560 × 1440 | 221.49 → 94.00 ms | 85.19 ms | 108.29 → 50.56 ms |

A pair that follows takes back the features of the image they share: the usual case in playback. At 1080p the networks
work on 1,088 lines, 1,152 at first: 6 % less for the pair, 5 % for the fusion. At 1,620 MHz, where the L4's memory
gives as many bytes per SM cycle as that of an RTX 4070 Ti, 1080p: pair 70.83 → 32.0 ms, 27.8 ms for one that follows,
splats and fusion 40.90 → 19.0 ms. A GeForce sums f32 at half the rate of that data-centre card: at that rate the pair
took 9 % longer, the fusion 6 %, when GMFlow's backbone still summed in f32.

Compute Sanitizer finds no error in them (L4). racecheck warns, as for SPAN's, about the steps of the Winograd that
write over what the same warp has just read. It does not follow an order made by atomics: GMFlow's transformer passes it
with a `bar.sync` added at the end of each wait (`Turns::wait()`, `Relay::wait()`), then of each count (`Turns::done()`,
`Relay::add()`).

### Paths reserved for the reference card

A choice of the native kernels serves every card: one measured on the RTX 4070 Ti alone used to run there alone,
and the other cards kept slower paths. Three choices of SPAN remain behind its name and its traits, sm 8.9 and 60
SMs (`tuned_card`, `src/gpu/nvidia/card_rules.h`), all of them only tried where the resident Winograd is not kept:
`span_vertical_winograd` (the vertical Winograd at 1080p, with `gate_cat` and halos in L1), `span_gate_cache` (the
64-channel gate cache outside it) and `span_direct_relu` (direct ReLU stores and compact second convolution of
b5f48, direct ReLU of Balanced in Standard precision). Not measured alone; deleted with their switches once the
resident Winograd is measured on that card, by 2027-02-28: `tools/bench/pr_bench.sh`, SPAN Balanced then
Performance, frames and the nsys range of SPAN.

Each call to `tuned_card` or `tuned_device` under `src/gpu/nvidia` names its line of `kTrialReservedPaths` in the
trial registry (a `reserved path: name` comment, checked by `tools/ci/check-trial-options.py`), which has a date.

### The final warp

One kernel per law and filter (`kernels/warp/warp.cu`) moves the two frames of a pair to the output's instant, at the
output's size.

- **The motion**, which RIFE and DistilDRBA write under CUDA with the four values of a point side by side, is read
  between its points by the texture units (`motion.cuh`): a fetch for the flow, one for the mask, instead of eight loads
  and their blends. Its rows hold a multiple of 16 points, which the padding of both networks gives. A texture is made
  once (`KeptTextures`, `kernels/texel.h`): the chain writes its motions into the same few tensors.
- **The frames** are read by aligned words of four halves: the weights of a Catmull-Rom row are shifted onto the two
  words that hold its points, 24 reads of 8 bytes per frame and pixel instead of 48 of 2 (`image.cuh`), and the 16
  points are summed in FP16, two at a time. That takes rows that start on 8 bytes, a width multiple of 4; the borders
  and the other widths read point by point.
- **The instants that keep the poses** are computed at the points of the motion, by a kernel of their own that blends
  the flows in FP32: where two motions nearly cancel, an instant magnifies the 8-bit weights of the texture units.
- The pair's global motion (`pan.cu`) serves all its warps.

L4 (58 SMs, 900 MHz, driver 580.82.07), the kernel alone, ABBA rounds, 95 % interval of 2 points at most, Catmull-Rom to
the RGBA16 ring; the kernels of version 0.13.1 → these:

| Output, motion | At the instant | From the middle | From the middle, global motion | Poses kept (their field: once per warp) |
|---|---|---|---|---|
| 3840 × 2160, 1080p | 2.17 → 0.91 ms (−58 %) | 2.52 → 0.93 ms (−63 %) | 2.84 → 0.99 ms (−65 %) | 2.58 + 0.47 → 0.98 + 0.24 ms (−60 %) |
| 2560 × 1440, 720p | 0.96 → 0.40 ms (−58 %) | 1.12 → 0.42 ms (−62 %) | 1.26 → 0.45 ms (−65 %) | 1.15 + 0.21 → 0.44 + 0.11 ms (−60 %) |
| 1920 × 1080, 1080p | 0.56 → 0.27 ms (−53 %) | 0.65 → 0.27 ms (−58 %) | 0.72 → 0.28 ms (−61 %) | 0.67 + 0.47 → 0.30 + 0.24 ms (−52 %) |

At 1,620 MHz, where the memory of the L4 gives an SM as many bytes per cycle as that of an RTX 4070 Ti, a 4K image takes
0.78 to 0.83 ms. That is what the memory takes to give the two frames and the motion and to receive the image: 182 MB at
235 GB/s, 0.78 ms (deduced). What is left to gain is in bytes: 0.72 ms to a 10-bit ring.

### Precision given up for speed

Where the native kernels sum in f16 rather than f32 to gain time, it is said here, with its measurement or "not
measured". SPAN alone has a second form, in f32 sums, at its Quality notch. The networks that interpolate had one too:
at 1080p an image created by RIFE took 18 to 22 % longer on an L4, 37 to 50 % at the f32 rate of a GeForce, to come 0 to
1 dB closer to the network in FP32, from 70 to 81 dB. Nobody sees it: each now has one form, f32 where the noise grows,
f16 elsewhere.

| Where | Sums | Loss | Gain | At the Quality notch |
|---|---|---|---|---|
| SPAN, resident Winograd, Balance notch, from the RTX 30 on (`nets/span/resident.cuh`) | f16 in the blocks, their input transform and transformed weights in f16; f32 in the other layers, or, where the trial at load finds it 4 % faster, f16 by tensor or by image, then f32 (`Acc::kRuns`), and to_pixel like the blocks, back into pixels in f32 | on three real 1080p pictures (L4), against ONNX Runtime in FP32: b8f64 75.2, 76.2 and 77.3 dB, b5f48 75.9, 77.3 and 78.1; with the second form 72.7, 72.1 and 74.0, then 73.4, 73.0 and 74.6, 2.5 to 4.3 dB less, and 62.0 dB against 67.2 on the worst square of 64 pixels; direct f32 sums 78.2, 81.3 and 78.7, then 78.6, 81.7 and 79.3; direct f16 sums 66.0, 67.4 and 65.9, then 67.3, 69.1 and 67.3 | above | the Quality notch: direct kernels, f32 |
| SPAN on an RTX 20, Balance notch (`nets/span/turing_block.cuh`) | f16 in the blocks, their input transform and transformed weights in f16; f32 in the other layers | on the same three pictures (T4), against ONNX Runtime in FP32: b8f64 74.8, 75.4 and 76.9 dB, b5f48 75.7, 76.6 and 78.1 | above | the Quality notch: direct kernels, f32 |
| SPAN, direct kernels, Balance notch, where the trial at load refuses the resident Winograd (`-fp16c2-` package) | f16 | on a real picture, judged on the CPU against ONNX Runtime in FP32: b8f64 62.83 dB, f32 76.93; b5f48 63.93, f32 77.15 | per frame, 1080p → 4K, RTX 4070 Ti (bench of #980, 3 ABAB rounds): b8f64 10.64 ms against 14.45, b5f48 5.03 against 6.00; the f16 path has come down to 8.3 ms since, the f32 one was not timed again | the Quality notch: f32 (`-fp32n2-`), then the f16 package if it is refused |
| ArtCNN (`nets/artcnn/stream.cuh`) | f16, transformed weights in f16 | on three real 1080p pictures (L4), against ONNX Runtime in FP32: 32 channels 75.0, 75.2 and 73.5 dB, 16 channels 75.2, 76.0 and 73.9; its layers one by one, before, 78.4, 81.7 and 78.4, then 75.5, 79.3 and 77.1. The worst square of 64 pixels: 68.2 dB, against 67.2. No pixel is further than 0.7 of a level of 255 | above | the same |
| SPAN, vertical Winograd at 1080p, measurement card (`nets/span/wino.cuh`) | f16, input transform and transformed weights in f16 | at least 50 dB against the direct f16 kernel on a synthetic target, checked at each load | timed against the direct kernel at each load (three ABBA rounds), kept only when at least 2 % faster (`nets/span/kernel_trial.h`), in the log | the Quality notch: direct kernel, f32 |
| TemporalFix (`nets/tfix`) | f16 | against the Vulkan reference, 1080p (L4): 53.6 to 58.2 dB at full size, 66.0 to 70.5 at half size | with dense layers in the place of the separable ones, f32 sums gave up to 8 dB more, for +17 % on the window at the rate of a GeForce (L4, docs/temporalfix.md) | the same |
| GMFSS, FeatureNet, MetricNet and GridNet from the RTX 30 on (`nets/gmfss/resident.cu`) | f16, input transform and transformed weights in f16; f32 in GridNet's end | against ONNX Runtime in FP32, six pairs of real 720p pictures, four of which move (L4): created frame 73.0 to 76.7 dB, against 76.5 to 80.2 with f32 sums; at most half a level of 255 between the two | above | the same |
| Residual layers of RIFE, DistilDRBA and GMFSS's IFNet from the RTX 20 on (`kernels/conv/residual.cuh`, `residual_direct.cuh`) | f16, input transform and transformed weights in f16, at 32 to 96 channels; one product in f16, then f32, at 128 and 192 | against ONNX Runtime in FP32, four scenes that move, made of real 1080p pictures (L4), created image: RIFE 4.25 69.5 to 79.6 dB, against 69.5 to 79.9 with f32 sums; 4.22 lite 74.5 to 79.7, against 74.6 to 80.0; DistilDRBA 77.4 to 81.1, against 77.5 to 81.5. The worst square of 64 pixels, on a pan of 41 pixels per image: 62.9, 63.3 and 64.2 dB, against 63.6, 63.2 and 69.4 | above; f32 sums at 32 to 96 channels, +17 % on a created image of RIFE 4.25 at 1080p, +14 % of 4.22 lite, +12 % of DistilDRBA (L4) | the same |
| The encoder of RIFE, DistilDRBA and TemporalFix (`kernels/conv/encoder.cuh`) | f16; f32 in its first layer, whose products cancel each other the most: colours are all positive | against the Vulkan reference, the worst image of the verdict at eight sizes, 640 × 360 to 2560 × 1440 (L4): RIFE 4.25 51.8 dB, against 51.7 with f32 sums everywhere; 4.22 lite 55.7, against 57.5; DistilDRBA 63.5, against 65.1 | above; an f16 first layer too would take 7 % off the encoder at the f32 rate of a GeForce (deduced), and leave 49.8 dB in 4K on RIFE 4.25, for a floor of 50: not kept | the same |
| RIFE's assembly of the blocks that read the image at full and half size (`nets/rife/glue.cuh`) | f16; f32 at the quarter and the eighth | against ONNX Runtime in FP32, the four scenes above (L4), created image: RIFE 4.25 69.5 to 80.7 dB, against 69.5 to 81.5 with f32 sums everywhere; 4.22 lite 74.6 to 80.5, against 74.7 to 81.1. The worst square of 64 pixels: 64.3 and 61.6 dB, against 66.0 and 66.9 | above; f32 sums here and in the residual layers, an instant at 1080p +22 % for 4.25, +18 % for 4.22 lite (L4), +50 and +37 % at the f32 rate of a GeForce. Here alone, +0.7 % for 4.25 at that rate, for 0.1 dB on average over six real 720p pairs: not kept | the same |
| Second convolutions of 16 and 32 inputs (`kernels/conv/down.cuh`), heads of RIFE's last two blocks (`nets/rife/head.cuh`) | f16; f32 for the layers of the blocks before | against ONNX Runtime in FP32, the four scenes above (L4), created image: RIFE 4.25 69.4 to 80.5 dB, against 69.5 to 80.7 with f32 sums everywhere; 4.22 lite 74.5 to 80.3, against 74.5 to 78.6. The worst square of 64 pixels: 64.9 and 64.0 dB, against 60.5 and 64.0 | above; f32 sums there, +2 % on an instant of 4.25 at 1080p at the f32 rate of a GeForce. f16 before them too would take 3 % off it, and leave 49.7 dB on the hardest image of the verdict at twelve sizes, against 51.8: not kept | the same |
| GMFlow from the RTX 30 on (`nets/gmflow`) | f16, input transform and transformed weights in f16, the MLP's second layer over 128 hidden channels at most, then f32; the queries and the keys of the attentions, the tokens of the global matching in 8 bits, each with its own scale; f32 in the softmaxes, the norms and the local matching | against ONNX Runtime in FP32, the whole pair, four pairs of real 720p pictures that move (L4): created frame 65.7 to 72.3 dB, the flow wrong by 0.007 to 0.018 pixel on average; 70.0 to 73.3 dB with f32 sums everywhere. Not kept, simulated on the same pairs: the MLP or the values of the attentions in 8 bits, three times that error in the flow | above; the former layers of the transformer in f32 sums, +47 % on the pair at 1080p (L4) | the same |
| GMFlow's transformer on an RTX 20, the quarter (`nets/gmflow/attention_net.cu`, `mlp_net.cu`) | f16 (QKV, attention, first MLP layers) | 69.6 dB against f32 sums (RTX 4070 Ti) | −10 % on the pair (RTX 4070 Ti) | the same |
| The final warp (`kernels/warp`) | f16 over the points of a Catmull-Rom read, whose rows were added in f32; the motion between its points by the texture units, whose weights have 8 bits | against the CPU reference, in the 16-bit ring, a drawn scene from 1080p to 4K (L4): 71.5 dB at the instant and 72.0 from the middle, against 75.4 and 75.3 before; 0.3 dB less with the poses kept | −16 to −23 % of the warp to 4K at 900 MHz, −6 to −14 % at 1,620 MHz (L4) | the same |

Decision (audit 5, G04), without a new measurement: SPAN's vertical Winograd is kept; it only runs on the
measurement card, where each load times it and checks it, and keeps it only for a gain of 2 % or more (audit 6,
H02).

Audit 6 (H03) had returned the eight residual layers of DistilDRBA's block 2 at 1920 × 1088 to f32 sums, as nothing
measured what f16 gained. Measured above, with every other residual layer, they are in f16 again.

## Vulkan

The ONNX graph is lowered to GLSL shaders (`src/lower`): direct convolutions, Winograd and cooperative matrices
in FP16. Kernel variants are chosen at load time and checked twice: each layer against the direct kernel, then
the whole network by the end-to-end gate.

A network's pipelines are created together (`PipelineCache::prepare`), on eight threads at most, the caller's included,
one processor left to the player; what a check compares is read as the tensors hold it (`tune/agreement.h`). First
opening at 1080p on an L4 with 12 processors: 4.2 s for SPAN b5f48 and 4.6 s for RIFE 4.25 with nothing cached, 2.8 and
2.3 s when the driver already holds the shaders.

A module that does not say how it rounds its float16 results leaves the choice to the driver. NVIDIA's (580.82)
rounds a float stored in float16 to the nearest value on Ada and toward zero on Turing (RTX 20, GTX 16), where
every tensor of every network then lost half a step on average. On a Tesla T4, against the exact network, GMFSS's
created image came out at 33.5 dB where an L4 gives 47.6, and the verdict at opening, whose reference is Vulkan,
refused GMFSS under CUDA there. Each module with float16 now asks for the nearest value when it is created
(`spirv_rounding.h`), on every card that offers it; the log then says "fp16 rounded to nearest". With it the T4
gives the L4's 47.6 dB, for 0.3 % more time at most.

INT8 is retired (audit 6, H04 then H17). The INT8 SPAN (SPAN's Performance level under Vulkan) lost 38.5 to
41.8 dB on average against FP16 and 36.1 dB on its worst frame for a speed gain never measured, and the RTX 4070
Ti plays SPAN under CUDA. Its models, the `--vk-int8-dot4` trial and the Performance notch went with it (a
`play.toml` that names it reads as Balance), then the Q/DQ import, the tile and dot4 kernels and the device
features they alone asked for: an INT8 ONNX is refused when it is read.

### How a layer picks its kernel

Nothing is measured at load time. A layer takes, in order:

1. its entry in the autotuner cache, when `kirari --debug --vk-autotune` has measured this card;
2. the preset table recorded on this very card (`tune/presets.h`, built by `tools/vk/presets_from_cache.py`
   from the caches in `tools/vk/presets/`): the RTX 4070 Ti (10de:2782) and the RX 6500 under RADV (1002:743f),
   matched by PCI vendor and device (`records_card`);
3. the deduced choice of the family (`tune/deduced.h`, deduced, not measured).

Another card of the family does not take these tables: a rank tuned on the 4070 Ti may be slower elsewhere. It
keeps the deduced choices, until `--vk-autotune` measures it.

Measuring every layer used to cost minutes per network and more than 20 GB of RAM at 1080p. The log says at
startup which table is in use. The hidden test `[.table_capture]` (`table_capture_test.cpp`) captures the table of
a card in one command, with each playback network built under the full autotuner. A GPU submission stays under
2 s, the amdgpu and Windows timeout before a device reset: the gate runs a network in slices
(`NetEngine::run_stepwise`), the autotuner bounds the passes per submission (`time_passes`), and nothing is
written to the cache after a device loss. At open, the backend removes artifacts of another format, or of this
card under another driver or lowering version (`purge_stale_artifacts`, `net/build.h`). The release guard
refuses a stable tag whose tables come from an older lowering version.

The deduced choice, in short:

- with cooperative matrices, the first matrix candidate; on a small grid that would launch fewer than 768
  subgroups, the setting that launches them, K split included (`matrix_fill_first`, `net/conv_matrix.h`);
- without them, tiled convolutions (`tiled`, `net_conv.glsl`, float sums) from 32 input channels, and the
  one-pixel direct kernel below one quad of output channels; Winograd in packed fp16 for 3 × 3 convolutions as
  in ncnn, then the packed two-pixel direct kernel;
- depthwise convolutions on float16 Nhwc16 take the `depthwise` variant (four channels per invocation,
  contiguous 8-byte reads);
- float-sum twins of every fp16-packed setting (`net/conv_float_twins.h`), so the strict gate and the unchecked
  mode always have a float candidate.

Off the cards of the tables, the deduced choice takes float16 sums on large grids too (`coopmat_acc16`, `cN_wino`),
from the RTX 4070 Ti's timings: there, float sums take SPAN from 19.4 to 38 ms by this same rule, and from 15.5 ms
(checked) to 41.9 ms in playback. Each such layer passes the layer check and the end-to-end gate, is announced as
reduced precision with "gain not measured", and "Quality · FP32" turns it off. Audit 6 (H05) had kept float sums
there on the premise that nothing measured the gain; that is undone. On another card the gain is still deduced:
`table_capture_test.cpp`, run on it, gives its own figure.

With "Check the kernels" off (`--no-kernel-check`), neither the layer check nor the gate runs. Under the strict
gate (interpolation, TemporalFix), only float-sum variants remain candidates, since nothing judges a precision loss
any more. SPAN keeps `coopmat_acc16`, its choice with the box ticked too: 19.4 ms, against 41.9 without it and 15.5
with the box ticked (RTX 4070 Ti, in playback, ABBA of five pairs).

### Fused networks

RIFE, DistilDRBA, TemporalFix, GMFSS (both full graphs, splats by our shaders) and ArtCNN follow the CUDA recipes
where they pay off:

- **RIFE**: the last block only computes flow and mask (`net/head_split.h`, `keep_output_channels`); blocks
  write Y laid out by DepthToSpace phase as the glue reads it (`output_by_phase`); the first convolution of the
  last block runs inside its glue (`rife_fused_glue_conv.comp`), so X is never written.
- **DistilDRBA**: block 2 keeps only the 20 channels its tail reads (`kDrbaFusedReadChannels`); with matrices,
  its head runs inside the glue (`drba_fused_glue_conv_matrix.comp`); fixed channels of a pair are kept from one
  instant to the next; the tail reads Z through shared memory.
- **TemporalFix**: fused by pieces (`nets/tfix/fused_engine.h`), with the cached encoder graph as fallback.
- **GMFSS**: what depends on no image (GMFlow's shifted window masks, its coordinate grids) is computed once, when
  the network is loaded, and kept in the arena (`lower::constant_prefix`, `net/engine.h`). At 1080p, the pair no
  longer writes 3.5 GiB and reads 3.3 GiB of them each time, for 209 MiB of video memory more; at 1280 × 768, it
  takes 70 MiB less. Counted on the graph, the time not measured on a card.
  GMFlow's two matchings weigh positions by a softmax, then subtract the token's own: these sums, and the 81 weights
  of the local one, are in f32 (`lower::promote_position_sums`), where the graph has them in FP16. Against ONNX Runtime
  in FP32, the worst of three images of a drawn scene (T4): 45.2 → 53.9 dB at 640 × 360, 53.5 → 61.9 at 1280 × 720,
  51.1 → 56.6 at 1920 × 1080. Same time (T4, 720p) and same video memory.
- **ArtCNN**: the color difference, its ×2 bilinear resize, the clips and the final add run in one pass
  (`fuse_luma_chroma`, `net_luma_chroma.comp`): 15 dispatches become 9.

Each fused kernel is checked against the interpreter on the original graph (lavapipe), and its compiled code is
audited off-card (below). FP8 is retired everywhere: an ONNX with FP8 Q/DQ is refused at load time.

### Lowering recipes

The recipes of the native CUDA path are applied by default on cooperative matrices (`take_lowering_recipes`),
with their own artifacts and autotuner cache key, as a variant that the layer check and the gate judge like any
other: 16-byte stores (`Target::store16`), weights by tiles (`Target::tile_weights`), both bit-identical, and
`cN_wino` first on NVIDIA Ada, the only family an ABBA measured, for each C → C 3 × 3 except at 64 channels
(`Target::wino_cn`), where it made SPAN b8f64 slower. `cN_wino` is not proposed under the strict gate for TemporalFix, whose end-to-end gate it failed.

### Paired float16 products

By default under RADV, tiled and direct convolutions on float16 inputs use paired float16 products with float
sums (`OpFDot2MixAcc32VALVE` from `VK_VALVE_shader_mixed_float_dot_product`, through `GL_EXT_spirv_intrinsics`),
with weights stored by channel pairs at load (`conv_weights_pairs`). ACO turns them into `v_dot2c_f32_f16`.
Measured on an RX 6500 (Mesa 26.2.8, ABBA): DistilDRBA 1080p −13 % alone, −22 % after TemporalFix, SPAN 1080p
−28 %, ArtCNN C4F32 −34 %, gate within 0.1 dB. Winograd keeps float sums. These shaders skip spirv-opt and
spirv-val (`KIRARI_SPIRV_UNCHECKED`); parity runs on lavapipe through the GLSL variant (`…_dot2g_f16`).
`KIRARI_AB_VK_F16_DOT2=0` turns them off, `1` forces the GLSL variant under the AMD proprietary driver (to be
measured on a Radeon 860M under Windows).

### Reduced precision, announced

A precision the backend gives up for speed is said on screen and in the log when a network loads
(`gpu::PrecisionNotice`, `src/app/play/ui/chain_notices.cpp`), with its loss against the float twin and its gain,
each written "not measured" when it is not. The screen keeps quiet only for a loss measured at 60 dB or more (the
log still says it). What is announced:

- float16 sums (`low_precision`, `tune/autotune.h`), as before;
- the float-sum forms of `cN_wino` (`c<C>_wino_f32`): their transformed weights and input transform round in
  float16 before the float sums. The strict gate keeps them (its 0.5 dB rule judges them end to end), but their
  loss is announced (`announced_precision`). A form with an input transform in float is still to be measured;
- the pieces of fused RIFE, DistilDRBA and TemporalFix, merged (`merge_notices`): layers added up, the worst loss,
  the smallest gain;
- ArtCNN, a float32 network in its file, computed in float16 (`demote_to_half`): neither its loss against
  float32 nor its gain is measured; in float32 there is neither float16 nor cooperative matrices (18.8 ms per 3 ×
  3 at 1080p on an RTX 4070 Ti). Kept (audit 5, G04): at that time per convolution, the float32 network cannot
  follow a 24 fps source, so float16 is the only form that plays.

The gain comes from the autotuner's timings when it measured this card, otherwise from the preset table: the
times the table recorded relative to each layer's fastest rank, on the table's card, said as "on the reference
card". A choice from the user's cache has no gain.

DistilDRBA's fused block 2 sums in float16 on a card with matrices only when the Precision list is not on "Quality ·
FP32" (0.02 dB against the float interpreter, window 0.998 → 0.930 ms, RTX 4070 Ti, 1080p); on it, it stays under the
strict gate like the rest. The fixed part of each DistilDRBA block head (`net/head_split.h`) is a float16 tensor added
to the rest: one more float16 rounding of the size of an activation's storage, not measured; keeping it in float needs a
float input to the fused engine, to measure on the card first.

### Diagnostics

- `--profile-dispatches`: time per dispatch in the log.
- `--vk-no-matrix`: runs without cooperative matrices, to compare with cards that lack them.
- `--vk-autotune`: measures every layer on this card, ignoring the tables. Vulkan engine only: under CUDA, the default
  on an RTX card, the log and the screen say that it has no effect.
- `KIRARI_AB_VK_PIPELINE_STATS=1`: each Vulkan pipeline logs its compiler statistics
  (`VK_KHR_pipeline_executable_properties`: registers, local and shared memory) with its specialization
  constants.
- Off-card machine code audit (`[.isa_audit]`, `[.isa_audit_candidates]`, `tools/vk/isa_audit.py`): the same
  statistics for every playback pipeline and every candidate of the large layers, compiled without a card by
  ACO (Mesa's amdgpu shim: RDNA 2 to 4) and brw (Intel shim: Xe-LP, Arc A, Xe2). These numbers rule out a
  register spill; they do not rank two choices.

Never tried on a real Intel card. Measured on an RTX 4070 Ti at 1080p, Vulkan is still behind the native CUDA
path (SPAN b8f64 15.4 ms against 8.3 ms before the resident Winograd, in playback, driver 620.85.02; RIFE 4.25
10.9 ms per pair against 3.8 ms).

## Scheduling

The whole chain runs on a single CUDA stream. GMFSS had four of them (`gpu/lanes.h`: measurement, upscaling, then
interpolation and, at the same rank, the pair, so that the next pair runs during the fusions of the current one), which
took 3.6 % less time per instant on an RTX 4070 Ti with the former kernels. Those of today take a whole SM per block and
fit the L2 cache, and two networks at once lose both. In the player, on an L4 (GMFSS ×2 and the small SPAN, to 4K HDR at
165 Hz, medians of three rounds), four streams then one, in images per second in motion: at 1080 lines, 29.1 and 30.1 at
900 MHz, 29.9 and 34.6 at 1,620 MHz; at 720 lines, 43.8 and 43.7, both in time. `--gmfss-lanes` (fallback) gives the
four streams back, on a card with 4.4 GiB free at opening, to measure them on a GeForce: it is deleted on 2027-01-31,
with `gpu/lanes.h`, unless they give more images there.

Under Vulkan, the backend adopts libplacebo's device and takes the second queue of its graphics family,
otherwise of its compute family (`placebo_open.cpp`). On NVIDIA, the second queue of the compute family costs
29 % (DistilDRBA) to 49 % (RIFE 4.25) more for the same work than the first, or than the second of the graphics
family (RTX 4070 Ti, driver 620.85.02, `[.queues_bench]`). libplacebo's compute passes (`async_compute`), which are
the grade's, stay on its graphics queue: on the compute family they slowed the networks next to them, and
playback with the grade went from about 35 to 104 fps once they moved (RTX 4070 Ti, ABBA). Compute families
remain in use for the engines when the graphics family has a single queue (AMD, Intel), where the effect is
still to be measured.

## SPAN reuse on held drawings

Always on, on both backends (`src/chain/run/upscale_reuse.h`): a frame whose input is identical to the anchor's,
the last frame really upscaled, takes over SPAN's output of the anchor instead of a new pass. The rule: no 16 × 16
block of the input deviates from the anchor's at all (`SpanReuse::kThreshold`, zero: under 1/256 of an 8-bit level,
the measurement's step), at most `kMaxInRow` (24) frames in a row, two without a measurement against the anchor. The
grade before the warp is done in place on that output: another grade setting ends the run, the light of the scene does
not (`same_settings`, `src/chain/run/source_grade.h`).
Each reused frame skips a SPAN pass (its times on an RTX 4070 Ti are above, under Vulkan and CUDA) without
changing the picture; the playback total is not measured. The Upscaling panel says so. In playback, a reused frame
already on screen is not even written. The exception is an AV1 source whose grain the display puts back
([`av1-grain.md`](av1-grain.md)): the frame is then copied to a slot from the kept output, still without a SPAN pass,
because grain left on a held drawing would freeze with it.

Decision (audit 6, H04): the former threshold, `kHeldThreshold` (0.70 level, the held drawings of interpolation),
gave up a precision never measured: a block's mean gap hides a slide on a sharp edge (0.025 pixel makes 0.85
level). The moving tiles (`upscale_tiles.h`), which recomputed only the tiles past that threshold, are off in
playback: their bound adds 1/256 of a level per pair for the measurement's truncation, so it cannot prove a tile
identical and at threshold zero would never take one over. They run only under `--span-tiles-check`. To bring a
looser threshold back, measure on the RTX 4070 Ti with a held clip of `tools/bench/clips.toml`: the replay bench
`tools/bench/quality/tiles_replay` (dB against a full computation at 0.70 level), `--span-tiles-check --debug` for
the worst block of the frames by tiles, then nsys in ABBA on playback, SPAN alone and SPAN + RIFE, threshold 0
against 0.70.

## Trials

Every trial has one line in the registry `src/app/play/player/trial_options.h` with its decision date;
`tools/ci/check-trial-options.py` fails once the date has passed, or when the line's document does not name it. A
**Candidate** is off unless set; a **Fallback** keeps the fast path on by default and `=0` gives the former path back,
to compare or fall back.

- **SPAN** (Fallback, on by default: `KIRARI_AB_SPAN_GATE_CAT`, `KIRARI_AB_SPAN_L1_INPUT`,
  `KIRARI_AB_SPAN_SHARP1_WINOGRAD`, the menu fallback `experimental.sharp1_winograd`, bit
  `kDisableSharp1Winograd`; Candidate, off by default: `KIRARI_AB_SPAN_DIRECT_GATE_CAT`): they change the vertical and
  direct kernels, so nothing on a card that keeps the resident Winograd. The vertical kernels and all these
  switches are deleted once the resident Winograd is measured faster on the RTX 4070 Ti
  (`tools/bench/pr_bench.sh`, SPAN Balanced then Performance), without another trial of their own.
- **CUDA reductions** (Candidate, until 2027-01-31): `KIRARI_AB_ORDERED_REDUCTIONS=1` sums `pair_diff` and
  `frame_stats` in two fixed-order passes (`io/ordered_sum.cuh`), for bit-reproducible playback, decided on an
  ABBA of its cost and two playbacks of the same clip bit-identical with it. GMFSS is the exception: its splats
  sum by FP32 atomics in a free order, under CUDA (and the order of the indexed slots follows the race of the
  atomics) as under Vulkan, so two runs of the same frame can differ in their last bits even with the trial.
- **Vulkan**:
  - `--vk-coopmat-m8` (bit `kTrialVkCoopmatM8`): the `coopmat_m8` variant (8 × 16 × 16 tiles of Intel Xe2 XMX
    under ANV, `net/conv_m8.h`), no longer proposed by default since it never ran on a B580 or a Lunar Lake;
  - `--vk-weights-columns` (bit `kTrialVkWeightsColumns`): on RDNA 3 and 4, coopmat and `cN_wino` weights stored
    by columns in each 16 × 16 tile (`matrix_weights_columns`), bit-identical, to be judged by 2027-01-31 on an
    ABBA on a Radeon 860M (`tools/bench/bench.sh --b="--debug --vk-weights-columns"`, SPAN); deleted at its date
    without that card;
  - `KIRARI_AB_VK_F16P_FLUSH=16|32|64` (Candidate): the packed fp16 direct kernel flushes its sums to float every N
    channels instead of 8, to be judged by 2027-01-31 on an ABBA and the strict gate on an RX 6500 XT; deleted at
    its date without that card;
  - `KIRARI_AB_VK_ATOMIC_FLOAT=1` (Candidate): the GMFSS splat adds with the native atomic float addition
    (`VK_EXT_shader_atomic_float`, enabled where the driver offers it) instead of a compare-exchange loop
    (about 500 M atomics per interpolated frame at 1080p). The order of the additions is free in both. To be
    judged on the reference card under Vulkan: `--profile-dispatches` on a 1080p GMFSS clip, time of
    `gmfss_splat` with and without it;
  - `KIRARI_AB_VK_F16_DOT2` (Fallback): see "Paired float16 products";
  - the tools `--vk-no-matrix` (bit `kTrialVkNoMatrix`) and `--vk-autotune` (bit `kTrialVkAutotune`): see
    "Diagnostics".
- **Auto**: `kLightSpanInAuto` (compile-time gate, off) puts ArtCNN in the Economy and Light tiers once the
  small-card bench (`tools/bench/light_bench.sh`) shows a better image than Economy without upscaling, at the
  same cost.

`--span-tiles-check` is a diagnostic tool. Band sweeps (wave tails) are done on the bench:
`kirari_span_fp8_run --fp16 --winograd-resident --bench 200 --band N`.

## Delivery

The CUDA module ships in the Linux and Windows archives (`package-linux.sh`, `package-windows.ps1`), next to
`kirari_backend_vulkan`, and is rebuilt for every release: cudart linked statically (redistributable under the
CUDA EULA, attachment A), the driver's `libcuda`/`nvcuda.dll`, no NVIDIA file. `check-production-package.py`
and `windows/pe-imports.ps1` check it (no NVIDIA import other than `nvcuda.dll`, every other import found in
the system or the package, as for `kirari_backend_vulkan`). Build kit:
`tools/deps/linux-cuda.sh`, `tools/deps/windows-cuda.ps1`. NVIDIA driver 580.65 (Linux) or 580.88 (Windows) or
later, the minimum for CUDA 13.

## Retired

- **TensorRT**: engines built at first launch, downloaded `trt-*` packages, the native/TensorRT split per piece,
  TensorRT INT8 and FP8 SPAN. Past measurements under TensorRT remain measurements.
- **MIGraphX, OpenVINO, Windows ML** (0.10.0): no measurement showed them ahead of Vulkan. An old `settings.toml`
  that chose one moves to Vulkan silently. Bring one back only after a measurement against Vulkan on the target
  card.
