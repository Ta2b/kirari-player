# The CUDA kernels

How `src/gpu/nvidia` computes the networks on an NVIDIA RTX, from the RTX 20 to the RTX 50: the shape of each kernel,
why it has it, what it takes and what was tried and dropped. Which engine plays, and how its kernels are checked when a
video opens: [`engines.md`](engines.md). Convolutions share `kernels/conv`; the files of a network are in
`nets/<network>`.

## What each network takes

One call, alone on the card, in milliseconds (driver 580.82.07, median of three rounds). *L4*: the chip of an RTX 4070
Ti (AD104, 58 SMs), at 900 MHz, then asked for 1,620 MHz, which its 72 W do not hold through the longest networks: its
memory then gives as many bytes per cycle of an SM as that of the RTX 4070 Ti, which should take 0.66 to 0.70 times that
column (deduced from its clock, not measured). *T4*: the generation of the RTX 20 (TU104, 40 SMs), at 900 MHz or at the
clock that its 70 W allow. *Before*: the kernels that the cards other than the RTX 4070 Ti ran until version 0.13.1.

| 1920 × 1080 unless said, ms | L4, 900 MHz, before | L4, 900 MHz | 1280 × 720 | 2560 × 1440 | L4, 1,620 MHz | T4, before | T4 | T4, 1280 × 720 |
|---|---|---|---|---|---|---|---|---|
| SPAN b8f64, an image | 31.0 | 14.14 | 6.33 | 25.5 | 8.80 | 92.1 | 24.7 | 10.45 |
| SPAN b5f48, an image | 13.6 | 6.87 | 3.09 | 12.01 | 4.30 | 40.0 | 10.67 | 4.80 |
| ArtCNN, 32 channels, an image | 7.84 | 1.88 | 0.90 | 3.25 | 1.13 | 15.4 | 5.31 | 2.47 |
| ArtCNN, 16 channels, an image | 4.32 | 0.72 | 0.34 | 1.20 | 0.45 | 6.25 | 1.86 | 0.85 |
| TemporalFix, a window at full size | 17.4 | 4.34 | 1.99 | 7.91 | 2.81 | 37.4 | 9.17 | 4.62 |
| at half size | 4.82 | 1.24 | 0.68 | 2.09 | 0.76 | 9.90 | 2.73 | 1.35 |
| RIFE 4.25, first image of a pair | 8.15 | 3.11 | 1.71 | 5.59 | 2.13 | 14.0 | 6.14 | 3.34 |
| one more image | 7.08 | 2.75 | 1.48 | 4.96 | 1.85 | 12.2 | 5.53 | 2.95 |
| RIFE 4.22 lite, first image of a pair | 7.78 | 3.20 | 1.64 | 5.74 | 2.18 | 13.7 | 6.43 | 3.23 |
| one more image | 6.72 | 2.86 | 1.41 | 5.10 | 1.92 | 12.1 | 5.76 | 2.85 |
| DistilDRBA, next trio |  | 1.23 | 0.77 | 1.92 | 0.76 |  | 1.99 | 1.28 |
| one more image | 3.18 | 0.96 | 0.61 | 1.50 | 0.59 | 2.67 | 1.62 | 1.05 |
| GMFSS, first pair | 120 | 45.2 | 20.3 | 93.5 | 32.8 | 277 | 102.7 | 45.6 |
| a pair that follows |  | 40.1 | 17.57 | 84.7 | 28.7 |  | 86.5 | 37.9 |
| a created image | 108 | 27.0 | 13.38 | 48.1 | 19.04 | 147 | 45.5 | 21.7 |

*First pair*, or *first image of a pair*: with the encoding of an image that the pair before did not leave. *Next trio*,
*a pair that follows*: what playback asks for at ×2. Each image of the source then takes, with GMFSS, a pair that
follows and a created image.

## SPAN's resident Winograd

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

At the other sizes, resident then direct, one run each: b8f64 1.85 and 3.70 ms at 480p, 4.03 and 8.03 at 720p, 6.30 and
12.7 at 900p, 16.1 and 32.9 at 1440p; b5f48 0.93 and 1.75, 1.96 and 3.77, 3.13 and 5.87, 7.92 and 14.8. Measured since,
in the module, five ABBA rounds: the rows thrown away, and waves that take the whole L2 instead of 0.8 of it, save 3.1 ±
0.5 % on b8f64 and 1.7 ± 0.3 % on b5f48 at 1080p (4.4 and 1.5 % at 900 MHz), 2.5 % and nothing at 720p (1.3 and 3.7 %).
Larger waves alone lose 4 to 5 % at this clock. The shorter waits between the warps, measured after that, save 4.3 % on
b8f64 and 4.9 % on b5f48 at 900 MHz (body of the network at 1080p, 14.38 → 13.77 ms and 6.65 → 6.33 ms, five ABBA
rounds), 4.2 to 5.0 % at 720p and 1440p (one round); 1.8 ± 1.5 % and 3.2 ± 0.6 % at 1,620 MHz, with rests too short to
keep the card off its power limit. Dropped: all the blocks in one launch, by teams of SMs that follow each other down
the image (5.7 % faster at 900 MHz, 17 to 24 % slower at 1,620), and named barriers between the warps instead of one for
all (10 to 22 % slower). The second form was measured at the f32 rate of a GeForce imitated on the L4, every f32 product
issued twice, not on a GeForce: at 900 MHz and 1080p, to the ring, b8f64 takes 14.35 ms instead of 15.43 and b5f48 6.87
instead of 7.64 (−7.0 and −10.1 %), to_pixel by the Winograd for 1.4 and 3.2 % of it (five ABBA rounds); 6 to 11 % less
at 480p, 720p and 1440p. Where f32 goes at the full rate it gains 1 to 4 %, and the f32 sums stay. Dropped: this
to_pixel in the waves of the body, on a ring of its input. It gains nothing at 900 MHz, 2.3 ± 0.7 % on b5f48 alone at
1,620 MHz, and the whole network would then wait for the slot of the display, not its last layer alone. Left to measure
on an RTX 4070 Ti, 30 and 50: `kirari_span_fp8_run MODEL 1080 1920 IN OUT --fp16 --winograd-resident --bench 300`
against `--winograd-resident-runs`, `--winograd-unrolled` and `--no-winograd`, then `tools/bench/pr_bench.sh`.

Compute Sanitizer finds no error in it (L4: memcheck, synccheck, racecheck). racecheck warns about the steps of a
warp that write over what they have just read, the transform of the inputs and the products: each store depends on
every read of the warp, so the lanes need no `__syncwarp()` between them.

## SPAN on an RTX 20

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
  (`kernels/conv/strips.h`), so that the border that they share is still there, 11 % fewer bytes read at 1080p; and every
  other layer goes back up, so that it starts on what the one before wrote last, 2.3 % less time on the whole network.

The direct kernels took about four times as long: 92.1 ms at 1080p with 64 channels and 40.0 with 48, on a T4 at 900
MHz.

A T4 is held at 70 W, which SPAN reaches: its clock then falls to about 735 MHz, whatever is asked for. A desktop RTX 20
has 160 W or more; its speed is still to be measured. The f32 sums of the direct kernels take three times as long as
these (T4). Compute Sanitizer finds no error (T4: memcheck, synccheck, racecheck).

## ArtCNN in one launch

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
  two. With 16 channels, a wide layer gives these back in two parts, the points that its first products have read before
  those of the last ones.
- An RTX 20 waits for its instructions too: the code of all the tasks is larger than the caches near its warps. With 16
  channels, the rows of a stage take turns in the same instructions wherever the luma and the image are handled
  (`kBrief`), 7 % fewer in all.

The columns that the blocks keep are worth 5.2, 7.9 and 8.8 % of the time of an L4 with 32 channels, at 720p, 1080p and
1440p (900 MHz, four passes each: 0.952 → 0.902, 2.038 → 1.877 and 3.549 → 3.237 ms). The kernel of the others has
nothing of this (`keeps_columns`, `stream.h`):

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

Compute Sanitizer finds no error in it (L4 and T4: memcheck, synccheck, racecheck). racecheck does not follow an order
made by atomics: it judges the kernel with a barrier in the waits of its counts.

## What the L2 keeps

A result written in the L2 goes to the memory sooner or later, even if nobody reads it again. An L4 (48 MB,
measured with Nsight Compute) spares this only to a buffer rewritten again and again in less than half of its L2:
nothing goes out up to 20 MB, 12 MB per pass at 28, all of it from 40 on. Lines that are only read may take the
rest.

`discard.global.L2` (PTX, RTX 30 and later) throws a line of 128 bytes away; what it holds is then undefined until
something is written there. Two buffers of 16 MB made from each other in turn send out 17.5 MB per pass, 9.7 if
each launch first throws away what the one before has finished with (`kernels/discard.h`), 0.4 if each thread
throws away the lines that it has just read. It costs about 0.4 µs per MB at 900 MHz. Never thrown away: a line that
another launch still reads, or another tile of the same launch.

SPAN's waves and TemporalFix's windows are cut after this rule (`nets/tfix/bands.h`): the launch that follows throws
away what nobody reads any more, since a launch of its own for that costs 8 µs. A full-size window at 1080p on an L4
took 314 MB from the memory and sent 286 back; it now takes 251 and sends 82.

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
longer: 1 to 2 % of DistilDRBA and of SPAN. ptxas puts that code back at the head wherever the source, or the PTX, has
it.

## The encoder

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

Against the common engine at 1080p, a pair of RIFE 4.25 went from 3.69 to 3.23 ms on an L4 at 900 MHz and from 8.00 to
6.71 on a T4; the encoding of a frame of TemporalFix at full size, from 0.69 to 0.30 and from 1.55 to 0.65.

DistilDRBA works on an image reduced by four: half of what its encoder takes is the reading of the full one, and a block
has few rows to give after the first ones, which only fill its shared memory. At 720p this costs more than the rest
saves: 1.6 % of a trio, 0.3 % of one that follows another, which has a single image to encode.

## RIFE's assembly

Each block of RIFE reads up to 28 channels at the size of the image: the two images and their encodings warped by the
flow so far, the mask, the features and the flow of the blocks before. The former kernels wrote that input, enlarged
those tensors to full size, or read the images point by point: a third of an instant. The assembly
(`nets/rife/glue.cuh`) does the input of a block and its first convolution in one launch, and never writes the input:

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
faster alone, and the frame 0.5 to 1.1 % slower once SPAN runs between two pairs, at the ratio of compute to memory of
an RTX 4070 Ti: not kept.

The launches wait for this memory alone: on an L4 they take as long at 1,620 MHz as at 900. So the last three blocks go
over the images by quarters, back and forth (`rife::Walk`): from the right, from the left, from the right. Each starts
with what the one before read last, which a large L2 still holds, and the result has the same bits. A quarter costs each
SM the start of a strip, in all 2 % of the instant at 720p, where the L2 holds the images anyway: the blocks do so only
above four fifths of an L2 of 16 MB or more (`gains_back_and_forth`, `kernels/discard.h`), that is at 1080p on an RTX
4070 Ti, at 1440p on an RTX 4090. An L4 takes 3 to 4 % less for it at 1080p and 5 % at 1440p, at 1,620 MHz; 1 and 3 % at
900. From the same side every time, quarters are slower than none.

Beside two images of SPAN the launches of a pair of 4.25 gain as much, 2.48 → 2.42 ms (1080p, 1,620 MHz, CUPTI). Tried
on top of it and not kept: the first block, which has no flow, on images that the encoder's texels are reduced to
beforehand (0.2 % of a pair at best); the images in the memory that the card compresses by itself (0.5 to 1 % on real
frames).

The assembly took 20 to 25 % off an instant at 720p and at 1080p, on an L4 as on a T4.

## Residual layers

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
  their rounding noise the most: in GMFSS's IFNet at 1080p, −59 dB of it in the layers of the first block alone leave 37
  dB over the created image. The tensor cores add in f16 the products of one tap for 32 or 48 inputs; everything after
  that is in f32, with the weights of the model, and what a pixel loses when it is rounded goes to the next layer beside
  it. The noise is 1 to 4 dB under that of the former f32 layers. Winograd on the rows only, 20 % faster at 192 channels
  and 13 % at 128, had 6 to 9 dB more: not kept.

Most of the warps only multiply, four bring the image in and take the sums away. They wait for each other through counts
in shared memory (`kernels/count.cuh`), one of each kind per buffer; a barrier would hold the tensor cores until the
last warp comes. The tensors have a frame of zeros around the image: nothing is tested when they are read.

The former layers summed in f32. These took 16 to 45 % off an instant of RIFE or of DistilDRBA on an L4 and on a T4, and
36 % at the f32 rate of a GeForce (the same L4, every f32 product issued twice).

The image must not depend on which warp comes first. Eight layers of each shape at up to six sizes, replayed 300 times
at 2,040, 900 and 300 MHz on the L4, give the same bits. Compute Sanitizer's memcheck and synccheck find no error on
either card; racecheck does not follow an order made by atomics, and passes on the L4 with a barrier added to each wait
(`Count::wait()`) and before the writes that take the place of what the same warp has read.

## Counts on an RTX 20

The warps of most kernels wait for each other through these counts, to which each of the 32 lanes of a warp would add
one. Later cards add for a whole warp with one instruction, 2.1 cycles of the SM (counted on an L4). An RTX 20 adds for
one lane after the other: 32 cycles, during which the loads of the other warps take twice as long (T4). A single lane
takes 2.1 there: it counts for its warp, once the others have come and a fence is passed. That took 14 to 20 % off
ArtCNN on a T4, 9 to 12 % off RIFE, 8 to 12 % off DistilDRBA and 7 to 8 % off TemporalFix. SPAN and the encoder do not
count this way: their warps meet at barriers.

A warp that waits looks at the count again and again, and each look takes a turn of the scheduler and one of the shared
memory. On an RTX 20, a pause of 20 ns between two looks leaves these to the warps that have something to do: ArtCNN
with 16 channels takes 3 to 4 % less (80 ns give the same). Its three wide layers, which all the others wait for, look
without a pause: 3 % less again at 900 MHz, and more at the clock of a GeForce, where 20 ns are more cycles. The other
networks would come late: the pause costs them 0.5 to 2 % on a T4, and 0.3 to 7 % on an L4, ArtCNN with 16 channels
included.

## Second convolutions and heads

Around its residual layers, a block has a 3 × 3 of stride 2, which doubles the channels of an image half as wide and
half as high, then a transposed 4 × 4 whose 52 outputs are the flow, the mask and the features of four points. The
common engine took three to nine times the time of their products there: many weights for few pixels. They have kernels
that keep these weights in the registers of a block per SM:

- the second convolutions (`kernels/conv/down.cuh`) of RIFE, DistilDRBA, TemporalFix and GMFSS's IFNet: the nine
  products. A warp makes 8 to 32 outputs whole. The teams of a block take the rows of a strip in turn, and each brings
  in its next one during the products of the one it is at;
- the heads of RIFE's fine blocks (`nets/rife/head.cuh`), by Winograd: the outputs of a same parity are a 2 × 2
  convolution of the pixels, and F(2, 2) both ways makes nine products of the sixteen. The outputs are not written: four
  warps out of sixteen turn them into what the blocks after this one read (`tables.h`) or, after the last block, into
  the motion of the image, with the flows of all the blocks. `nets/rife/image.cu` makes the image from it where the
  network's own is asked for;
- the heads of its coarse blocks (`nets/rife/head_direct.cuh`): the sixteen products. Winograd would round more, where
  the network amplifies it.

They took 10 to 15 % off an instant of RIFE on an L4 and on a T4, and 4 to 5 % off that of DistilDRBA, which has the
second convolutions alone.

## DistilDRBA

`DrbaFusedEngine` (`nets/drba`) shares with RIFE's engine the encoder, the residual chains, the second convolutions, the
heads and their tables. What is its own:

- the assembly (`nets/drba/glue.cuh`): the 58 inputs of the first block, the 109 of the next two and their first
  convolution. 57 of the 109 are fixed: the three reduced images and their encodings. Their share of the sums is
  computed once per trio and kept; an instant only adds that of the images warped by the flow so far, of the mask, the
  features and the flow. The sums go to f32 after each row of taps: 61 to 65 dB against the double-precision definition,
  where f16 everywhere gives 59 to 61;
- the end (`nets/drba/end.cu`): the last block's flow and mask, enlarged to the image by blocks of one warp. An RTX 20
  writes the fewer rows in flight 7 % faster (161 to 149 µs at 1080p), an RTX 40 1 % (46.4 to 45.9 µs);
- three images per call, of which playback brings one: at ×2 every trio starts one image after the one before. The
  engine keeps the encodings of the others (`gpu/image_ring.h`), when the player says that a call follows
  (`Engine::next_pair_follows`) or only changes the instant (`next_times_only`).

The former engine took twice as long, except at 1920 × 1088, the one size it had kernels of its own for.

## GMFSS's networks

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

An RTX 20 has the shared memory for neither of the two Winograd: there, F(4, 3) and F(5, 2) across only, half and three
fifths of the products (`across_layer.cuh`), built as SPAN's blocks on this card. Twelve warps keep the weights in their
registers, two bring the pixels to their points, two take the sums back. The bytes of a line of shared memory are
swizzled: a warp that writes eight lines on the same bank takes 32 cycles instead of 5 (T4). The layers go over the
whole image one after the other; the strips and GridNet's end are those of the other cards.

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

**GMFlow's transformer**, 833 of the pair's 1,042 GMAC at 1080p, has kernels of its own, one block of eight warps
per SM (`nets/gmflow/resident_transformer.cu`):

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

`gmflow_windows_test.cpp` replays these orders on the host.

An RTX 20 runs the same kernels, with less shared memory and no copy in the background: a thread asks for its bytes into
registers and writes them to shared memory a few products later (`ptx::Copy16`). Its products take 8 inputs in FP16 and
16 in 8 bits. The tokens of the MLP stay in registers and its weights come by a ring of seven stages, read in halves:
reading eight inputs from shared memory takes as long as their product. The weights of the next queries come from the
card's memory. On a T4 at 900 MHz, at 1080p, the six blocks take 10.1 ms at the eighth and 51.7 at the quarter.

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

**NeuFlow v2** (`nets/neuflow`) takes GMFlow's place where the pair's graph holds it: the engine knows it by the names
of its weights (`onnx/neuflow_native.h`). One pass gives the motion both ways. It compares the images at a sixteenth,
refines the flow once there, then eight times at an eighth:

- its encoders read a square of pixels at a time by strided convolutions of 4 × 4 to 16 × 16: these are 3 × 3 or 1 × 1
  over cells of pixels (`onnx/neuflow.h`), like the others, and take the kernels of FeatureNet;
- a refinement does the same for both directions. From the RTX 30 on, they are one image above the other in the resident
  Winograd, each with its zeros around it (`Conv::split`), and its 96 channels are two blocks of 48 rather than 128;
- the 81 correlations around where the flow leads are made from the features of both images at each iteration
  (`look_up.cu`): the graph writes those of every pixel with every other, 266 MB at 1080p in f16;
- its cross attention keeps the queries in registers, in blocks of eight warps where those of four would take a second
  round of the SMs (`attend.cu`).

At 1080p on an L4 at 900 MHz, a pair that follows takes GMFSS 16.4 ms instead of 39.9 with GMFlow, a first pair 20.4
instead of 45.0; on a T4, 33.0 instead of 86.5 and 40.8 instead of 102.7. Against ONNX Runtime in FP32, four pairs of
real 720p pictures at two instants: 65.0 to 72.1 dB. Beyond 2560 × 1080, on the scene of the verdict, the network
itself, in FP32, finds motions wrong by over a hundred pixels.

A pair that follows takes back the features of the image they share: the usual case in playback. A GeForce sums f32 at
half the rate of a data-centre card: at that rate the pair took 9 % longer on an L4, the fusion 6 %, when GMFlow's
backbone still summed in f32.

Compute Sanitizer finds no error in them (L4). racecheck warns, as for SPAN's, about the steps of the Winograd that
write over what the same warp has just read. It does not follow an order made by atomics: GMFlow's transformer passes it
with a `bar.sync` added at the end of each wait (`Turns::wait()`, `Relay::wait()`), then of each count (`Turns::done()`,
`Relay::add()`).

## The final warp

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

L4 (58 SMs, 900 MHz, driver 580.82.07), the kernel alone, Catmull-Rom to the RGBA16 ring, two fifths of the time of
the kernels of version 0.13.1:

| Output, motion | At the instant | From the middle | From the middle, global motion | Poses kept (their field: once per warp) |
|---|---|---|---|---|
| 3840 × 2160, 1080p | 0.91 ms | 0.93 ms | 0.99 ms | 0.98 + 0.24 ms |
| 2560 × 1440, 720p | 0.40 ms | 0.42 ms | 0.45 ms | 0.44 + 0.11 ms |
| 1920 × 1080, 1080p | 0.27 ms | 0.27 ms | 0.28 ms | 0.30 + 0.24 ms |
| T4, 3840 × 2160, 1080p | 2.30 ms | 2.03 ms | 2.09 ms | 2.13 + 0.39 ms |

At 1,620 MHz, where the memory of the L4 gives an SM as many bytes per cycle as that of an RTX 4070 Ti, a 4K image takes
0.78 to 0.83 ms. That is what the memory takes to give the two frames and the motion and to receive the image: 182 MB at
235 GB/s, 0.78 ms (deduced). What is left to gain is in bytes: 0.72 ms to a 10-bit ring.

## Precision given up for speed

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
| GMFlow's transformer on an RTX 20 (`nets/gmflow/dense.cuh`) | as above, but f16 for all the sums of the MLP's second layer | against the Vulkan reference, 1080p (T4): created frame 56.6 to 60.2 dB | not measured: the registers do not hold these sums in f32 | the same |
| GMFSS, FeatureNet, MetricNet and GridNet on an RTX 20 (`kernels/conv/across_layer.cuh`, `strip.cuh`) | f16, input transform and transformed weights in f16; f32 in GridNet's end | against the Vulkan reference, a drawn scene, the worst of its three images (T4): 48.5 dB at 640 × 360, 56.4 at 1080p, 54.1 at 1440p, those of the f32 sums before to 0.2 dB | above | the same |
| The final warp (`kernels/warp`) | f16 over the points of a Catmull-Rom read, whose rows were added in f32; the motion between its points by the texture units, whose weights have 8 bits | against the CPU reference, in the 16-bit ring, a drawn scene from 1080p to 4K (L4): 71.5 dB at the instant and 72.0 from the middle, against 75.4 and 75.3 before; 0.3 dB less with the poses kept | −16 to −23 % of the warp to 4K at 900 MHz, −6 to −14 % at 1,620 MHz (L4) | the same |

Decision (audit 5, G04), without a new measurement: SPAN's vertical Winograd is kept; it only runs on the
measurement card, where each load times it and checks it, and keeps it only for a gain of 2 % or more (audit 6,
H02).

Audit 6 (H03) had returned the eight residual layers of DistilDRBA's block 2 at 1920 × 1088 to f32 sums, as nothing
measured what f16 gained. Measured above, with every other residual layer, they are in f16 again.
