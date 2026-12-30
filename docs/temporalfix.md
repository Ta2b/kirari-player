# Temporal stabilization (TemporalFix)

Video > Upscaling > Stability (`[upscaling] stabilization`: `off`, `light`, `normal`, `strong`; "Stabilization size" in
the same box, `stabilization_full_size`, half size by default). Off by default. Fused under CUDA and under Vulkan.

TemporalFix (pifroggi, [vs_temporalfix](https://github.com/pifroggi/vs_temporalfix), Apache 2.0) removes the flicker
from one frame to the next (grain, compression noise, lines that move for no reason): the network reads seven frames,
three before and three after, aligns the neighbors with a flow and outputs the stabilized middle frame. Strengths: s1
(light), s2 (normal), s3 (strong).

Strong costs some sharpness, in places. On four 1080p drawings (models alone, ONNX Runtime), Sharp1 Balanced after s3 at
full size leaves 5 to 52 % of the outlines over 5 % softer than V3.1 Balanced without stabilization; after s2, 0 to
11 %; without stabilization, none. A tester saw it on an RTX 3080.

## In the chain

Before everything else, at the working size: SPAN, interpolation and the grade read the stabilized frame. At half
size, the network runs on the seven frames averaged 2 × 2, and only its correction is upscaled and added to the
full-size frame. At the edges of an epoch (opening, seek, end), the window is mirrored like vs_temporalfix's
`gen_shifts`. Held drawings wait for the next hold instead of a pass.

## Fused

The model is cut into five convolution pieces (`src/onnx/tfix_split.*`): the encoder, run once per ingested frame,
then per window the three flow blocks and the confidence head, for the six frames around the middle one. Resize, doubled
flow, warped pyramids, Concat, confidence and final blend are ours.

### Under CUDA

The whole window is a CUDA graph (`src/gpu/nvidia/nets/tfix`):

- **what is kept of a frame** (`frame.h`): the network's image and its reductions by 2 and 4, in texels of four bytes
  that the texture units sample, zeros outside: three colours on ten bits, or two features in halves; the reduction by
  8 by points of sixteen bytes. Five planes of halves at the size of the frame, two at half size;
- **the encoder**, two launches per frame. The first is the kernel that RIFE and DistilDRBA share (`encoder.h`,
  [`cuda-kernels.md`](cuda-kernels.md), "The encoder"): the image in texels, at half size the mean of the frame's pixels
  by fours, and the four convolutions. The second makes the three reduced sizes (`frame.cu`): a blur, then a resize,
  which weigh six pixels in a row and in a column. For the largest, a block sums along the rows first, in whole numbers,
  and keeps these sums in shared memory for the columns; the texture units do the two others, on SMs that take turns
  with it;
- **the blocks** (`blocks.h`), each for the six frames of a window, by turns of as many as the L2 cache holds the
  results of (`bands.h`): at full size on an RTX 4070 Ti, two at 1080p for block 2, one at 1440p, where block 1 goes by
  three; six elsewhere, at half size always. One kernel makes the input of a block and its first convolution
  (`assembly.h`): of that input, only the flow it was given goes through the memory. The second convolution is that of
  RIFE's blocks (`kernels/conv/down.h`), and so are the dense residual layers of block 0, on a chain of six images
  (`kernels/conv/residual.h`). Those of blocks 1 and 2 are separable, and computed as such: one launch per layer, where
  each warp holds all the weights and hands the sums of the 3 × 3 to the 1 × 1 without leaving its registers
  (`kernels/conv/separable.h`). The last convolution (`kernels/conv/plain.h`) gives the flow, the mask and the features;
- **the confidence** (`confidence.h`): one kernel puts a moved frame next to the middle one, 25 channels per point; one
  other makes the three convolutions of the head, going down strips of 26 columns: the first two by Winograd, F(4, 3) on
  the rows and F(2, 3) on the columns, the third as it is, and nothing between them leaves the shared memory. These two
  launches and the blend go over the image by bands of columns that the L2 holds, for the six frames together: seven at
  full size at 1080p on an RTX 4070 Ti, two at half size;
- **the blend** (`blend.h`): the same flow, computed again from the output of block 2, the frames sampled again, their
  weights, and at half size the correction enlarged onto the whole frame.

An L4 at 900 MHz, in ms: before the textures, the strips and the head by Winograd; before the kernels of the three
blocks; now (`tools/bench/bench.sh` does not isolate a window: bench of the engines alone, five ABBA rounds). The
encoder has one step more, the kernel above:

| Network, frame | window | encoder |
|---|---|---|
| full size, 1280 × 720 | 7.91 → 3.86 → 2.01 | 0.49 → 0.36 → 0.33 → 0.17 |
| full size, 1920 × 1080 | 17.36 → 8.37 → 4.35 | 1.06 → 0.78 → 0.71 → 0.30 |
| full size, 2560 × 1440 | 30.35 → 15.56 → 7.86 | 2.07 → 1.41 → 1.32 → 0.51 |
| half size, 1280 × 720 | 2.43 → 1.31 → 0.70 | 0.18 → 0.15 → 0.14 → 0.08 |
| half size, 1920 × 1080 | 4.82 → 2.44 → 1.27 | 0.33 → 0.25 → 0.23 → 0.11 |
| half size, 2560 × 1440 | 8.06 → 4.02 → 2.12 | 0.61 → 0.43 → 0.37 → 0.17 |

The turns, the bands and the lines thrown away ([`cuda-kernels.md`](cuda-kernels.md), "What the L2 keeps") count more
where the memory is slower next to the SMs. Asked for 1,620 MHz, where the memory of an L4 gives as many bytes per cycle
as that of an RTX 4070 Ti (its 72 W do not always hold that clock), they alone take a full-size window from 3.69 to 2.83
ms at 1080p and from 8.92 to 5.14 at 1440p; at half size, from 0.95 to 0.82 and from 1.75 to 1.43. An RTX 20, whose L2
is too small for them, only gains what its strips no longer do twice and what its assemblies no longer wait for: 11.15 →
10.12 ms at 1080p on a T4 at 900 MHz.

On ten bits and at positions rounded to 1/256 of a pixel, the image stays 77 to 78 dB from the same window in FP32 (Light
and Strong, 640 × 352, simulated); the sums in f16 below set the precision. The head by Winograd leaves 90 dB alone.

### Sums: f16

All the convolutions add in f16, at both precision levels. PSNR of the window against the Vulkan reference (verdict
scene, 1080p, L4), Light / Normal / Strong: 58.2 / 57.1 / 53.6 dB at full size, 70.5 / 67.4 / 66.0 at half size. Before
the separable layers were computed as such, when they were folded into dense ones of nine times the terms: 56.2 / 55.1 /
54.3 and 69.8 / 66.2 / 64.9. With these dense layers, f32 sums gave up to 8 dB more, for 17 % of the time of a window at
the f32 rate of a GeForce: not kept.

## Under Vulkan

The same cut and the same texels (`src/gpu/vulkan/backend/nets/tfix`), with cooperative matrices or without. The pieces
are lowered by the shared import (`src/lower`); kernels of our own do the rest:

- **what is kept of a frame** (`frames.h`): what the flows move is in images beside the kept buffer, which only has the
  reduction by 8;
- **the encoder**: on NVIDIA's matrices, the texels of the image and its four convolutions in one launch
  (`tfix_fused_encode_rows.comp`, with what RIFE's encoder shares: [`engines.md`](engines.md), "Fused networks"); on
  another card, the convolutions are a piece. Three fetches in a row and in a column then make a reduced size, the blur
  and the resize together (`tfix_fused_levels.comp`);
- **the blocks**: a piece each, for the six frames of a window. One kernel makes the input of blocks 1 and 2 and their
  first convolution (`entry.h`): for block 2 at 1080p and full size, 200 MB less to write and to read back. On NVIDIA's
  matrices, their separable layers take one launch each, as under CUDA (`net/conv_separable.h`): a subgroup goes down a
  strip with all the weights in its registers, and hands the sums of the 3 × 3 to the 1 × 1 without shared memory. RADV's
  matrices on RDNA 4 have a kernel of the same kind (`net_conv_separable_columns.comp`), whose taps stay in shared memory.
  On NVIDIA's cards without matrices, a group of 96 or 128 invocations does the same, an output pair each
  (`net_conv_held_separable_f16p.comp`): 210 → 73 µs for a layer of 48 channels at half size on the T4. Elsewhere they
  take two, the first of which reads each point once (`depthwise_run`, `net/conv_depthwise.h`);
- **the confidence** (`head.h`): the three convolutions of the head in one kernel that goes down strips, and nothing
  between them leaves the shared memory. The first two go by Winograd. On NVIDIA's matrices, F(4, 3) on the rows and
  F(2, 3) on the columns, as under CUDA: twelve subgroups keep the weights and multiply, four move the pixels from a
  layer to the next one (`tfix_fused_head_teams.comp`). On another card's matrices, F(2, 3) both ways, in 24 KB of
  shared memory, or in 21 where a lane holds half a column of a matrix (RADV on RDNA 4): a Radeon compute unit, which
  has 64, then runs three groups at once. Without matrices, F(4, 3) on the rows, in packed halves;
- **the blend** (`tfix_fused_blend.comp`): the network's change is taken on the ten-bit colours and added to the frame
  itself, at half size once enlarged (`tfix_fused_carry.comp`).

At 1080p, two cards at 900 MHz, in ms, before these kernels and now, next to CUDA. A T4 without its matrices stands for
a GTX 1660, where every piece takes the kernels that keep their weights in registers and add up in float16, unless the
setting asks for precision (68.8 dB at full size against the whole graph, 68.4 with matrices):

| Card, network | window | encoder | CUDA, both |
|---|---|---|---|
| L4, full size | 17.39 → 6.01 | 1.89 → 0.47 | 4.35, 0.30 |
| L4, half size | 5.08 → 1.92 | 0.60 → 0.20 | 1.27, 0.11 |
| T4, full size | 21.42 (last version) → 11.55 | 0.88 | 9.17 for the window |
| T4, half size | 11.94 → 3.53 | 1.16 → 0.31 | 2.73 for the window |
| T4 without matrices, full size | 87.9 → 24.4 | 5.38 → 1.79 | |
| T4 without matrices, half size | 20.7 → 6.84 | 1.56 → 0.61 | |

Now, with matrices, on the player's queue ([`engines.md`](engines.md), "Scheduling"); the others on a compute-only one.

On an R9700 (RADV, Mesa 26.3.3, nothing held back), the window takes 3.91 ms at full size and 1.43 at half size, against
4.62 and 1.79 with two launches per separable layer; the encoder, by the kernel of NVIDIA's cards, 0.54 and 0.34.

What remains against CUDA: the input of block 2, the head's and the blend. Against the whole graph, the image moves by
0.0002 at most on average, 0.013 for the farthest value (L4 and T4, real scenes): the colours on ten bits and the
positions rounded to 1/256 of a pixel, as under CUDA. As there too, the blocks and the head add up in float16 with
matrices. Against float32 sums, forty windows of real frames (a pan, a held drawing, a fast motion, a zoom) keep 76.6 dB
at full size and 80.4 at half size: 74.7 and 78.4 for the worst window, 60.8 and 66.1 for the worst square of 32 pixels,
0.019 and 0.003 for the farthest value.

When the fused version is refused (size outside the kernels, engine refusal), the graph with the encoder cache runs as
is: Equal, Where and ConstantOfShape fold once the size is fixed; Abs, Expand, CumSum, ReduceSum and ReduceL2 have
their kernel (`net_unary`, `net_copy`, `net_cum_sum`, `net_reduce`). The seven frames stored as 1 × 7 × C × H × W are
brought back to rank 4 and the tap Gathers become Slices (`lower/pass_rank.cpp`). The window's free inputs take the
working height and width (`net/build.cpp`).

Checked under lavapipe: the interpreter renders the s2 model like onnxruntime in FP16 (max gap 0.006 on 96 × 64), the
device like the interpreter (mean gap 0.0006, max 0.019, float16 tensors); playback builds, loads and runs the window.
