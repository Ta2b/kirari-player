# Temporal stabilization (TemporalFix)

Video > Upscaling > Stability (`[upscaling] stabilization`: `off`, `light`, `normal`, `strong`; "Stabilization size" in
the same box, `stabilization_full_size`, half size by default). Off by default. Fused under CUDA and under Vulkan.

TemporalFix (pifroggi, [vs_temporalfix](https://github.com/pifroggi/vs_temporalfix), Apache 2.0) removes the flicker
from one frame to the next (grain, compression noise, lines that move for no reason): the network reads seven frames,
three before and three after, aligns the neighbors with a flow and outputs the stabilized middle frame. Strengths: s1
(light), s2 (normal), s3 (strong).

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
  8 by points of sixteen bytes. Five planes of halves at the size of the frame, two at half size, where Vulkan keeps
  seven and three;
- **the encoder**, two launches per frame. The first is the kernel that RIFE and DistilDRBA share (`encoder.h`,
  [`engines.md`](engines.md), "The encoder"): the image in texels, at half size the mean of the frame's pixels by fours,
  and the four convolutions. The second makes the three reduced sizes (`frame.cu`): a blur, then a resize, which weigh six
  pixels in a row and in a column. For the largest, a block sums along the rows first, in whole numbers, and keeps
  these sums in shared memory for the columns; the texture units do the two others, on SMs that take turns with it;
- **the blocks** (`blocks.h`), each for the six frames of a window at once. One kernel makes the input of a block and
  its first convolution (`assembly.h`): of that input, only the flow it was given goes through the memory. The second
  convolution is that of RIFE's blocks (`kernels/conv/down.h`), and so are the dense residual layers of block 0, on a
  chain of six images (`kernels/conv/residual.h`). Those of blocks 1 and 2 are separable, and computed as such: one
  launch per layer, where each warp holds all the weights and hands the sums of the 3 × 3 to the 1 × 1 without leaving
  its registers (`kernels/conv/separable.h`). The last convolution (`kernels/conv/plain.h`) gives the flow, the mask and
  the features;
- **the confidence** (`confidence.h`): one kernel puts a moved frame next to the middle one, 25 channels per point; one
  other makes the three convolutions of the head, going down strips of 26 columns: the first two by Winograd, F(4, 3) on
  the rows and F(2, 3) on the columns, the third as it is, and nothing between them leaves the shared memory. Each
  launch takes as many frames as the L2 cache holds: one at 1080p on an RTX 4070 Ti, six at half size;
- **the blend** (`blend.h`): the same flow, computed again from the output of block 2, the frames sampled again, their
  weights, and at half size the correction enlarged onto the whole frame.

An L4 at 900 MHz, in ms: before the textures, the strips and the head by Winograd; before the kernels of the three
blocks; now (`tools/bench/bench.sh` does not isolate a window: bench of the engines alone, five ABBA rounds). The
encoder has one step more, the kernel above:

| Network, frame | window | encoder |
|---|---|---|
| full size, 1280 × 720 | 7.91 → 3.86 → 2.17 | 0.49 → 0.36 → 0.33 → 0.17 |
| full size, 1920 × 1080 | 17.36 → 8.37 → 4.81 | 1.06 → 0.78 → 0.71 → 0.30 |
| full size, 2560 × 1440 | 30.35 → 15.56 → 10.40 | 2.07 → 1.41 → 1.32 → 0.51 |
| half size, 1280 × 720 | 2.43 → 1.31 → 0.70 | 0.18 → 0.15 → 0.14 → 0.08 |
| half size, 1920 × 1080 | 4.82 → 2.44 → 1.30 | 0.33 → 0.25 → 0.23 → 0.11 |
| half size, 2560 × 1440 | 8.06 → 4.02 → 2.34 | 0.61 → 0.43 → 0.37 → 0.17 |

At 1,620 MHz, where the memory of an L4 is as slow next to its SMs as that of an RTX 4070 Ti, the last step takes 1080p
from 5.58 to 3.70 ms at full size, from 1.60 to 0.96 at half size.

On ten bits and at positions rounded to 1/256 of a pixel, the image stays 77 to 78 dB from the same window in FP32 (Light
and Strong, 640 × 352, simulated); the sums in f16 below set the precision. The head by Winograd leaves 90 dB alone.

### Sums: f16

All the convolutions add in f16, at both precision levels. PSNR of the window against the Vulkan reference (verdict
scene, 1080p, L4), Light / Normal / Strong: 58.2 / 57.1 / 53.6 dB at full size, 70.5 / 67.4 / 66.0 at half size. Before
the separable layers were computed as such, when they were folded into dense ones of nine times the terms: 56.2 / 55.1 /
54.3 and 69.8 / 66.2 / 64.9. With these dense layers, f32 sums gave up to 8 dB more, for 17 % of the time of a window at
the f32 rate of a GeForce: not kept.

## Under Vulkan

The same cut (`src/gpu/vulkan/backend/nets/tfix/fused_engine.h`): the five pieces lowered by the shared import
(`src/lower`), linked by the `src/kernels/glsl/tfix_fused_*.comp` kernels. With cooperative matrices, the glue writes
the inputs of the three blocks and of the head per pixel (Nhwc16), point by point in 16-byte blocks, like the native
kernels: their Convs read them without a copy (at half size 1080p, ~115 MB fewer copies per window); without matrices,
they stay planar. RTX 4070 Ti, with matrices, bench `[.tfix_fused_bench]`, 1080p: window 2.10 ms at half size and
7.30 ms at full size, against 1.70 and 6.21 ms in native CUDA. The remaining gap: block 2's glue and its first Conv,
which CUDA fuses (0.69 + 0.56 against 0.87 ms at full size), the confidence head (2.35 against 1.96 ms) and the blend
(0.55 against 0.43 ms).

When the fused version is refused (size outside the kernels, engine refusal), the graph with the encoder cache runs as
is: Equal, Where and ConstantOfShape fold once the size is fixed; Abs, Expand, CumSum, ReduceSum and ReduceL2 have
their kernel (`net_unary`, `net_copy`, `net_cum_sum`, `net_reduce`). The seven frames stored as 1 × 7 × C × H × W are
brought back to rank 4 and the tap Gathers become Slices (`lower/pass_rank.cpp`). The window's free inputs take the
working height and width (`net/build.cpp`).

Checked under lavapipe: the interpreter renders the s2 model like onnxruntime in FP16 (max gap 0.006 on 96 × 64), the
device like the interpreter (mean gap 0.0006, max 0.019, float16 tensors); playback builds, loads and runs the window.
