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
  8 in planes. Four planes of halves at the size of the frame, one at half size, where Vulkan keeps seven and three;
- **the blocks** (`tfix_native_net.h`): the kernels of `kernels/conv/conv.cuh`. The first convolution of blocks 1 and 2
  makes its own input when the card and the size allow it (`tfix_plan.h`, replayed for other cards by
  `tests/unit/gpu/tfix_plan_test.cpp`); it then leaves nothing in memory but the flow it was given;
- **the confidence** (`confidence.h`): one kernel puts a moved frame next to the middle one, 25 channels per point; one
  other makes the three convolutions of the head, going down strips of 26 columns: the first two by Winograd, F(4, 3) on
  the rows and F(2, 3) on the columns, the third as it is, and nothing between them leaves the shared memory. Each
  launch takes as many frames as the L2 cache holds: one at 1080p on an RTX 4070 Ti, six at half size;
- **the blend** (`blend.h`): the same flow, computed again from the output of block 2, the frames sampled again, their
  weights, and at half size the correction enlarged onto the whole frame.

An L4 at 900 MHz, in ms, before and after the textures, the strips and the head by Winograd (`tools/bench/bench.sh` does
not isolate a window: bench of the engines alone, five ABBA rounds):

| Network, frame | window | encoder |
|---|---|---|
| full size, 1280 × 720 | 7.91 → 3.84 | 0.49 → 0.34 |
| full size, 1920 × 1080 | 17.36 → 8.34 | 1.06 → 0.76 |
| full size, 2560 × 1440 | 30.35 → 15.52 | 2.07 → 1.39 |
| half size, 1280 × 720 | 2.43 → 1.28 | 0.18 → 0.13 |
| half size, 1920 × 1080 | 4.82 → 2.41 | 0.33 → 0.23 |
| half size, 2560 × 1440 | 8.06 → 4.01 | 0.61 → 0.41 |

On ten bits and at positions rounded to 1/256 of a pixel, the image stays 77 to 78 dB from the same window in FP32 (Light
and Strong, 640 × 352, simulated); the sums in f16 below set the precision. The head by Winograd leaves 90 dB alone.

### Sums: f16

The convolutions of the encoder and of the blocks add in f16, up to 9 × 96 = 864 terms per output, at both precision
levels; so do those of the confidence. What more precise sums would give the first two, on an L4: mean PSNR of the
window against the Vulkan reference (verdict scene, 1080p, Light / Normal / Strong), and its time when f32 sums run at
half the rate of f16, as on a GeForce:

| Network | f16 | mixed | f32 |
|---|---|---|---|
| full size | 56.2 / 55.1 / 54.3 dB, 8.34 ms | 61.8 / 60.1 / 60.5 dB, +6.3 % | 64.3 / 62.8 / 62.1 dB, +17.7 % |
| half size | 69.8 / 66.2 / 64.9 dB, 2.41 ms | 70.4 / 68.9 / 68.0 dB, +4.1 % | 71.4 / 69.2 / 68.6 dB, +16.6 % |

f16 stays the default. Blocks 1 and 2 are made of separable layers that are computed as dense ones, with nine times the
terms: the trial `KIRARI_AB_TFIX_SUMS=mixed` or `=f32` (decision by 2027-01-31, `trial_options.h`) ends when they are
computed as they are, which should give part of this precision back for less time (to measure).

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
