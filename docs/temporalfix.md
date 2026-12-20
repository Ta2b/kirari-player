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
`gen_shifts`. Held drawings wait for the next hold instead of a pass (#1092).

## Fused

The model is cut into five convolution pieces (`src/onnx/tfix_split.*`): the encoder, run once per ingested frame,
then per window the three flow blocks and the confidence head, in batches of six taps. Between them, our kernels do
the glue (Resize, doubled flow, pyramid warp, Concat) and the final blend (`src/gpu/nvidia/nets/tfix`); the whole
window is a CUDA graph. The convolutions run on our kernels (`conv_native`). 1080p on an RTX 4070 Ti: 27.9 ms
(original graph) → 10.85 ms (fused, convolutions then under TensorRT, recipe not recorded). Native: 6.1 ms at the
floor and 8.6 ms median under load (full size); the reference measurement is to be redone with its recipe.

Per-pixel passes of TemporalFix (confidence head 2.15 ms, glue 2 × 0.54 ms, blend 0.77 ms) take ~4 ms per source
frame, the largest per-pixel share of the recommended chain; the head loses 45 % of its shared-memory accesses to
bank conflicts.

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
