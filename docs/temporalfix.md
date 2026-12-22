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
then per window the three flow blocks and the confidence head, in batches of six taps. Between them, our kernels do
the glue (Resize, doubled flow, pyramid warp, Concat) and the final blend (`src/gpu/nvidia/nets/tfix`); the whole
window is a CUDA graph. The convolutions run on our kernels (`conv_native`). 1080p on an RTX 4070 Ti: 27.9 ms
for the original graph; native, with f16 sums: 6.1 ms at the floor and 8.6 ms median under load (full size). The reference
measurement is to be redone with its recipe (nsys range of the window, clip of `tools/bench/clips.toml`).

Per-pixel passes of TemporalFix (confidence head 2.15 ms, glue 2 × 0.54 ms, blend 0.77 ms) take ~4 ms per source
frame, the largest per-pixel share of the recommended chain; the head loses 45 % of its shared-memory accesses to
bank conflicts.

The plan of the native kernels (output tile, split K, glue fused into the first layer of blocks 1 and 2) depends on
the card's SM count and the size (`src/gpu/nvidia/nets/tfix/tfix_plan.h`, replayed for other cards by
`tests/unit/gpu/tfix_plan_test.cpp`). The head reads its input at stride 24 only when the level-2 glue is fused
too: conf_kernel's compact path goes with it. The window's zone follows the same plan (`kernels::TfixCompact`): X1
and X2 keep only their flow when their glue is fused, and the head's input takes stride 24 (1080p at half size: about
127 → 59 MiB, 4K at full size 1.93 → 0.88 GiB, computed by `tfix_layout`; to confirm with `cudaMemGetInfo`).

### Sums: f16

Every convolution (encoder, blocks, head) sums in f16, up to 9 × 96 = 864 terms per output in the blocks, at both
precision levels. Measured on an RTX 4070 Ti (Re:Zero, half size, Normal) against TensorRT FP16: 64.7 dB on the
encoder (0.11 ms), 56.2 dB on the window (2.01 ms); the opening verdict judges it again on each card against the
Vulkan reference. Audit 6 (H03) had made f32 the default as if f16 had no measurement; it is undone, since the f32
form has no time measured on any card, and it loses the compact window above: the head then reads its input at the
convolutions' stride of 32 (1080p at half size: 127 MiB instead of 59, computed).

The same kernels run on a CPU emulator, against the Vulkan module in f32 (lavapipe), verdict scene at 640 × 360, mean
PSNR (worst frame):

| Model, size | f16 | mixed | f32 |
|---|---|---|---|
| Light, full size | 57.2 dB (45.2) | 64.2 (54.2) | 68.7 (59.3) |
| Strong, full size | 57.8 dB (49.2) | 63.1 (52.3) | 66.2 (58.5) |
| Light, half size | 71.9 dB | 76.1 | 77.6 |

The bench trial `KIRARI_AB_TFIX_SUMS=mixed` or `=f32` (decision by 2027-01-31, `trial_options.h`) switches all
TemporalFix convolutions, to measure on an RTX card what more precise sums gain and cost:

1. quality: `KIRARI_AB_TFIX_SUMS=<f16|mixed|f32> kirari_backend_cuda_tests "[.cross_parity]"` (TemporalFix
   sections), PSNR and worst tile against the Vulkan reference in `parite.tsv`, for each value;
2. cost: `tools/bench/bench.sh` on playback with Stability Strong at 1080p, A without the variable, B with
   `mixed`, then with `f32`.

Decision: if mixed or f32 gains visibly (PSNR, worst tile) for a cost the chain absorbs, it becomes the default;
otherwise f16 stays. The trial is deleted either way.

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
