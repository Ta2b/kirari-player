# Network engines

The player runs SPAN or ArtCNN (upscaling), TemporalFix (stabilization) and interpolation (RIFE, DistilDRBA,
GMFSS) on one of two backends, chosen at first launch or in Video > General and kept in `settings.toml`. An RTX
that arrives after the first launch is offered CUDA once, on the first video (`engine_offer`).

| Backend | Cards | Code |
|---|---|---|
| **CUDA** | NVIDIA RTX (Turing and later, with Tensor cores) | `src/gpu/nvidia`, module `kirari_backend_cuda` |
| **Vulkan** | all; the only one for AMD, Intel and the GTX 16 series | `src/gpu/vulkan`, module `kirari_backend_vulkan` |

An NVIDIA RTX card takes CUDA, any other card Vulkan. Vulkan is also the fallback: when the CUDA module does not
load, and when the verdict refuses its kernels. A native kernel that fails on a card is a bug to fix, not a
reason to keep another engine. An old `settings.toml` that says `tensorrt` reads as CUDA;
`<data>/backends/tensorrt` is purged at launch.

## CUDA: our own kernels only

The module links neither TensorRT nor any NVIDIA library except cudart, statically: every network runs on our
kernels (`src/gpu/nvidia/nets/<network>`), with no engine build at first launch. Convolutions share
`kernels/conv` (`conv_native`). RIFE and GMFSS use fixed shapes (presets of the RTX 4070 Ti at 1080p, otherwise
the reference shape), with no bench and no bit check (GMFSS: `nets/gmfss/conv_shape.cu`); RIFE's trial
`KIRARI_AB_RIFE_TUNE` benches its layers instead. The generic path of DistilDRBA tunes each layer at load time,
with a bench that requires the same bits as the reference shape. It only tries the shapes that sum in the
reference order (slice of 16 channels, K not split), varying the tile and the rows per warp; a shape that differs
is rejected before being timed. Native RIFE, GMFSS's IFNet and that generic path sum in f32 only. Wider slices and split K
change the order of the sums, so they cannot keep the bits; they come back only with a reference that contains
them. A model without native kernels is refused at load time.

- **SPAN**: native FP16, built for `75-real;86-real;89-real;120`. From the RTX 30 on, the resident Winograd
  (below); on an RTX 20, and for the f32 sums of the Quality notch, direct kernels. About 8.3 ms for 1080p → 4K on
  an RTX 4070 Ti before the resident Winograd, not measured on it yet. Turing through `mma` m16n8k8 without
  `cp.async` (correctness checked, speed not measured on an RTX 20); Ampere and Blackwell are deduced, not measured
  (`nvidia_generations.cpp`).
- **ArtCNN** (`nets/artcnn`): the seven convolutions through `conv_native`, then one kernel for the end of the
  RGB envelope; the player passes an ".artcnn" copy of the ONNX. Its speed is still to be measured under nsys.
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
  rows than a wave (`nets/span/band_plan.h`, replayed row by row by `span_ring_plan_test.cpp`). They stay in the
  L2: the memory only carries the image, the first block's output, conv_cat and the result, and the work area is a
  third of the former one. The height of a wave comes from the L2, the SMs and the image; on an RTX 30, whose L2
  holds a few rows, a single wave;
- f16 sums in the blocks, f32 in conv_1, conv_cat and to_pixel, where most of the error of the f16 sums came from.

At load it is timed against the direct kernels (`nets/span/kernel_trial.h`) on an image of dithered edges, pure
colours and shadows, where it must give the same picture within 50 dB, kept from a gain of 2 % on, and judged
against the CPU computation like them. The four AnimeJaNai models at 480p, 720p and 1080p give 58 dB or more there.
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
An L4 sums in f32 as fast as in f16, a GeForce half as fast: the three outer layers cost a little more there. Left
to measure on an RTX 4070 Ti, 30 and 50: `kirari_span_fp8_run MODEL 1080 1920 IN OUT --fp16 --winograd-resident
--bench 300` against `--winograd-unrolled` and `--no-winograd`, then `tools/bench/pr_bench.sh`.

Compute Sanitizer finds no error in it (L4: memcheck, synccheck, racecheck). racecheck warns about the steps of a
warp that write over what they have just read, the transform of the inputs and the products: each store depends on
every read of the warp, so the lanes need no `__syncwarp()` between them.

### Kernel verdict

When a video opens, every network loaded under CUDA (SPAN, TemporalFix, RIFE, DistilDRBA, GMFSS) and the
ingestion of the source's frames are judged against the same model or call under Vulkan in reference mode
(`gpu::kReferenceKernels`: the direct kernel of each layer, float sums). The inputs are synthetic frames at the
working size (flat areas, thin lines, gradient, grain, saturated flats, a moving disc); the CUDA side goes through
the playback paths: the ingestion of NV12 and P010 host frames in the source's colour, with the downscale filter
and the debanding; for SPAN the ring epilogue (`enqueue_ring`, with and without an output) and the moving tiles;
for interpolation two instants and two consecutive pairs (`rife_time`, `rife_pair`), the warp as played (filter,
global motion, the law from the middle, the poses, frames at twice the flow's size, the ring write), DistilDRBA's
call that only changes the instant and GMFSS's second pair. Every network loaded under CUDA is judged: the motion
at 720p, which GMFSS played without a Vulkan counterpart, is removed (audit 6, H04). A verdict's key also
holds "Speed over precision" for GMFSS, whose CUDA kernels read it, and the `KIRARI_AB_*` bench
variables that change the CUDA kernels (`src/app/play/player/bench_env.h`). Each image must pass every
criterion: PSNR, worst
64×64 tile, worst row or column, mean shift of a plane and of a tile (level shift, colour cast) and detail ratio
(blur or added noise), and the distinct levels of the sky gradient (banding). The PSNR floor is the cross
parity's, 40 dB; the other thresholds in `kernel_verdict.h` are deduced; the real margin of each network is to
measure on the card. A refusal moves the whole chain to Vulkan, with a notice on screen and in the log; with a
preset, the chain is derived again for Vulkan's tier before it loads there. Without a Vulkan module to take over,
the refused network's stage goes (SPAN, TemporalFix or interpolation) until "Retry". A network the native side
could not run is refused without being kept, unless it lost the CUDA context on a kernel fault (kept as a
crash); the networks after it are then left without a verdict. A device lost while the CUDA chain loads is kept
like one in playback. A device lost in playback with a CUDA chain (`src/app/play/engines/cuda_loss.h`):
an error that names a kernel fault (illegal address, assert) on a screen that still answers is kept as our crash
for 30 days; a TDR or an error of the environment (timeout, 999, ECC) is kept as a first loss, and a second one
with the same chain within 30 minutes keeps it for 3 days; a loss on waking from sleep is not held. A kept crash
moves the chain (card, driver, module, SPAN model, size and the networks under CUDA) to Vulkan, with a relaunch
that says so; "Retry" in Video > General forgets the kept refusals and reopens CUDA. Verdicts are cached per card,
driver, CUDA and Vulkan modules, network, model, size and trials (`kernel-verdicts.tsv`; a full file drops its
passed verdicts before its refusals and crashes); a missing Vulkan reference is retried after a day, and a
reference out of video memory, like a CUDA pass out of memory, is not kept (said on screen). Opening cost: the
SPAN verdict was measured at 1.1 s (0.7 s for the reference); the other networks are not measured yet and are
paid once per key. A kept refusal applies even with the check turned off, which is done by `--no-kernel-check` or the Advanced
checkbox "Check the kernels" (on by default), which also turns off the Vulkan checks below. Code:
`src/app/play/engines/kernel_verdict.h`, `verdict_probes.h`, `verdict_judge.h` and
`src/app/play/live/chain_verdict.h`.

### Paths reserved for the reference card

Two paths only run on the RTX 4070 Ti, the measurement card, on by default and without an option
(`src/chain/plan/reference_card.h`), also guarded by sm 8.9 and their measured sizes:

- **Compact 4K RIFE warp** (`kTrialPackedWarp`, `packed_warp`): both sources of the cubic warp stored as RGB per
  pixel, at ×3 and above; about 1 % faster, 127 MB more video memory.
- **Direct GMFSS splats** (`kTrialGmfssDirectSplats`, `gmfss_direct_splats`): splats written directly into the
  input of the native GridNet, at 960 × 576; no time recorded.

Every other kernel choice tuned on that card is guarded by its name and its traits, sm 8.9 and 60 SMs, through
one rule (`tuned_card`, `src/gpu/nvidia/card_rules.h`), not by sm 8.9 alone: an RTX 4060 (24 SMs), 4080 or 4090
takes the common paths, and so does the RTX 4500 Ada Generation (the same chip with 60 SMs, never measured). They are: SPAN's vertical Winograd at 1080p and its fusions (gate cache, `gate_cat`, halos in
L1, direct ReLU stores, compact second convolution of b5f48; `nets/span`), only tried where the resident Winograd
is not kept, and deleted with their switches once it is measured on that card; the DistilDRBA kernels dedicated to
1920 × 1088 (batched encoder, coarse blocks, hot and cold glue, interleaved B0 → B1 glue, shared finish tile,
narrow tail grid: the whole dedicated engine, `DrbaFusedEngine::dedicated`; `nets/drba`); the RIFE presets and glue (`nets/rife`); the GMFSS tile masks, indexed splats and tiled unpack
(`nets/gmfss`); fast GMFlow, its paired MLP and skipped padding
rows (`nets/gmflow`). Several change the order of the sums, hence the image's bits.

Each call to `tuned_card` or `tuned_device` under `src/gpu/nvidia` names its line of `kTrialReservedPaths` in the trial
registry (a `reserved path: name` comment, checked by `tools/ci/check-trial-options.py`). Measured and kept (Retenu,
without a date):

- `packed_warp`: the compact warp above;
- `gmflow_fast`: fast GMFlow, f16 sums at the quarter, −10 % on the pair for 69.6 dB against the f32 sums;
- `gmflow_mlp_pairs`: two hidden slices per MLP pass, quarter MLP 0.401 → 0.378 ms, GMFlow 7.65–7.69 → 7.47–7.50
  ms per pair, bit-identical (its fallback `KIRARI_AB_GMFLOW_MLP_PAIRS` is removed);
- `gmfss_feature_width`: FeatureNet tiles of 32 then 64 channels, 10.163 → 6.246 ms isolated, same FP16 codes (its
  fallback `KIRARI_AB_GMFSS_FEATURE_WIDTH` is removed).

Not measured yet, decided by 2027-02-28 (Secours): each one by `tools/bench/pr_bench.sh` on a branch without it,
on the RTX 4070 Ti at 1080p, frames and the nsys range of its network; kept if faster, deleted otherwise:
`rife_glue` (RIFE's glue, finish and resident shapes), `span_vertical_winograd`, `span_gate_cache` (the 64-channel
gate cache outside the vertical Winograd), `span_direct_relu` (direct ReLU stores and compact second convolution of
b5f48, direct ReLU of Balanced in Standard precision), `drba_dedicated_glue`, `drba_coarse_blocks`, `drba_tail_grid`,
`gmfss_grid_masks` (GridNet's tile masks), `gmfss_direct_splats`, `gmfss_indexed_splats` and `gmfss_tiled_unpack`.
The vertical `gate_cat`, the L1 input of SPAN, GMFlow's skipped padding and GridNet's ring tail have their own
switch (`KIRARI_AB_SPAN_GATE_CAT`, `KIRARI_AB_SPAN_L1_INPUT`, `KIRARI_AB_GMFLOW_ATTN_PADDING`,
`KIRARI_AB_GMFSS_GRID_TAIL`, "Trials" below).

The RIFE presets (`native_preset`, `nets/rife/engine.cpp`: the measurement card at 1920 × 1088) and the RGB read
of the compact RIFE encoder through `mma` m16n8k8 (`mma_rgb_k8`, `kernels/conv/pick.cu`, built for sm 8.9 only,
taken by those presets or, among the shapes that return the reference bits, by the `KIRARI_AB_RIFE_TUNE` bench)
have no recorded measurement yet. They have no switch, so each one is in the trial registry with a date and is
measured against a build without it: `tools/bench/pr_bench.sh` on a branch where `native_preset` returns nothing,
then on one without `mma_rgb_k8`, RIFE 4.25 and 4.22 lite at 1080p on the RTX 4070 Ti (frames, and the nsys range
"fused RIFE engine"). Kept if faster, deleted otherwise; two presets split K (block 1 of 4.25), so their image
differs in its last bits from the reference shape.

Extending them to another card takes an ABBA measurement on it and a bit-identical image.

### Precision given up for speed

Where the native kernels sum in f16 rather than f32 to gain time, it is said here, with its measurement or "not
measured". SPAN's Quality notch, or "Quality · FP32" in the Vulkan Precision list (`strict_precision`,
`app/play/settings/settings.h`, carried by `gpu::kStrictPrecision`), turns off those that have an f32 form.

| Where | Sums | Loss | Gain | With precision asked for |
|---|---|---|---|---|
| SPAN, resident Winograd, Balance notch, from the RTX 30 on (`nets/span/resident.cuh`) | f16 in the blocks, their input transform and transformed weights in f16; f32 in the other layers | on three real 1080p pictures (L4), against ONNX Runtime in FP32: b8f64 75.2, 76.2 and 77.3 dB, b5f48 75.9, 77.3 and 78.1; direct f32 sums 78.2, 81.3 and 78.7, then 78.6, 81.7 and 79.3; direct f16 sums 66.0, 67.4 and 65.9, then 67.3, 69.1 and 67.3 | above | the Quality notch: direct kernels, f32 |
| SPAN, direct kernels, Balance notch (`-fp16c2-` package) | f16 | on a real picture, judged on the CPU against ONNX Runtime in FP32: b8f64 62.83 dB, f32 76.93; b5f48 63.93, f32 77.15 | per frame, 1080p → 4K, RTX 4070 Ti (bench of #980, 3 ABAB rounds): b8f64 10.64 ms against 14.45, b5f48 5.03 against 6.00; the f16 path has come down to 8.3 ms since, the f32 one was not timed again | the Quality notch: f32 (`-fp32n2-`), then the f16 package if it is refused |
| SPAN, vertical Winograd at 1080p, measurement card (`nets/span/wino.cuh`) | f16, input transform and transformed weights in f16 | at least 50 dB against the direct f16 kernel on a synthetic target, checked at each load | timed against the direct kernel at each load (three ABBA rounds), kept only when at least 2 % faster (`nets/span/kernel_trial.h`), in the log | the Quality notch: direct kernel, f32 |
| TemporalFix (`nets/tfix`) | f16 | against TensorRT FP16 on a real picture (RTX 4070 Ti): 64.7 dB on the encoder, 56.2 dB on the window | time not measured: the f32 form has never run on a card | unchanged, f16 (the f32 and mixed forms are the trial `KIRARI_AB_TFIX_SUMS`, docs/temporalfix.md) |
| Fast GMFlow, measurement card, the quarter (`nets/gmflow`) | f16 (QKV, attention, first MLP layers) | 69.6 dB against f32 sums (RTX 4070 Ti) | −10 % on the pair (RTX 4070 Ti) | f32 sums |

Fast GMFlow and TemporalFix's sums are said in the log.

Decision (audit 5, G04), without a new measurement: SPAN's vertical Winograd is kept; it only runs on the
measurement card, where each load times it and checks it, and keeps it only for a gain of 2 % or more (audit 6,
H02).

Returned to f32 sums (audit 6, H03), as nothing measured what f16 gained: the eight residual Convs of DistilDRBA's
block 2 at 1920×1088 (the vertical Winograd F(2,3) in f16, input transform and transformed weights in f16, is
deleted; they run on the shared direct kernel, the residual's β folded into the weights like every native ResConv).
Under Vulkan the same Winograd took 0.02 dB and saved 0.07 ms on a 0.998 ms window. The cost under CUDA is not
measured: `tools/bench/pr_bench.sh` at 1080p with DistilDRBA, against the commit before; if playback no longer keeps
up, the faster form comes back with its measurement here.

## Vulkan

The ONNX graph is lowered to GLSL shaders (`src/lower`): direct convolutions, Winograd and cooperative matrices
in FP16. Kernel variants are chosen at load time and checked twice: each layer against the direct kernel, then
the whole network by the end-to-end gate.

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

Another card of the family, or of a neighbouring one (Ampere and Blackwell next to Ada, RDNA 3 and 4 next to
RDNA 2), does not take these tables: a rank tuned on the 4070 Ti may be slower elsewhere. Their ranks only
guide a short measurement on that card (`TuneMode::ShortList`).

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
path (SPAN b8f64 15.8 ms against 8.3 ms; RIFE 4.25 10.9 ms per pair against 3.8 ms).

## Scheduling

The whole chain runs on a single CUDA stream, except GMFSS alone, which keeps its three lanes (measurement,
upscaling, interpolation, in that priority order); `--one-lane` brings it back to one stream for profiling.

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
the measurement's step), at most `kMaxInRow` (24) frames in a row, two without a measurement against the anchor.
Each reused frame skips a SPAN pass (about 8.3 ms for 1080p → 4K under CUDA, 15.4 ms under Vulkan, RTX 4070 Ti)
without changing the picture; the playback total is not measured. The Upscaling panel says so.

Decision (audit 6, H04): the former threshold, `kHeldThreshold` (0.70 level, the held drawings of interpolation),
gave up a precision never measured: a block's mean gap hides a slide on a sharp edge (0.025 pixel makes 0.85
level). The moving tiles (`upscale_tiles.h`), which recomputed only the tiles past that threshold, are off in
playback: their bound adds 1/256 of a level per pair for the measurement's truncation, so it cannot prove a tile
identical and at threshold zero would never take one over. They run only under `--span-tiles-check`. To bring a
looser threshold back, measure on the RTX 4070 Ti with a held clip of `tools/bench/clips.toml`: the replay bench
`tools/bench/quality/tiles_replay` (dB against a full computation at 0.70 level), `--span-tiles-check --debug` for
the worst block of the frames by tiles, then nsys in ABBA on playback, SPAN alone and SPAN + RIFE, threshold 0
against 0.70.

## Native TemporalFix (CUDA)

When the level 2 glue and the head are fused, the block 2 flow is stored apart (4 bytes per point) and the head
input moves to a stride of 24 (the head recomputes time and zeros); otherwise the interleaved path at a stride of
32 is used. Bit-identical images (test `[tfix_compact]` of `kirari_backend_cuda_tests`, in `ctest -L parity`).

## Trials

Every trial has one line in the registry `src/app/play/player/trial_options.h` with its decision date;
`tools/ci/check-trial-options.py` fails once the date has passed, or when the line's document does not name it. An
**Essai** is off unless set; a **Secours** keeps the fast path on by default and `=0` gives the former path back,
to compare or fall back.

- **SPAN** (Secours, on by default: `KIRARI_AB_SPAN_GATE_CAT`, `KIRARI_AB_SPAN_L1_INPUT`,
  `KIRARI_AB_SPAN_SHARP1_WINOGRAD`, the menu fallback `experimental.sharp1_winograd`, bit
  `kDisableSharp1Winograd`; Essai, off by default: `KIRARI_AB_SPAN_DIRECT_GATE_CAT`): they change the vertical and
  direct kernels, so nothing on a card that keeps the resident Winograd. The vertical kernels and all these
  switches are deleted once the resident Winograd is measured faster on the RTX 4070 Ti
  (`tools/bench/pr_bench.sh`, SPAN Balanced then Performance), without another trial of their own.
- **CUDA RIFE without a preset** (Essai, `KIRARI_AB_RIFE_TUNE=1`): a card or size other than the RTX 4070 Ti at
  1920 × 1088 tunes each layer on the bench (same bits as the reference shape, above) instead of taking the
  reference shape everywhere. To keep as default if the pair gets faster for a bearable load time: measure a
  1920 × 800 clip in RIFE 4.25 on the reference card with and without it (`tools/bench/bench.sh`, nsys range
  "fused RIFE engine", and the log time between "engine" and "ready").
- **CUDA reductions** (Essai, until 2027-01-31): `KIRARI_AB_WARP_PAN_ONCE=1` computes `pan_global` once per pair
  instead of once per warp (same estimate), decided on nsys at ×6 with and without it (the warp range, time per
  pair); `KIRARI_AB_ORDERED_REDUCTIONS=1` sums `pair_diff` and `frame_stats` in two fixed-order passes
  (`io/ordered_sum.cuh`), for bit-reproducible playback, decided on an ABBA of its cost and two playbacks of the
  same clip bit-identical with it. GMFSS is the exception: its splats sum by FP32
  atomics in a free order, under CUDA (and the order of the indexed slots follows the race of the atomics) as
  under Vulkan, so two runs of the same frame can differ in their last bits even with the trial.
- **GMFlow** (Secours, measurement card, bit-identical outputs; RTX 4070 Ti, November 2026):
  - `KIRARI_AB_GMFLOW_ATTN_PADDING`: the attention skips the padding it does not need; no time recorded. Decided
    by 2027-02-05 on nsys with and without `=0`, GMFSS alone at 1080p, the GMFlow range.

  The paired MLP is measured and kept (`gmflow_mlp_pairs`, above).

  The indexed attention, the global keys prefetch and the compact MLPs (96 tokens, strict 64) only fired on the
  72 × 120 and 36 × 60 grids of the retired half flow: no working size reaches them since GMFlow reads the
  fusion's half images, so they were deleted with their trials. Their gains were never measured at 960 × 576.
- **GMFSS** (RTX 4070 Ti, fusion at 960 × 576):
  - `KIRARI_AB_GMFSS_GRID_TAIL` (Secours): GridNet's output processed by bands in a ring; no time recorded.
    Decided by 2027-02-05 on nsys with and without `=0`, GMFSS alone at 1080p, the GridNet range.

  Measured and decided, so removed with their switch: the splat window (`KIRARI_AB_GMFSS_SPLAT_CROP`, splats and
  fusion 25.60 → 26.67 ms, slower in playback: deleted), the splats grouped by eight channels
  (`KIRARI_AB_GMFSS_PACKED_SPLATS`, splats and fusion 25.42 → 24.12 ms in playback, displayed rate unchanged: the
  switch no longer changed anything, the path being on where `gmfss_direct_splats` allows it and refused elsewhere),
  FeatureNet reuse between two pairs (the second
  consecutive pair at 19.47 ms median against 21.95 ms, same FP16 codes: always on, `--no-gmfss-feature-reuse` is
  read without effect) and FeatureNet's tile widths (`gmfss_feature_width`, above).
- **Vulkan**:
  - `--vk-coopmat-m8` (bit `kTrialVkCoopmatM8`): the `coopmat_m8` variant (8 × 16 × 16 tiles of Intel Xe2 XMX
    under ANV, `net/conv_m8.h`), no longer proposed by default since it never ran on a B580 or a Lunar Lake;
  - `--vk-weights-columns` (bit `kTrialVkWeightsColumns`): on RDNA 3 and 4, coopmat and `cN_wino` weights stored
    by columns in each 16 × 16 tile (`matrix_weights_columns`), bit-identical, to be judged by 2027-01-31 on an
    ABBA on a Radeon 860M (`tools/bench/bench.sh --b="--debug --vk-weights-columns"`, SPAN); deleted at its date
    without that card;
  - `KIRARI_AB_VK_F16P_FLUSH=16|32|64` (Essai): the packed fp16 direct kernel flushes its sums to float every N
    channels instead of 8, to be judged by 2027-01-31 on an ABBA and the strict gate on an RX 6500 XT; deleted at
    its date without that card;
  - `KIRARI_AB_VK_ATOMIC_FLOAT=1` (Essai): the GMFSS splat adds with the native atomic float addition
    (`VK_EXT_shader_atomic_float`, enabled where the driver offers it) instead of a compare-exchange loop
    (about 500 M atomics per interpolated frame at 1080p). The order of the additions is free in both. To be
    judged on the reference card under Vulkan: `--profile-dispatches` on a 1080p GMFSS clip, time of
    `gmfss_splat` with and without it;
  - `KIRARI_AB_VK_F16_DOT2` (Secours): see "Paired float16 products";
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
