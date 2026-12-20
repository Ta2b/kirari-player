# Network engines

The player runs SPAN or ArtCNN (upscaling), TemporalFix (stabilization) and interpolation (RIFE, DistilDRBA,
GMFSS) on one of two backends, chosen at first launch or in Video > General and kept in `settings.toml`.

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
the reference shape), with no bench and no bit check (GMFSS: `nets/gmfss/conv_shape.cu`). Only the generic path
of DistilDRBA tunes each layer at load time, with a bench that requires the same bits as the reference shape. A
model without native kernels is refused at load time.

- **SPAN**: native FP16 (vertical Winograd), built for `75-real;86-real;89-real;120`; about 8.3 ms for 1080p →
  4K on an RTX 4070 Ti. Turing through `mma` m16n8k8 without `cp.async` (correctness checked, speed not measured
  on an RTX 20); Ampere and Blackwell are deduced, not measured (`nvidia_generations.cpp`).
- **ArtCNN** (`nets/artcnn`): the seven convolutions through `conv_native`, then one kernel for the end of the
  RGB envelope; the player passes an ".artcnn" copy of the ONNX. Its speed is still to be measured under nsys.
- **RIFE, DistilDRBA, GMFSS, TemporalFix**: native only, with glue and tails fused into the convolutions, and
  CUDA graphs.

### Kernel verdict

When a video opens, the SPAN loaded under CUDA processes one full frame at the working size (flat areas, thin
lines, gradient, noise); its output is compared with the same model under Vulkan in reference mode
(`gpu::kReferenceKernels`: the direct kernel of each layer, float sums). Below 30 dB PSNR the kernel is judged
wrong: the whole chain moves to Vulkan, with a notice on screen and in the log. The verdict is cached per card,
driver, module, model and size (`kernel-verdicts.tsv`). It is turned off by `--no-kernel-check` or the Advanced
checkbox "Check the kernels" (on by default), which also turns off the Vulkan checks below. Code:
`src/app/play/engines/kernel_verdict.h` and `src/app/play/live/chain_verdict.h`.

### Paths reserved for the reference card

Two paths only run on the RTX 4070 Ti, the measurement card, on by default and without an option
(`src/chain/plan/reference_card.h`), also guarded by sm 8.9 and their measured sizes:

- **Compact 4K RIFE warp** (`kTrialPackedWarp`): both sources of the cubic warp stored as RGB per pixel, at ×3
  and above; about 1 % faster, 127 MB more video memory.
- **Direct GMFSS splats** (`kTrialGmfssDirectSplats`): splats written directly into the input of the native
  GridNet, at 960 × 576.

Other kernel choices tuned on that card are guarded by its traits, 60 SMs (and sm 8.9 for most), not by its
name: DistilDRBA (`ada_60_sm_`, `nets/drba/coarse.cu`, `tail.cu`), the GMFSS tile masks at 1080p (GridNet and
FeatureNet at 960 × 576, `nets/gmfss/conv_plan.cu`), the RIFE glue (`nets/rife/net.cu`), the compact GMFlow MLP
(`nets/gmflow/mlp_net.cu`) and the second convolution of SPAN b5f48 (`nets/span/native16.cu`). The DistilDRBA
glue at 1080p (`hot_glue_`, `hot_xor_`, `cold_glue_`, `nets/drba/engine.cpp`) applies to every Ada card.

Extending them to another card takes an ABBA measurement on it and a bit-identical image.

## Vulkan

The ONNX graph is lowered to GLSL shaders (`src/lower`): direct convolutions, Winograd and cooperative matrices
in FP16; INT8 by tiles or dot4 products for a Q/DQ INT8 graph (the Performance level of SPAN; dot4 only as a
trial, `--vk-int8-dot4`). Kernel variants are chosen at load time and checked twice: each layer against the
direct kernel, then the whole network by the end-to-end gate.

### How a layer picks its kernel

Nothing is measured at load time. A layer takes, in order:

1. its entry in the autotuner cache, when `kirari --vk-autotune` has measured this card;
2. the preset table of the card's family (`tune/presets.h`, built by `tools/vk/presets_from_cache.py` from the
   caches in `tools/vk/presets/`): Ada (from an RTX 4070 Ti) and RDNA 2 under RADV (from an RX 6500);
3. the table of the nearest family (Ampere and Blackwell: Ada; RDNA 3 and 4: RDNA 2);
4. the deduced choice of the family (`tune/deduced.h`, deduced, not measured).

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

With "Check the kernels" off (`--no-kernel-check`), neither the layer check nor the gate runs, and only
float-sum variants remain candidates, since nothing judges a precision loss any more.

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
`cN_wino` first on NVIDIA for each C → C 3 × 3 except at 64 channels (`Target::wino_cn`), where it made SPAN
b8f64 slower. `cN_wino` is not proposed under the strict gate for TemporalFix, whose end-to-end gate it failed.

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

- float16 sums and INT8 products (`low_precision`, `tune/autotune.h`), as before;
- the float-sum forms of `cN_wino` (`c<C>_wino_f32`): their transformed weights and input transform round in
  float16 before the float sums. The strict gate keeps them (its 0.5 dB rule judges them end to end), but their
  loss is announced (`announced_precision`). A form with an input transform in float is still to be measured;
- the pieces of fused RIFE, DistilDRBA and TemporalFix, merged (`merge_notices`): layers added up, the worst loss,
  the smallest gain;
- ArtCNN, a float32 network in its file, computed in float16 (`demote_to_half`): neither its loss against
  float32 nor its gain is measured; in float32 there is neither float16 nor cooperative matrices (18.8 ms per 3 ×
  3 at 1080p on an RTX 4070 Ti).

The gain comes from the autotuner's timings when it measured this card, otherwise from the preset table: the
times the table recorded relative to each layer's fastest rank, on the table's card, said as "on the reference
card". A choice from the user's cache has no gain.

DistilDRBA's fused block 2 sums in float16 on a card with matrices only when "Speed over precision" is checked
(0.02 dB against the float interpreter, window 0.998 → 0.930 ms, RTX 4070 Ti, 1080p); unchecked, it stays under
the strict gate like the rest. The fixed part of each DistilDRBA block head (`net/head_split.h`) is a float16
tensor added to the rest: one more float16 rounding of the size of an activation's storage, not measured; keeping
it in float needs a float input to the fused engine, to measure on the card first.

### Diagnostics

- `--profile-dispatches`: time per dispatch in the log.
- `--vk-no-matrix`: runs without cooperative matrices, to compare with cards that lack them.
- `--vk-autotune`: measures every layer on this card, ignoring the tables.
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

## Native TemporalFix (CUDA)

When the level 2 glue and the head are fused, the block 2 flow is stored apart (4 bytes per point) and the head
input moves to a stride of 24 (the head recomputes time and zeros); otherwise the interleaved path at a stride of
32 is used. Bit-identical images (test `[tfix_compact]` of `kirari_backend_cuda_tests`, in `ctest -L parity`).

## Trials

Every trial has one line in the registry `src/app/play/player/trial_options.h`, off by default unless said
otherwise, with its decision date; `tools/ci/check-trial-options.py` fails once the date has passed.

- **SPAN** (`KIRARI_AB_SPAN_GATE_CAT`, `KIRARI_AB_SPAN_L1_INPUT`, `KIRARI_AB_SPAN_SHARP1_WINOGRAD`, the menu
  fallback `experimental.sharp1_winograd`), **RIFE** (`KIRARI_AB_RIFE_RESIDENT`): decided with their migration.
- **CUDA reductions**: `KIRARI_AB_WARP_PAN_ONCE=1` computes `pan_global` once per pair instead of once per warp
  (same estimate); `KIRARI_AB_ORDERED_REDUCTIONS=1` sums `pair_diff` and `frame_stats` in two fixed-order passes
  (`io/ordered_sum.cuh`), for bit-reproducible playback.
- **GMFSS and GMFlow** (`KIRARI_AB_GMFLOW_*`, `KIRARI_AB_GMFSS_*`, the fallback `--no-gmfss-feature-reuse`): native
  kernel shapes and layouts, each to be kept or deleted on an ABBA measurement on the reference card.
- **Vulkan**:
  - `--vk-coopmat-m8`: the `coopmat_m8` variant (8 × 16 × 16 tiles of Intel Xe2 XMX under ANV, `net/conv_m8.h`),
    no longer proposed by default since it never ran on a B580 or a Lunar Lake;
  - `--vk-weights-columns`: on RDNA 3 and 4, coopmat and `cN_wino` weights stored by columns in each 16 × 16
    tile (`matrix_weights_columns`), bit-identical, to be judged on a Radeon 860M;
  - `KIRARI_AB_VK_F16P_FLUSH=16|32|64`: the packed fp16 direct kernel flushes its sums to float every N
    channels instead of 8, to be judged on an RX 6500 XT.

`--span-tiles-check` is a diagnostic tool. Band sweeps (wave tails) are done on the bench:
`kirari_span_fp8_run --fp16 --winograd-unrolled --bench 200 --band N`.

## Delivery

The CUDA module ships in the Linux and Windows archives (`package-linux.sh`, `package-windows.ps1`), next to
`kirari_backend_vulkan`, and is rebuilt for every release: cudart linked statically (redistributable under the
CUDA EULA, attachment A), the driver's `libcuda`/`nvcuda.dll`, no NVIDIA file. `check-production-package.py`
and `windows/cuda-imports.ps1` check it (no NVIDIA import other than `nvcuda.dll`). Build kit:
`tools/deps/linux-cuda.sh`, `tools/deps/windows-cuda.ps1`. NVIDIA driver 580.65 (Linux) or 580.88 (Windows) or
later, the minimum for CUDA 13.

## Retired

- **TensorRT**: engines built at first launch, downloaded `trt-*` packages, the native/TensorRT split per piece,
  TensorRT INT8 and FP8 SPAN. Past measurements under TensorRT remain measurements.
- **MIGraphX, OpenVINO, Windows ML** (0.10.0): no measurement showed them ahead of Vulkan. An old `settings.toml`
  that chose one moves to Vulkan silently. Bring one back only after a measurement against Vulkan on the target
  card.
