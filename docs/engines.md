# Network engines

The player runs SPAN or ArtCNN (upscaling), TemporalFix (stabilization) and interpolation (RIFE, DistilDRBA,
GMFSS) on one of two backends, chosen at first launch or in Video > General and kept in `settings.toml`. An RTX
that arrives after the first launch is offered CUDA once, on the first video (`engine_offer`). The other way round,
a CUDA chosen on a machine where no RTX renders any more stays in `settings.toml`, even if the assistant is run
again: Vulkan plays, the menu and the report say so (`engine_to_open`), and CUDA plays again as soon as an RTX renders.

| Backend | Cards | Code |
|---|---|---|
| **CUDA** | NVIDIA RTX (Turing and later, with Tensor cores) | `src/gpu/nvidia`, module `kirari_backend_cuda` |
| **Vulkan** | all; the only one for AMD, Intel, Apple and the GeForce GTX | `src/gpu/vulkan`, module `kirari_backend_vulkan` |

An NVIDIA RTX card takes CUDA, any other card Vulkan. Vulkan is also the fallback: when the CUDA module does not
load, and when the verdict refuses its kernels. A native kernel that fails on a card is a bug to fix, not a
reason to keep another engine. An old `settings.toml` that says `tensorrt` reads as CUDA; the TensorRT packages of
earlier versions are purged at launch, in `<data>/backends/tensorrt` and in the folder chosen for them, with their
unfinished downloads.

## CUDA: our own kernels only

The module links neither TensorRT nor any NVIDIA library except cudart, statically: every network runs on our
kernels (`src/gpu/nvidia/nets/<network>`), with no engine build at first launch. How they compute, what they take on
each card and the precision that they give up: [`cuda-kernels.md`](cuda-kernels.md). A kernel and its shape are chosen
for every card and every size, by a rule drawn from measurements, with no bench at load except SPAN's. An engine that
interpolates runs once on zeros when it is loaded: a card that refuses one of its kernels says so there. A model without
native kernels is refused at load time.

The module is built for `75-real;86-real;89-real;120`. An L4 has run the code of the RTX 40 (the same chip as an RTX
4070 Ti) and that of the RTX 30, a T4 that of the RTX 20; no card has run that of the RTX 50.

### Kernel verdict

When a video opens, every network loaded under CUDA (SPAN, TemporalFix, RIFE, DistilDRBA, GMFSS) and the ingestion of
the source's frames are judged against the same model or call under Vulkan in reference mode (`gpu::kReferenceKernels`:
the direct kernel of each layer, float sums). Code: `kernel_verdict.h`, `verdict_probes.h` and `verdict_judge.h` in
`src/app/play/engines`, `src/app/play/live/chain_verdict.h`.

- **The inputs** are synthetic frames at the working size: flat areas, thin lines, a gradient, grain, saturated flats, a
  moving disc.
- **What runs** goes through the playback paths: the ingestion of NV12 and P010 host frames (of planar ones when NVDEC
  does not take the source: 10-bit H.264, 4:4:4) in the source's colour, with the downscale filter and the debanding;
  SPAN's ring epilogue (`enqueue_ring`, with and without an output) and its moving tiles; for interpolation two instants
  and two consecutive pairs (`rife_time`, `rife_frames`), the warp as played (filter, poses, the law from the middle,
  the frames enlarged to twice the flow's size when SPAN plays), then the global motion on its own, written into the
  ring, DistilDRBA's call that only changes the instant and GMFSS's second pair, its poses kept.
- **Not judged**: the other formats a CPU decoder hands over (8-bit planar 4:2:0, 4:2:2, 12-bit 4:2:0), among them an
  AV1 source on a card whose NVDEC does not take it; the poses written straight into a ring slot, as playback does
  (`warp_blend_poses_ring`), seen towards a tensor only; a pair after a still one.
- **The criteria**, every one of them for each image: PSNR, worst 64 × 64 tile, worst row or column, mean shift of a
  plane and of a tile (level shift, colour cast), detail ratio (blur or added noise), distinct levels of the sky
  gradient (banding). All come from one reading of the two images, as their tensors hold them (`measure_verdict`, one
  thread per plane). The floors in `kernel_verdict.h` are 40 dB over the image and 25 on a tile, a row or a column,
  deduced for SPAN and TemporalFix, measured for the networks that interpolate (below).
- **A refusal** moves the whole chain to Vulkan, with a notice on screen and in the log; with a preset, the chain is
  derived again for Vulkan's tier before it loads there. A CUDA backend that does not open moves it the same way.
  Without a Vulkan module to take over, the refused network's stage goes (SPAN, TemporalFix or interpolation) until
  "Retry". A network the native side could not run is refused without being kept, unless it lost the CUDA context on a
  kernel fault (kept as a crash); the networks after it are then left without a verdict.
- **A lost device** (`src/app/play/engines/cuda_loss.h`), as the chain loads or in playback: an error that names a
  kernel fault (illegal address, assert) on a screen that still answers is kept as our crash for 30 days; a TDR or an
  error of the environment (timeout, 999, ECC) is kept as a first loss, and a second one with the same chain within 30
  minutes keeps it for 3 days; a loss on waking from sleep is not held. A kept crash moves the chain (card, driver,
  module, SPAN model, size and the networks under CUDA) to Vulkan, with a relaunch that says so; "Retry" in Video >
  General forgets the kept refusals and reopens CUDA.
- **The cache** (`kernel-verdicts.tsv`): a verdict holds for a card, a driver, the CUDA and Vulkan modules, a network, a
  model, a size, the trials and the `KIRARI_AB_*` bench variables that change the CUDA kernels
  (`src/app/play/player/bench_env.h`). A full file drops its passed verdicts, the least recently opened first, before
  its refusals and crashes. A missing Vulkan reference is retried after a day; a reference out of video memory, like a
  CUDA pass out of memory, is not kept (said on screen).
- **The cost**, once per key: the build of each Vulkan reference, then, for RIFE 4.25 at 1080p on an L4 with 12
  processors, 1.2 s of frames, passes and comparison.
- A kept refusal applies even with the check turned off, which is done by `--no-kernel-check` or the Advanced checkbox
  "Check the kernels" (on by default), which also turns off the Vulkan checks below.

**The floors of the networks that interpolate** (L4, driver 580.82.07) lie between right kernels, at 52 sizes from
320 × 240 to 2560 × 1600 and with both filters of RIFE's warp, and fifteen faults put on purpose in one residual layer
of eight: weights lost, mirrored or 10 % too strong, a slope or a bias lost, the last column, row or cell not written,
the image read two pixels too far, the wrong tensor, a layer not run. The lowest that right kernels keep, then the
floor:

| | RIFE 4.25 | RIFE 4.22 lite | DistilDRBA | Global motion |
|---|---|---|---|---|
| Over the image | 52.6 dB, 48 | 51.7 dB, 48 | 65.2 dB, 58 | 72.7 dB, 60 |
| Worst tile | 35.6 dB, 32 | 35.7 dB, 32 | 49.8 dB, 40 | 68.4 dB, 50 |
| Worst row or column | 30.9 dB, 26 | 29.3 dB, 26 | 47.4 dB, 40 | 68.3 dB, 50 |
| Faults refused at each size | 13 to 15 of 15 | 14 or 15 of 15 | 12 to 14 of 15 | see below |

- Two faults pass at some sizes: a channel 10 % too strong in RIFE, which leaves at least 48.3 dB over the image and
  33.0 on a tile, and eight channels of a single pixel at zero, 50.6 and 34.4. At 480 × 360, two more change nothing in
  DistilDRBA.
- The networks are judged without the global motion of playback's warps (`kernels/spec/warp_pan.h`). It replaces their
  motion all at once where the two are less than a pixel apart, and the rounding of a right kernel decides that for some
  pixels: with it, right kernels of DistilDRBA keep 56.1 dB at 1920 × 1080 and would go to Vulkan. It has images of its
  own, a slow pan and a motion given to both sides, still but over a quarter of the frame, which goes against the pan.
- After SPAN, a motion warps frames twice as large: the check enlarges the pair's own. The scene drawn at that size is
  another image, whose cells and lines are elsewhere: a motion that changes nothing on the pair changes that one.
- A strip narrower than half a tile, at the right or at the bottom, is judged with the tile beside it.

**GMFSS's floors** are 45 dB over the image, 32 on a tile and 25 on a row or a column; 33, 24 and 17 for an image of
fewer pixels than 640 × 360, where GMFlow has few tokens to find a motion with. Each cell of its scene has a colour of
its own (`VerdictCells::kApart`): where cells are alike several motions are right, a cell apart, and the smallest
rounding picks one. From 640 × 360 to 3440 × 1440, right kernels keep at least 48.6, 35.6 and 28.8 dB; from 320 × 240
up, 36.5, 28.1 and 20.8. Of 285 faults put on purpose, one at a time, in all the stages of the network, the floors
refuse 132 at 640 × 360, 109 at 1280 × 720 and 114 at 1920 × 1080; those that pass leave 32.1 dB or more on the worst
tile of what they change. The reference is as close to the exact pair (ONNX Runtime, FP32) as CUDA's kernels: 52.5,
61.7 and 58.6 dB at these three sizes, against 50.2, 60.7 and 58.7.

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

## Vulkan

The ONNX graph is lowered to GLSL shaders (`src/lower`): direct convolutions, Winograd and cooperative matrices
in FP16. Kernel variants are chosen at load time and checked twice: each layer against the direct kernel, then
the whole network by the end-to-end gate (`tune/gate.h`). The gate plays the network once on a drawing, against its
twin in float: the choices lose at most 0.5 dB on the reference kernels, or what they add to the error of those is
60 dB below the image, where nobody sees it (80 under the strict gate, for the networks that feed one another; 55 for
an upscaler in waves, whose output only goes to the screen), or at most four times that error, in a network that warps an image and has less than 66 dB with the reference kernels
themselves.

A network's pipelines are created together (`PipelineCache::prepare`), on eight threads at most, the caller's included,
one processor left to the player; what a check compares is read as the tensors hold it (`tune/agreement.h`). First
opening at 1080p on an L4 with 12 processors: 4.2 s for SPAN b5f48 and 4.6 s for RIFE 4.25 with nothing cached, 2.8 and
2.3 s when the driver already holds the shaders. A fused network prepares those of all its pieces at once, then plays
the recording of its glues once without dispatching (`PipelineCache::rehearse`) to create theirs together.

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

Nothing is measured at load time, but for the duels below. A layer takes, in order:

1. its entry in the autotuner cache, when `kirari --debug --vk-autotune` has measured this card;
2. the preset table recorded on this very card (`tune/presets.h`, built by `tools/vk/presets_from_cache.py`
   from the caches in `tools/vk/presets/`): the RTX 4070 Ti (10de:2782) and the RX 6500 under RADV (1002:743f),
   matched by PCI vendor and device (`records_card`);
3. the deduced choice of the family (`tune/deduced.h`, deduced, not measured).

Another card of the family does not take these tables: a rank tuned on the 4070 Ti may be slower elsewhere. It
keeps the deduced choices, until `--vk-autotune` measures it.

A kernel written for cards that nobody here has goes through a duel (`Autotuner::duel`): at the first opening of a
network, each kind of large layer (2^27 products or more) times it on the user's card against the choice above, 40 ms
each, in the order a, b, b, a. It stays only if its output agrees with the direct kernel's and if it is more than 5 %
faster. The log counts the kinds timed and won, and gives the times at debug level. These go through it today, each in
a section below: "Weights kept in registers" and "Winograd by lanes" on cards without cooperative matrices, "Winograd
on cooperative matrices", "Weights kept in registers, on cooperative matrices" and "SPAN's blocks with their weights in
registers" on the others, "Products of eight rows (Intel)" on Intel's. Where the end-to-end gate refuses the network
that results, their layers go back to the choice they were timed against, a quarter of them more at each replay, from
the input on (`gate_order`, `tune/gate.h`): what the first layers lose, the others amplify. Reduced precision goes
next, and the reference kernels come last.

A driver can crash on such a kernel, or the card hang, and take the player with it. The backend therefore writes the
kernel to `vulkan/unfinished.tsv`, in the engine cache, before its first run, and strikes it out when the build ends
(`tune/trial_guard.h`). After two builds in a row that never ended, the card no longer tries that kernel, and the log
says so, until its driver or the lowering version changes. Deleting the file tries it again.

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
  subgroups, the setting that launches them, K split included (`matrix_fill_first`, `net/conv_matrix.h`); on a large
  one, eight subgroups of four tiles that copy their window once per channel pack, or four where the driver gives
  32 KiB of shared memory (AMD's on Windows; deduced from ACO's code, never timed on that card);
- without them, tiled convolutions (`tiled`, `net_conv.glsl`, float sums), which read their input by sixteen
  channels: from 32 on, and 16 where the layer has 32 outputs, or 16 on NVIDIA's driver, which has settings of
  its own (`Target::nvidia_tiles`, chosen on a T4 and an L4); the one-pixel direct kernel below one quad of
  output channels; Winograd in packed fp16 for 3 × 3 convolutions as in ncnn, then the packed two-pixel direct
  kernel. On a T4 at 900 MHz, 1080p, against tiles from 32 channels only and one setting for all cards: RIFE 4.25
  61.0 → 44.3 ms per new image, DistilDRBA 17.1 → 14.3, TemporalFix 102.9 → 82.6 and 25.9 → 20.4 at half size,
  SPAN b8f64 343 → 282, b5f48 168 → 128, ArtCNN C4F32 82.3 → 63.8. On an L4 at the same clock: 38.9 → 25.6, 8.9 →
  8.0, 222.0 → 35.3 and 58.9 → 9.7, 159 → 148, 79.4 → 62.2, 36.2 → 34.7. The table of an RX 6500 agrees on the
  narrow layers: tiles first for 16 → 32 and 24 → 48, the direct kernel for 16 → 16;
- depthwise 3 × 3 convolutions on float16 Nhwc16 take `depthwise_run` (`net/conv_depthwise.h`): an invocation makes
  four channels of a run of columns by two rows, and reads each point once. The other ones take `depthwise` (four
  channels per invocation, contiguous 8-byte reads);
- float-sum twins of every fp16-packed setting (`net/conv_float_twins.h`), so the strict gate and the unchecked
  mode always have a float candidate.

Off the cards of the tables, the deduced choice takes float16 sums on large grids too (`coopmat_acc16`, `cN_wino`),
from the RTX 4070 Ti's timings: there, float sums take SPAN from 19.4 to 38 ms by this same rule, and from 15.5 ms
(checked) to 41.9 ms in playback. Each such layer passes the layer check and the end-to-end gate, is announced as
reduced precision with "gain not measured", and "Quality · FP32" turns it off. Audit 6 (H05) had kept float sums
there on the premise that nothing measured the gain; that is undone. On another card the gain is still deduced:
`table_capture_test.cpp`, run on it, gives its own figure.

With "Check the kernels" off (`--no-kernel-check`), neither the layer check nor the gate runs. Under the strict gate
(DistilDRBA with matrices, but for its last block; TemporalFix, but for its blocks on NVIDIA's matrices; both and RIFE
on "Quality · FP32"), only float-sum variants remain candidates, since nothing judges a precision loss any more. SPAN
keeps `coopmat_acc16`, its choice with the box ticked too: 19.4 ms, against 41.9 without it and 15.5 with the box
ticked (RTX 4070 Ti, in playback, ABBA of five pairs).

### Fused networks

RIFE, DistilDRBA, TemporalFix, GMFSS (its pair and its created images in pieces) and ArtCNN follow the CUDA recipes
where they pay off:

- **RIFE**: the last block only computes flow and mask (`net/head_split.h`, `keep_output_channels`); blocks
  write Y laid out by DepthToSpace phase, as their reader takes it (`output_by_phase`); the first convolution of the
  last block runs inside its glue (`rife_fused_glue_conv.comp`), so X is never written. An image is encoded once
  and stored with its encoding in a slot of the engine (`gpu/image_ring.h`, the ring of the CUDA chain): the next
  pair encodes the new image alone and copies nothing (18.5 → 18.1 ms on a T4 at 900 MHz, with matrices). The glues
  sample the images, their encodings and the flows through the texture units, as the CUDA engine's do
  (`nets/rife/textures.h`). What the blocks find goes into three tables, at 1/8, 1/4 and 1/2 of the image: three
  fetches give the flow so far, whatever the number of blocks. The end still warps the image from its planes, in full
  precision. RIFE 4.25 at 1080p on an L4 at 900 MHz, per new image: 11.5 → 9.8 ms with matrices, 25.6 → 23.3
  without; the engine holds 251 and 191 MiB less. Without matrices, the end and the last glue read each weight once
  for four neighbouring points: 42.8 → 40.7 ms on the T4, same bytes.
  On matrices of 16 × 16 × 16 in subgroups of 32, three kernels do what CUDA's do ([`cuda-kernels.md`](cuda-kernels.md)):
  one for the encoder of an image and its texels, one per block for the glue and the first convolution, whose input is
  written nowhere (`fused_entry_rows.glsl`), one for a block's last layer and what it gives (`rife_fused_corners.glsl`).
  With the convolutions of "Weights kept in registers, on cooperative matrices" between them, a new image takes
  9.8 → 5.8 ms on the L4 and 15.9 → 8.6 on the T4 (RIFE 4.22 lite: 10.0 → 5.4 on the L4).
  The glue of a small block waits for the memory of the card rather than for its products: it reads a few pixels in each
  square of 8 × 8 of four images, and brings nearly all of them (T4: about 500 bytes for a point; block 1 takes 0.29 ms,
  and 0.05 if its reads touch each other). More groups or fewer, from 15 to 240, change nothing to it. Hence:
  - the first block, which reads before any flow the same pixels of every image, has them side by side in images of a
    sixteenth, which the encoder writes with the others (`rife_fused_first.glsl`): same samples, same bits;
  - on Turing, the images of the pair are laid row after row (`ImageSpec::in_rows`), which halves what a point brings.
    The other cards keep the driver's order until they are timed. An image that another program could open, or that the
    host could copy, costs what the driver's order costs.
  Inputs of the five blocks of RIFE 4.25 at 1080p on the T4: 2.30 → 1.81 ms.
  Without matrices, what the encoder's last layer and the end of the network cost is their writes, by rows of 16
  pixels that the groups leave apart from each other: by rows of 64, 1.53 → 1.30 ms for an image and 1.01 → 0.83 for
  the end (0.47 where it gives the motion), same T4. That end then beats the one through matrices on this card (1.01
  ms), which takes it too where it makes the image (`rife_target`). Two or four strips side by side in a group slow
  down every other kernel on held weights: strided layers by 5 to 40 %, the last block's glue by 13 to 40 %, a block's
  end up to three times.
  An image leaves in a dozen command buffers. With the blocks of RIFE 4.25 and DistilDRBA in a single one, an R9700 gains
  1 to 3 % (3.11 → 3.02 ms and 1.37 → 1.35 at 1080p, one pass each): not kept.
  On that card a created image takes 2.6 to 2.7 ms without the encoder: 1.3 for the layers of the blocks, 0.85 for their
  inputs, 0.3 for their ends and 0.3 for the end of the network (rc.11, whose timers are in these figures).
  The encoder has two kernels. On NVIDIA's cards, `rife_fused_encode_rows.comp` follows CUDA's order: a group goes down
  a strip of the image, a row of each layer per step, and only a few rows of a layer exist at once, in shared memory
  (`fused_encode_rows.glsl`, which TemporalFix's encoder shares); 0.53 → 0.28 ms per image on the L4, 1.11 → 0.55 on
  the T4, against 0.20 under CUDA on the L4. With it, and on the player's queue, a new image takes 4.6 ms on the L4 and
  8.3 on the T4. Elsewhere, `rife_fused_encode_matrix.comp` makes blocks of the image: AMD's compiler has not shown yet
  that it holds the weights of the other one.
  RIFE's blocks need 60 dB, like the upscalers', and not the strict gate's 80, unless the Precision list is on
  "Quality · FP32": float16 sums then run without matrices too (40.7 → 36.8 ms on the T4). Against the network in FP32,
  the images keep 70 to 74 dB on a large motion and on thin lines, with matrices or without.
  On NVIDIA's cards without matrices (GTX), four more kernels keep their weights in registers (`nets/rife/held.h`): the
  last glue with its first convolution, a block's last layer with what it gives, the end of the network, and the last
  layer of the encoder. With the kernels of the next sections, a new image takes 20.5 → 15.0 ms on the T4, and 22.8 →
  14.9 in RIFE 4.22 lite.
- **DistilDRBA**: block 2 keeps only the 20 channels its tail reads (`kDrbaFusedReadChannels`); with matrices,
  its head runs inside the glue (`drba_fused_glue_conv_matrix.comp`); fixed channels of a trio are kept from one
  instant to the next; the tail reads Z through shared memory. The three images of a trio have their slots too: the
  next trio encodes one image instead of three (6.7 → 6.2 ms on the same T4). Its glues sample the images, their
  encodings and the flows as RIFE's do (`nets/drba/textures.h`): 6.3 → 5.9 ms per new image on the T4 with
  matrices, 14.5 → 13.5 without. With RIFE's kernels on matrices, 3.4 → 2.9 ms on the L4 and 5.9 → 4.2 on the T4.
  Under NVIDIA's driver with matrices, its glues (`nets/drba/glue.h`), its encoder (`nets/drba/encoder.h`) and its ends
  (`nets/drba/end.h`) have kernels whose subgroups share the roles, and its layers take `held_sums`: 2.24 → 1.53 ms on the
  L4 at 900 MHz, 0.96 under CUDA, and 3.96 → 2.64 on the T4.
  Without matrices, on the cards whose registers hold the weights of a layer, all its pieces sum in float16, unless the
  Precision list is on "Quality · FP32": 14.1 → 5.2 ms per new image on the T4, and 73.8 dB against the exact network
  on sixteen instants of real pictures, instead of 74.3.
  On NVIDIA's, the head of block 2 runs inside its glue (`nets/drba/held.h`), and the sums of its fixed channels are kept:
  6.04 → 5.77 ms per new image and 3.84 → 3.62 for another instant of the same ones. Block 1 gains nothing by it.
- **TemporalFix**: fused by pieces and kernels of its own (`nets/tfix/fused_engine.h`;
  [`temporalfix.md`](temporalfix.md), "Under Vulkan"), with the cached encoder graph as fallback. At 1080p and half
  size, 5.1 → 1.9 ms per window on the L4 and 11.9 → 3.5 on the T4, 20.7 → 6.8 there without matrices.
- **GMFSS**: its pair and its created images run in pieces (`onnx/gmfss_pieces.h`, `nets/gmfss`): small graphs go
  through the engine above, and our kernels do the rest, with the recipes of the CUDA ones. If the pieces are refused,
  the whole graph plays.
  For the pair, the graphs are the encoder of an image, GMFlow's backbone, the upsampling mask and the metric network.
  The second image of a pair is the first one of the next: the next pair copies what the last one made of it, and
  encodes one image instead of two (`nets/gmfss/pair_engine.h`): 64 → 54 ms on the L4. Our kernels do GMFlow and all
  that ties the pieces, from the tokens to the motions. Where NVIDIA's own driver lists the products (RTX,
  `DeviceProfile::matrix_lanes`), GMFlow's transformer and its matching over the whole image run on the tensor cores:
  queries and keys compared in 8 bits, the rest in float16, and each weight stored where the lane that multiplies it
  reads it, one read of 16 bytes for eight of 2. When the network loads, they are compared with the portable kernels on
  noise: 40 dB asked on the tokens of each scale, 44 to 45 on an L4 and a T4. If they are refused, the portable kernels
  play.
  Any other card with products of 16 × 16 × 16 in subgroups of 32 (Radeon RDNA 3 and 4) has kernels of its own for them
  (`kernels/glsl/gmflow_columns.glsl`, `nets/gmfss/transformer_columns.h`), all in float16 with float sums: operands go
  in and out by rows or by columns, as Vulkan defines them, and only the softmaxes and the norms need the values of a
  query side by side. RADV on RDNA 4 gives each lane half a column of the sums, which is that; elsewhere those values
  cross shared memory. The same comparison decides. On an L4, 1080p, 900 MHz, crossing memory, the slower of the two:
  GMFlow in 77 ms, against 389 for the portable kernels and 39 for NVIDIA's own. On an R9700 (RADV, Mesa 26.3.3, 300 W),
  they take a pair that follows from 78.7 to 33.6 ms at 1080p, and from 35.2 to 13.1 at 540 lines. Compiled by ACO,
  nothing spilled: 192 to 216 vector registers on RDNA 4, 240 to 256 on RDNA 3. The matching near each token reads its
  keys as rows of sixteen there (`kernels/glsl/gmflow_local_columns.comp`): 1.3 ms less, 18.3 ms for all of GMFlow
  once the card has reached 3.1 GHz. On RDNA 4, where a product of 8-bit integers costs half of one of float16, queries
  and keys are compared in 8 bits there too, 128 values of each scaled on their own; float16 follows when the comparison
  refuses it. On the network's weights, the same bytes multiplied on an L4 leave the tokens at 47.6 and 44.8 dB, against
  47.3 and 44.4 for NVIDIA's kernels and 56.0 and 54.9 in float16. On an R9700 they take GMFlow at 1080p from 15.6 to
  14.1 ms, the blocks in shared memory being in the order of the lanes ("Matrices in shared memory", below).
  The dense network stays in float16: its first matrix in 8 bits, on five passages of an anime at 576 lines, moves the
  flow away from the exact one by 0.009 to 0.49 pixel on average, against 0.007 to 0.23 with the keys alone, for at most
  a tenth of the pair (computed). Two tiles of tokens to a subgroup, to read its weights half as often, need float16 sums
  to fit in 256 registers and leave four subgroups to a processor instead of eight: not tried on a card, the same exchange
  made SPAN's layers 7 to 40 % slower.
  With NeuFlow v2 in GMFlow's place (`nets/gmfss/neuflow_motion.h`), the graphs are the encoder, NeuFlow's backbone, its
  estimate at a sixteenth, one of its eight iterations at an eighth, the upsampling mask and the metric network. Our
  kernels make what an iteration reads: the 81 correlations around the place that the motion points to, computed from
  the features instead of a table of every pair (`kernels/glsl/neuflow_look_up.comp`). The products of its attention
  take the matrix units too (`net/mat_mul_matrix.h`): on an L4 at 1280 × 768, 1.8 → 0.4 ms for its seventeen, and 17.9
  → 12.0 ms for a pair, with its wide convolutions out of the direct kernel (`lower::conv_inputs_as_nhwc`). If the
  pieces are refused, RIFE plays: the whole graph is not offered.
  For an image, the graphs are the four blocks of the IFNet and the GridNet. Our kernels join the blocks as they join
  RIFE's (`nets/gmfss/ifnet.h`): their inputs sampled from textures, what they find in one launch, and their first and
  last layers with the weights in registers: 6.25 → 2.45 ms on the L4 with matrices. The blocks take no kernel with
  float16 sums: they left 43 dB of the image, 57 without them.
  They splat too (`nets/gmfss/splats.h`): an index of each motion gives the sources that reach a pixel and their
  weights, then the sums are made from it, in float, where the GridNet reads them. Before, atomics on integers added
  each source to four pixels of tensors that the graph then read.
  A group makes the sums of whole lines, all the channels of its pixels, so that the list of sources is walked once for
  64 channels instead of twice, and the splats run beside the IFNet, which they do not depend on: a barrier serves both
  (`Recorder::beside`). On a T4 with matrices, 720p, 900 MHz asked: the sums of features 2.97 → 1.41 ms,
  IFNet and splats together 5.51 → 3.92 ms, then 3.64 to 3.79 side by side. The GridNet, untouched, moves from 31 to
  35 ms between the same runs, so the whole image says less. Not yet timed on a Radeon.
  Three things come from there and serve every network: InstanceNormalization by lines of 16 bytes, in one dispatch with
  the residual and the activations that follow it (`net/instance_norm.h`; in the encoder, on the T4: 111.5 → 5.3 ms),
  the convolution of an image stored in planes (`net/conv_planes.h`: 49.9 → 3.2 ms), and the LeakyRelu that the
  convolutions apply as they read their image, when only they read it (`lower::fuse_input_activations`): no tensor is
  written for it, which takes 12.7 ms off a created image on the L4.
  At 1080p and 900 MHz, from the whole graphs to the pieces: with matrices, a pair that follows another 1,344 → 54 ms on
  the L4 and 2,439 → 107 to 113 on the T4, an image 161 → 60 and 174 → 129 to 136 (a T4 slows down as it warms up);
  without, a pair 2,583 → 912 on the T4, an image 179 → 147 on the L4.
  The whole graph is also what the verdict compares CUDA with. In it, what depends on no image (GMFlow's shifted
  window masks, its coordinate grids) is computed once, when the network is loaded, and kept in the arena
  (`lower::constant_prefix`, `net/engine.h`). At 1080p, the pair no longer writes 3.5 GiB and reads 3.3 GiB of them
  each time, for 209 MiB of video memory more; at 1280 × 768, it takes 70 MiB less. Counted on the graph, the time not
  measured on a card.
  GMFlow's two matchings weigh positions by a softmax, then subtract the token's own: these sums, and the 81 weights
  of the local one, are in f32 (`lower::promote_position_sums`), where the graph has them in FP16. Against ONNX Runtime
  in FP32, the worst of three images of a drawn scene (T4): 45.2 → 53.9 dB at 640 × 360, 53.5 → 61.9 at 1280 × 720,
  51.1 → 56.6 at 1920 × 1080. Same time (T4, 720p) and same video memory.
  Each of its PReLUs comes as five nodes, `Relu(x) − slope × Relu(−x)`; `lower::fuse_leaky_relus` makes one of them.
  Before, the layers around kept their channels apart (Nchw) and took the direct kernel: 57 of the fusion's 113
  convolutions, 33 of the pair's 37. A matrix product reads its operands by rows of four values, same f32 sums in the
  same order (`net_mat_mul.comp`). At 1920 × 1080 on an L4 at 900 MHz: a pair 4,125 → 1,362 ms, a fusion 586 → 139 ms.
  The verdict's reference, at the card's own clock, takes 4.3 s instead of 7.5 for its two pairs and three images, and
  the first opening of SPAN and GMFSS under CUDA 15.7 s instead of 18.3.
- **ArtCNN** has kernels of its own (`nets/artcnn`): the whole network in one dispatch, folded as under CUDA
  (`onnx/artcnn_fold.h`; [`cuda-kernels.md`](cuda-kernels.md), "ArtCNN in one launch"). The first time that a frame size
  comes, the backend checks the one that the card can run against the float computation on the processor (60 dB, no
  value off by more than 4 levels out of 255), then times it along with the graph, and keeps the faster one
  (`artcnn-races.txt` in the cache, times in the log).
  - `shaders/artcnn_matrix_c16.comp` and `artcnn_matrix_c32.comp`, for the matrix units of NVIDIA's driver, a group on
    each processor of the card, whose strips of 64 columns are laid end to end. Its subgroups, twelve with 16 channels
    and eight with 32, have a task each, whose weights stay in their registers; the activations go from one to the other
    through shared memory. A product has eight inputs, or sixteen on Ada, where it is faster: on Turing, those of
    sixteen gave wrong values in most frames. At 1920 × 1080 and 900 MHz, the graph then the kernel, and the CUDA kernel:
    with 16 channels, T4 9.06 → 1.70 ms (1.86), L4 4.57 → 0.77 (0.72); with 32, T4 13.59 → 5.19 (5.31), L4 8.93 → 2.62
    (1.88). On crops of six 1080p frames, against ONNX Runtime in FP32: 72 to 79 dB with 16 channels, 71 to 78 with 32, less
    than one level out of 255 at worst (simulated on the processor).
  - `shaders/artcnn.comp`, for the other cards. A group goes down a strip of 64 to 256 columns, and the frame is timed
    cut at several heights; the lanes make the products, paired with float sums under RADV, packed in float16
    elsewhere, in float with "Quality · FP32". On the same crops: 76 to 81 dB with float sums, 70 to 73 dB in float16,
    about one level out of 255 at worst (lavapipe). At 1920 × 1080 and 900 MHz, on a T4 without its cooperative
    matrices, the graph is ahead of it since its Winograd is held in registers (below): 7.64 ms against 13.4 with 16
    channels and 15.5 against 43.6 with 32.
  - The kernels on held weights (`held.h`), raced with the lanes where the driver keeps weights in registers
    (`Target::resident`): the luma and the first two layers in one, `shaders/artcnn_held_head.comp`, the three wide layers
    by the graph's Winograd, then the last two with the enlarged frame, `shaders/artcnn_held_tail.comp`. Five dispatches
    for the graph's nine. Same T4, against the graph: 7.64 → 6.60 ms with 16
    channels, of which 0.8 for the first kernel, 3.4 for the layers and 2.4 for the last one; 15.5 → 13.0 with 32 (1.5, 7.6
    and 4.2). Their sums are in float16.
    Tried on the T4 and dropped: the cells of a wide layer shared between teams of lanes that hold the same weights (3 %
    of the layer), the lanes' kernel with its weights in a uniform buffer (13.7 ms), the first kernel without shared
    memory, each product reading its weight there (the same time with 16 channels, 3.5 ms with 32).
    Tried on an R9700 without its matrices and dropped: the whole network of 16 channels in a single dispatch, about 5.8
    million cycles against 4.5 for the five kernels, an estimate, for the clock rose during the test.
  - The graph also stays for the GTX 10, whose float16 is slow, for Intel, where the kernel would spill its registers,
    and as the reference of the verdict: there, the color difference, its ×2 bilinear resize, the clips and the final
    add run in one pass (`fuse_luma_chroma`, `net_luma_chroma.comp`), 9 dispatches in all.

Each fused kernel is checked against the interpreter on the original graph (lavapipe), and its compiled code is
audited off-card (below). FP8 is retired everywhere: an ONNX with FP8 Q/DQ is refused at load time.

### Lowering recipes

The recipes of the native CUDA path are applied by default on cooperative matrices (`take_lowering_recipes`), with their
own artifacts and autotuner cache key, as a variant that the layer check and the gate judge like any other: 16-byte
stores (`Target::store16`), weights by tiles (`Target::tile_weights`), both bit-identical, and `cN_wino` first on NVIDIA
Ada, the only family an ABBA measured, for each C → C 3 × 3 except at 64 channels (`Target::wino_cn`), where it made
SPAN b8f64 slower. `cN_wino` is not proposed under the strict gate for TemporalFix, whose end-to-end gate it failed.

### Paired float16 products

By default under RADV, tiled and direct convolutions on float16 inputs use paired float16 products with float
sums (`OpFDot2MixAcc32VALVE` from `VK_VALVE_shader_mixed_float_dot_product`, through `GL_EXT_spirv_intrinsics`),
with weights stored by channel pairs at load (`conv_weights_pairs`). ACO turns them into `v_dot2c_f32_f16`.
Measured on an RX 6500 (Mesa 26.2.8, ABBA): DistilDRBA 1080p −13 % alone, −22 % after TemporalFix, SPAN 1080p
−28 %, ArtCNN C4F32 −34 %, gate within 0.1 dB. Winograd keeps float sums. These shaders skip spirv-opt and
spirv-val (`KIRARI_SPIRV_UNCHECKED`); parity runs on lavapipe through the GLSL variant (`…_dot2g_f16`).
`KIRARI_AB_VK_F16_DOT2=0` turns them off, `1` forces the GLSL variant under the AMD proprietary driver (to be
measured on a Radeon 860M under Windows).

### The stages around the networks

Per source frame, on a T4 in 1080p with DistilDRBA ×3, the player spent 3.3 ms outside the networks and the warp, far
more than the bytes read and written cost. What brought it to 1.95 ms:

- the ingestion in one pass (`ingest.comp`): the chroma under 32 × 32 pixels read once, resampled each way in shared
  memory, where it went through two float images of 8 and 16 MB; 0.71 → 0.31 ms, the same sums in the same order;
- the reduction likewise (`resample.comp`), a group rendering up to 32 rows from the source rows it keeps:
  the ingestion to 720p 1.00 → 0.38 ms;
- a copy at equal size, as under CUDA, where a resampling ran: 0.69 → 0.17 ms;
- rows read and written by four elements (`by_fours`), one invocation for four pixels: the pair measurements 0.34 →
  0.15 ms, the instant of RIFE's input 0.11 → 0.07 ms;
- DistilDRBA's pairs kept from one source frame to the next (`DrbaStage::input_of`): one written instead of four;
- the frames left where they are for a motion (`KernelOps::rife_frames`, `io/rife_input.cpp`), as under CUDA. The two
  that made a pair were copied into its input each time, although only the new one is encoded: DistilDRBA's reduction
  reads it in place, 0.28 → 0.03 ms; RIFE's encoders want it in the planes, alone, 0.28 → 0.17 ms. An instant writes the
  one value that the engines read instead of a plane, 0.06 → 0.03 ms.

The clock of the card drops as it works less: these figures understate the gain. Tried and dropped: the ring slot
written by four pixels per invocation (0.18 → 0.28 ms on Turing), the totals of the frame analysis reduced together
(0.29 → 0.38 ms).

### The warp of a created image

Every created image ends with a warp and blend of the two upscaled frames (`warp_blend.glsl`). In Catmull-Rom, the
default, a pixel read 96 halves of the frames and 20 of the motion, one by one. Under a card with float16:

- four halves of a row come in two words of eight bytes, wherever they start; the weights of the row, shifted once onto
  the eight halves of the words, spare the alignment of twelve rows, as in the CUDA warp;
- the points of the motion under a group of 32 × 8 pixels come in once, to shared memory, but with kept poses, whose
  steps along the motion amplify its last bit.

Cards without float16 read by words and compute on floats, bit for bit what they gave. On a T4 at 900 MHz, a 3840 × 2160
ring slot and a motion of 1920 × 1088: 4.80 → 2.94 ms with the motion of the instant (DistilDRBA), 5.26 → 3.41 from the
middle (RIFE), 2.01 → 1.63 and 2.49 → 2.12 in bilinear. Against the reference on noise, 73 dB. For RDNA 4, ACO (Mesa
25.2.8) loads 36 times for a pixel instead of 126; not timed there. Of the 2.9 ms, about 2 read the frames. Tried and
dropped: the frames read by address (no gain), groups of 8 × 8 (4.4 ms) and rows of 128 (3.1 ms).

### Weights kept in registers

For a card without cooperative matrices, the `resident` kernel (`net/conv_resident.h`, `net_conv_resident.glsl`) loads
the weights of a stride-1 convolution once per strip of the image instead of once per tile. A subgroup keeps them in
its registers and hands pairs of input channels from lane to lane, without shared memory or barrier: an AMD card reads
the other lane within the product itself (DPP). 3 × 3 (Winograd F(2,3) on the rows, or the plain products), 3 × 1,
1 × 3 and 1 × 1, as long as 192 registers hold a lane's weights: 64 channels to 64 at most for a 3 × 3.

- Forms: paired float16 products with float sums (`resident`), or packed float16 sums (`resident_f16p`, reduced
  precision). The strict gate only sees the plain products in float sums.
- Compiled for RDNA 2 (ACO, Mesa 26.3.3), 64 → 64 in Winograd: 224 vector registers, nothing spilled, 208 vector
  instructions for two pixels of 16 outputs.
- Mesa 25.2, the one of Ubuntu 24.04, only unrolls a loop whose number of turns is made of constants. With bounds taken
  from the loops around, 8 of 16 forms compiled for RDNA 2 and Vega spilled 18 to 24 KB, up to 22,226 instructions; with
  a test inside instead, they are those of Mesa 26.3 within 4 %. A test checks it in every shader of the engine
  (`net_unrolled_loops_test.cpp`).
- Parity: every form, output count and epilogue against the interpreter; on lavapipe, the lanes meet in shared memory.
  What whole networks lose: "Fidelity of the Winograd and resident kernels".
- **Timed on a T4 without its matrices**, the stand-in for a GTX 16 (NVIDIA 580.82.07, 900 MHz, 1080p): SPAN b8f64
  334.4 → 180.8 ms, b5f48 165.5 → 77.5 ms, gate at 62.9 and 64.2 dB. A 64 → 64 3 × 3 takes 5.8 ms instead of 12.5; a
  1 × 1 of 64 channels loses its duel and keeps its tile. The first opening lasts 1 to 4 s longer.
- **Never timed on an AMD card.** Offered by default under RADV and NVIDIA's driver, where the duel decides; elsewhere
  only with `KIRARI_AB_VK_RESIDENT=1`, until a Radeon 860M shows what AMD's Windows compiler makes of the lane
  exchanges. `=0` turns it off.

### Winograd and strides kept in the registers of a group

For the same cards, the `held_wino_f16p` kernel (`net/conv_held_wino.h`, `net_conv_held_wino.glsl`) computes a
stride-1 3 × 3 by cells of 4 × 2 outputs, 24 products where the plain convolution takes 72, on packed halves. A group of
384 invocations keeps the transformed weights of a share of the layer from its first cell to its last, one point of the
cell to each invocation, and goes down strips two to four cells wide. In each step a row of cells enters shared memory,
the one before is multiplied and the one before that leaves: every invocation multiplies, some also bring the pixels in or
take them out.

A 3 × 3 of stride 2 takes `held_stride_f16p` (`net/conv_held_stride.h`, `held_stride.glsl`): nine products, the weights
from two inputs to eight outputs in each invocation, and strips of four columns. It adds a residual too, as the first
layers of DistilDRBA's blocks need.

- Cuts of the Winograd: at most 96 registers of weights to an invocation (NVIDIA gives each of 384 invocations 170 of
  them), and as many cells across, up to four, as shared memory holds: 44 KB at 192 channels, 47 at 128, 38 at 96 and at
  64, 42 at 48. An invocation makes one pair of outputs, but two at 32 channels and three at 48: 548 → 400 µs a layer
  there.
- Cuts of the strides: a group of one subgroup, whose barriers cost nothing, where it holds the inputs of two packs of
  outputs, otherwise up to five subgroups (`held_stride_cut`).
- Their shaders are not optimised at build time: `spirv-opt` merges the weights into the loop, and NVIDIA's compiler
  then spills them (1.97 ms instead of 0.14 at 192 channels). Nor do they leave a loop over the weights to the drivers:
  NVIDIA's compiler puts them in memory for some cuts, and Mesa 25.2.8 looks for each one behind sixteen branches.
- **Timed on a T4 without its matrices** (NVIDIA 580.82.07, 900 MHz), a layer of RIFE 4.25 at 1080p: 612 → 157 µs at 192
  channels, 313 → 68 at 128, 550 → 118 at 96, 440 → 190 at 64, 775 → 194 at 32; the strides of a new image, 2.30 → 1.32
  ms. SPAN at 1080p, once the duel has chosen, on the player's queue: b8f64 299 → 99 ms, b5f48 84.6 → 48.7 with the
  first form of the Winograd; this one takes 6 and 18 % less. TemporalFix, under the strict gate, keeps its kernels.
- **What a step of the Winograd costs**, 96 channels at 68 × 120 on the T4: of 119 µs, 73 for the products, 27 for the
  pixels that come in, 9 for those that go out and 10 to load the weights. Bringing the pixels in after all the products
  rather than between two parts of them takes 1 to 6 % less. Tried and dropped: invocations of their own for the
  pixels (8 % less at 64 channels, more at the other widths, whose registers spill), and half the inputs for twice the
  outputs in each, which halves the reads of shared memory (no gain).
- Precision: reduced, 78 to 87 dB on a layer of RIFE 4.25. What whole networks lose: "Fidelity of the Winograd and
  resident kernels". A kernel of this kind for the first layer of the encoders was not kept: 0.06 ms less on the T4, for
  1 to 2 dB on RIFE's images.
- Tried and dropped: tiles of 4 × 4 pixels, 36 products for 16 pixels instead of 24 for 8. A quarter fewer products, but
  each of the invocations that bring pixels in has twice as many: 18 to 113 % slower on the T4 in RIFE's layers.
- Parity: every cut and epilogue, odd frames and several images against the interpreter, on lavapipe too.
- **On floats** (`held_wino_float`), for the GeForce GTX 9 and 10, which store float16 without computing it, or at 1/64
  of the speed: the points, the weights and the sums, twice the registers and twice the shared memory, hence half the
  weights in each invocation. The layers stay as close to the reference as the direct kernels. On a T4 without its
  matrices nor its float16, at 900 MHz, against the kernels in tiles: 607 → 390 µs at 192 channels (34 × 60), 309 → 160
  at 128, 592 → 285 at 96, 774 → 432 at 64, 1,788 → 940 at 48 and 836 → 377 at 32 (272 × 480); an image of RIFE 4.25 at
  1080p, 38.1 → 27.2 ms, of RIFE 4.22 lite, 37.4 → 27.5, a new pair of DistilDRBA, 14.8 → 10.9, a window of TemporalFix
  at half size, 17.4 → 14.9. Not timed on a card of that age. Tried and dropped: a cell more across without the place
  that keeps the packs in banks of their own (11 to 23 % slower), twice the invocations to bring the pixels in (10 %
  less at 96 and 192 channels, more elsewhere) or to take them out (no gain). Neither did these forms help elsewhere: a
  kernel of this kind for the 3 × 3 of stride 2 spills (299 against 270 µs for 48 → 96 channels in tiles, 456 against 306
  for 96 → 192), and weights read as floats for RIFE's first layer and end only add to what the memory must give (2.40 →
  2.47 ms and 2.5 → 4.6): the conversions of halves cost little there.
- **One unit in shared memory** instead of two, where two would leave strips a single cell wide: 96 channels and more on
  floats, or 32 KB. The products read it, then a barrier in the middle of the step lets the next pixels in and the sums
  out of the registers. At 96 channels, half of a step went to the pixels, whatever the cells across: 330 → 285 µs with
  two cells, 794 → 541 at 128 channels with three (68 × 120), 406 → 390 at 192. Where two units already hold two cells,
  the second barrier costs as much as the wider strip saves.
- Offered with `resident`, under RADV and NVIDIA's driver, where the duel decides. Counted for RDNA 2 (ACO, Mesa
  25.2.8): nothing spilled in any cut. Intel's compiler spills the Winograd.

### Winograd by lanes

For the same cards, the `lane_wino` kernel (`net/conv_lane_wino.h`, `net_conv_lane_wino.glsl`) computes a stride-1 3 × 3
by tiles of 4 × 4 outputs, 36 products where the plain convolution takes 144, or of 4 × 2, 24 for 72. Each lane of a
subgroup has a tile of its own, and all of them need the same weights at the same time: an AMD card reads them once for
the subgroup, into the registers that its lanes share, and the product takes them from there. The transformed input goes
through shared memory, a third of the points at a time. It also ends SPAN's blocks (`net/conv_gate.h`), like the next
kernel, whose tiles and points it shares (`net/wino_conv.h`, `net_wino_tiles.glsl`).

- Forms: paired float16 products in float sums on tiles of 4 × 4 (`lane_wino`, 8 outputs per lane), or packed float16
  products on tiles of 4 × 2 (`lane_wino_f16p`, 16 outputs, reduced precision), summed in float16 over 16 input
  channels, then in float. Tiles of 4 × 4 lose too much with float16 sums: 59.3 dB on SPAN b5f48 at 1080p with sums of
  eight channels (simulated). Where shared memory cannot hold every input channel, they come in parts. The strict gate
  sees neither form.
- Compiled by ACO (Mesa 26.3.3), 64 → 64, nothing spilled, in vector instructions for 16 pixels: 2,980 on RDNA 2 in
  float sums, against 6,656 for `resident`; 4,049 on RDNA 1, packed. Nothing spills either on a Steam Deck, on Vega and
  on the Ryzen chips that hold one.
- Two to four of an AMD card's compute units share 32 KB of instruction cache. The stages and the gate are therefore
  loops, whose code serves several times: a group inside the image runs through 16 to 22 KB of code, 19 to 28 with the
  gate, against 30 to 36 and 44 to 56 unrolled.
- Vega has subgroups of 64 only, which RADV lets no pipeline require: a device with a single size is not asked for it
  (`compute/caps.cpp`).
- Parity: every form, tile, epilogue and frame that no group fills against the interpreter; on lavapipe, on the lanes of
  the group, and on real subgroups of 16.
- **Never timed on a card.** Offered by default under RADV, where each large layer times it against the known kernel and
  `resident`, and keeps the fastest; elsewhere only with `KIRARI_AB_VK_LANE_WINO=1`. `=0` turns it off.

### Winograd on cooperative matrices

On matrices of 16 × 16 × 16 in subgroups of 32 (RDNA 3 and 4, GeForce RTX), the `matrix_wino` kernel
(`net/conv_matrix_wino.h`, `net_conv_matrix_wino.glsl`) computes a stride-1 3 × 3 by tiles of 4 × 4 outputs: 36 products
where the plain convolution takes 144. A group covers 16 tiles side by side and every output channel, so that the
transformed input is shared through shared memory and written nowhere else. It also ends SPAN's blocks
(`net/conv_gate.h`): the 1 × 1, its tanh and the product with the residual run in the same dispatch, on outputs that stay
in shared memory, as `cN_wino` does; the network then reads and writes a fifth less.

- The sums are matrices of outputs by pixels: each lane then takes eight channels of one pixel, what the tensor stores
  side by side. On RDNA 4 under RADV it finds them in its registers (`COLUMNS_HELD`); elsewhere a store by columns
  hands them over through shared memory.
- Forms: float sums (`matrix_wino`) or float16 sums (`matrix_wino_acc16`), tiles of 4 × 4 outputs or 4 × 2. On an R9700
  the float16 sums take 8 to 15 % less, and go first there.
- Shared memory decides how many groups a compute unit runs at once. Holding the transformed input one row point at a
  time (`SPLIT`) and the outputs that go to the gate two rows at a time, a group of 64 channels takes 12 KB, 16 with the
  gate, instead of 24 and 32: 108 rows in 32.4 µs instead of 35.8 on an R9700, 43.9 instead of 49.7 with the gate. At
  48 channels without a gate the added barrier costs 2 to 7 % more than it saves: that layer keeps both row points.
- A layer with more inputs than outputs also takes them a part at a time (`PARTS`), as many as it has outputs: GMFSS's
  128 → 64 needs 12 KB instead of 49 and 192 registers instead of 256, hence eight groups at once instead of two, and
  its 256 → 128 and 384 → 192 enter the list. A group that would still take more than 32 KB leaves the first place to
  the tiles of 4 × 2.
- On a small image, several groups share the output channels of the same tiles (`TEAMS`, `matrix_wino_teams`): with
  192 channels at 34 × 60, 18 groups of 12 subgroups left most of the card idle. Each group transforms the whole input
  again, so more of them soon cost more than they save. On an L4 at 900 MHz, in microseconds, by 1, 2, 3, 4 and 6
  groups: 137, 84, 95, 106 and 117 for that layer; 106, 77 and 88 by 1, 2 and 4 for 128 channels; at 136 × 240, 64
  channels only lose, 142 to 161. The estimate of `matrix_wino_teams` finds the best of the last two, and three groups
  instead of two for the first. Not yet timed on a Radeon, where the duel of the first opening still compares the layer with the direct kernels.
- It runs by bands of rows ("In waves", below), its gate included, and so do the first layer of SPAN and its closing
  1 × 1 (`net_conv_ends_columns.comp`, `net/conv_ends.h`), without shared memory or barrier: a subgroup for sixteen
  outputs, sixteen pixels at a time. The image goes straight to its three planes.
- Points 0, ∞, ±√½ and ±√2, whose squares are powers of two: most sums of the input transform are then exact in
  float16. In SPAN b5f48, others lose more: ±1 and ±2, 3.0 dB; ±½ and ±1, 1.8; ±⅝ and ±1¼, 2.0; ±¾ and ±1⅜, 3.5.
- Parity: every form, tile, epilogue and frame that no group fills against the interpreter; on lavapipe, the products
  are written out. The strict gate never sees it.
- On an R9700 (RADV, Mesa 26.3.3), 64 → 64 at 540 × 960 takes 233 µs with float16 sums, 300 with float ones. Of those
  300, the input transform takes about 80, the products 75 to 95, the values that they read from shared memory 50, the
  weights 15, and the outputs the rest; a tensor that stays in the cache saves 15. ACO's cycles announce 125 µs: they
  leave out the width of the loads. A subgroup that keeps two tiles of 16 outputs, to read the values half as often,
  loses 7 to 40 %.
- **Matrices in shared memory.** RADV reads shared memory eight bytes to a lane at a time (its 128-bit loads are slow).
  Two such reads of a pixel's sixteen bytes make the 32 lanes meet in half of the banks: a compute unit of an R9700 takes
  15 cycles for a matrix, 4 when the first halves of the 32 lines come before the last ones. A product takes 16 cycles of
  each of its two vector units. Under `COLUMNS_HELD` the lanes read their own lines in that order
  (`net_matrix_columns.glsl`, `kernels/glsl/gmflow_columns.glsl`). Isolated kernels at 3.1 GHz, in microseconds: 64 → 64
  at 384 × 640, 97 → 83; 128 → 128 at 192 × 320, 82 → 68; 192 → 192 at 96 × 160, 71 → 55; GMFlow's dense network, 295 →
  225; its attention, 63 → 52. A pair of GMFSS Fortuna Union at 720p goes from 10.3 to 9.2 ms, a created image from 8.7
  to 7.9. Two or four groups in one, to share the reads of the weights, lose 24 and 40 %.
- **Tried and dropped**: two groups for the output channels of 128 → 128 at 192 × 320, 92 → 80 µs alone on the R9700,
  but slower on each of the eight such layers of GMFSS's grid when both are timed in turn at 1.73 GHz. An invocation
  that keeps its window between the stages of `SPLIT`, 36 reads for 16 pixels instead of 84: 283 and 279 µs for 64 → 64
  at 540 × 960, 231 and 247 for 128 → 128 at 270 × 480.
- **On NVIDIA cards it loses to `cN_wino`**, at 900 MHz and 540 × 960: 64 → 64 in 2.64 ms against 2.96 here on a T4, 1.05
  against 1.14 on an L4; 48 → 48 in 1.69 against 1.93, and 0.56 against 0.74. Each group reads its weights again, 0.8 to
  1.2 KB per pixel. Only SPAN's first layer gains (12 → 64 on an L4: 0.54 ms, 0.39 here), and the whole network does not.
- On the same R9700, SPAN at 1080p as the player builds it: Sharp1 Performance 7.5 → 3.6 ms, Sharp1 Balanced
  9.1 → 7.6, against the earlier form of this kernel, which took whole images. Sharp1 Performance in waves of float16
  sums keeps 52.4 dB on the harsh drawing: the gate turns the first half of the layers to float sums, 57.1 dB.
- Offered by default under RADV, where the duel decides; elsewhere only with `KIRARI_AB_VK_MATRIX_WINO=1`, until a Radeon
  860M shows what AMD's Windows compiler makes of it. `=0` turns it off.

### Windows of the input on matrices

What `matrix_wino` leaves goes to the `window` kernel (`net/conv_window.h`, `net_conv_window_f16.comp`), on the same
matrices and by the same columns of pixels: strides of 2, and inputs too wide for its shared memory. A group copies the
window that 4 or 8 rows of 16 pixels read, some of its channels at a time, and multiplies it by the weights of every
output channel. It joins the duel of each large layer.
A small image makes fewer groups than the card has units, and the others would wait: several groups then share the output
channels, enough of them for two to each unit (`WindowShape::parts`).

NVIDIA's cards take these windows too, without `matrix_wino`, which never won there: on an L4 at 900 MHz they keep 27 of
the GridNet's 44 Convs at 1080p, its Convs with stride 2 and the wide ones first (384 → 192: 3.10 → 1.07 ms). The
GridNet goes from 46.3 to 36.3 ms, the created image of Fortuna Union from 52.0 to 42.2 ms.

The 4 × 4 ConvTransposes with stride 2 that enlarge GMFSS's image become Convs with their DepthToSpace
(`lower::transposes_as_convs`), of which more than half the weights are zeros. The variant `enlarge` leaves them out and
writes the enlarged image in place, without a duel: 0.30 to 0.45 ms each at 1080p on an R9700.

The last two Convs of the GridNet, a DepthToSpace between them, are linear together: they become one 5 × 5 from 64 to
12 channels on the small grid (`lower/pass_join.cpp`), with weights of their own for the outermost pixels. An eighth of
the products, and no tensor in between: 3.93 → 0.49 ms on the same card.

The GridNet has parallel branches. Its layers are recorded two by two (`lower::pair_branches`), and Convs that follow
each other without reading one another keep tensors apart (`lower::convs_side_by_side`): the recorder then puts no
barrier between them, 23 fewer for its 44 layers, for 24 MB more at 720p. On a T4 at 900 MHz a created image goes from
44.9 to 44.5 ms: its layers are long beside a barrier. Not timed on a Radeon, like the parts of the inputs above.

With the first three, a created image of Fortuna Union goes from 21.5 to 14.1 ms at 1080p on that card, and a pair from 26.2
to 24.4 ms with GMFlow's local matching (`[.gmfss_fusion_bench]`, `[.gmfss_pair_bench]`).

### Products of eight rows (Intel)

Intel's matrix units (XMX) multiply eight rows at a time: tiles of 8 × 16 × 16 on Arc B and Lunar Lake, of 8 × 8 × 16
on Arc A. The `coopmat_m8` variant (`net/conv_m8.h`, `net_conv_m8.glsl`) is a plain convolution written for them. A
group is one subgroup and each of its lanes a pixel per row; the sums stay in float in its registers, from the first
product to the activation, with no shared memory and no barrier.

- Settings: rows of pixels by outputs, 2 × 32, 1 × 64 or 4 × 16, that is 64 sums per lane at most.
- The weights are in memory in the order in which the lanes hold the matrix: a read is the operand, with nothing to move.
- The first step of the convolution is outside its loop. Since Mesa 26.1, Arc B and Lunar Lake have a compiler of
  their own (Jay), and sums that enter a loop as zeros were moved at every step.
- Compiled without a card by Mesa 26.3.3, 64 → 64: nothing spilled in any setting on Arc A, Arc B and Lunar Lake, with
  either compiler. The first setting has 790 instructions on Arc B and 648 on Arc A; that of the variant's former kernel
  had 3,376 on Arc B, with 6 registers spilled (155 by the former compiler), and none for Arc A.
- Parity: every setting and epilogue, windows, strides, dilations and frames that no group fills against the
  interpreter, for 8 and 16 lanes; on lavapipe, the products are written out.
- **Never run nor timed on an Intel card.** Offered by default under Mesa's driver, where each large layer compares its
  output with the direct kernel's, then times both; elsewhere only with `KIRARI_AB_VK_MATRIX_M8=1`. `=0` turns it off.

### Apple Silicon, through KosmicKrisp

The Mac package ships Mesa's KosmicKrisp, a Vulkan 1.4 driver above Metal 4: M1 and later, macOS 26 at least, no MoltenVK
and no Intel Mac. The engine is the Vulkan one, without cooperative matrices (KosmicKrisp has none) and on a single queue,
which the player shares with libplacebo under its lock. **No Mac has run it yet**: the hosted CI machines have no Metal 4,
so everything below is compiled, not timed.

- **Patches of the driver** (`tools/deps/mesa`), applied to the pinned Mesa:
  - `0001-unroll-loops`: KosmicKrisp unrolled nothing, and Metal received the loops of our kernels with their sums in an
    array read by a computed index, which lives in memory. 109 of the 119 pipelines of playback were in that case; four
    are left, each over a table of 4 to 16 values;
  - `0002-hdr10-layers`: the layer only asked for extended range on float formats, so an HDR10 swapchain in 10 bits stayed
    SDR, and its metadata had the scale of float pictures;
  - `0003-read-only-buffers`: weights and inputs, read-only, are no longer read as `coherent`.
- **Kernels**: float16 and float32 multiply-adds go at the same rate, so the paired products take their sums in float32;
  subgroups are always 32 wide. The duel gets the weights kept in registers, with a ceiling of 48 words per lane, and the
  Winograd in the registers of a group, with 32; it times them on the Mac itself, per chip (`stable_key` includes its
  name: every chip has the same device identifier). These ceilings come from Apple's own compiler, which produces the
  code of an M1 or an M4 Pro without having either (`tools/vk/metal_registers.py`): **128 registers of 32 bits per lane on
  an M1, 96 on an M4**. 48 resident words spill at most 16 bytes on the first and 160 to 320 on the second, 64 and 72
  spill up to 370 and 620; the Winograd by lanes spilled 530 to 1,100 on both and took up to ten seconds to compile: it is
  not offered there. What a spill costs on an M4, whose registers and memory share one cache, only the duel will tell.
- **Decoding** goes through VideoToolbox, copied to host memory.
- **HDR**: the headroom macOS gives follows the brightness slider; the peak of the grade follows it by eighths of a stop
  (`headroom_step`).

`tools/vk/kosmickrisp_null.sh` builds this same driver on a null device, on Linux too: it takes every pipeline as an "Apple
M4 Pro" would and writes its Metal source; nothing runs. `tools/ci/check-msl.sh`, in `release-macos.yml`, compiles these
sources with Apple's compiler down to the machine code of an M1 and of an M4 Pro, and leaves the registers and spills of
each in the `metal-registers` artifact.

`release.yml` builds the Mac package beside the two others and publishes it as a beta (`kirari-macos-arm64-beta.dmg` and
`.zip`, both in the signed manifest); its failure does not hold back Linux and Windows. The quick release skips the
shader check and the tests; on both paths, `tools/release/smoke-macos.sh` checks the app's files, signature and
libraries, then starts it for `--version` and `--help`.

### Fidelity of the Winograd and resident kernels

Whole SPAN against its float twin, in dB, with the kernel on every layer that can take it, on the gate's drawing at
512 × 256 (lavapipe). A smaller picture does not hold the four zones of that drawing: at 256 × 128, the same kernels
gave 66 to 70 dB. The gate asks for 60, and for 55 in waves.

| | V3.1 Balanced | V3.1 Performance | Sharp1 Balanced | Sharp1 Performance |
|---|---|---|---|---|
| Reference kernels | 76.0 | 75.7 | 74.9 | 69.6 |
| `resident` | 66.3 | 70.1 | 67.4 | 64.4 |
| `resident_f16p` | 62.1 | 62.2 | 62.3 | 55.4 |
| `held_wino_f16p` | 64.7 | 61.5 | 63.3 | 51.2 |
| `lane_wino` | 63.1 | 62.0 | 62.3 | 53.8 |
| `lane_wino_f16p` | 62.7 | 61.3 | 62.1 | 52.8 |
| `matrix_wino` | 62.9 | 62.0 | 62.1 | 53.9 |
| `matrix_wino_acc16` | 60.4 | 59.1 | 59.4 | 50.5 |
| `relay` with `block_end` | 66.2 | 64.6 | 65.4 | 55.6 |
| the same, with `from_image`, `joined` and the image by `relay` | 66.0 | 64.6 | 65.0 | 55.4 |

Sharp1 Performance loses most of it in its first layers. The gate gives them back: with `matrix_wino`, 56.7 dB once the
first five of its seventeen layers have their known kernel again, 64.0 with nine, which it keeps.

That drawing is harsher than pictures. On an L4, the network in waves against its float twin, 1080p shown in 4K: 70.6 to
74.8 dB on four drawings for Sharp1 Performance and 72.0 to 75.0 for V3.1 Performance, 80 or more on a dark scene, 66.4
and 68.4 on dense synthetic lines, where the worst value is off by 1.9 levels out of 255 and one in a thousand by more
than one. The worst square of 64 pixels keeps 62.6 dB. Hence the 55 dB asked for in waves, and 57.9 dB is what Sharp1
Performance has there on the gate's drawing at 1080p.

### Weights kept in registers, on cooperative matrices

Under NVIDIA's driver, on matrices of 16 × 16 × 16 in subgroups of 32, a group loads its share of a layer's weights once,
then goes down its share of the image, a row per step. Its subgroups keep the weights and the sums of the unfinished rows
in their registers; the input comes to shared memory one step ahead, and one barrier ends the step. Two kernels:

- `matrix_resident` (`net/conv_resident_matrix.h`): the plain products, for kernels up to 5 × 5 and strides 1 and 2. How a
  group shares the columns and the channels is the best cut measured on an L4 for the layers of our networks;
- `wino_resident` (`net/conv_resident_wino.h`): Winograd F(2 × 2, 3 × 3) for a 3 × 3 of stride 1, 16 products for four
  pixels instead of 36. Not at 192 channels and more, where the plain products are as fast and more precise.

On the small images of the interpolation networks, a quarter of such a layer goes by before its first product: the weights
of a whole share come from the L2, at some 680 bytes a cycle for all the units of an L4. `held_sums`
(`net/conv_held_sums.h`), for a 3 × 3 of stride 1 or 2, does the reverse: its subgroups keep the sums of a few rows from
the first inputs to the last, and sixteen inputs at a time, the weights go through their registers and the image through
shared memory. Four subgroups per tile of outputs multiply, two bring the image, and counts in shared memory replace the
barriers. On an L4 at 900 MHz, the layers of DistilDRBA's blocks at 1080p take 19.7 µs instead of 27.6 (192 channels,
30 × 17), 23.6 instead of 35.8 (128, 60 × 34) and 41 instead of 51 (96, 120 × 68, against Winograd). A cooperative matrix
that lives from one turn of a loop to the next, or comes out of a branch, is copied by NVIDIA's compiler as soon as it is
read, which waits for the memory: the kernel keeps the raw `uvec4` and makes the matrix where it multiplies.

A third one makes a whole separable layer in one launch (`net/conv_separable.h`): a 3 × 3 per channel, the 1 × 1 that
reads it, their residual and their LeakyRelu, up to 64 channels, as in TemporalFix's blocks. Each of its subgroups works
alone, without shared memory: the driver's lanes hold known values of a matrix (`device/matrix_lanes.h`), so that they
give the sums of the 3 × 3 to the product, and store its own, from their registers. It adds up in float16 as under CUDA:
a layer takes it when the 1 × 1 may do so, which the strict gate refuses. It reaches its buffers by address: NVIDIA's
driver checks the bounds of every access through a binding, four instructions each time. On an L4, the layers of 64
channels take 0.038 ms instead of 0.100 at 120 × 68, those of 48 channels 0.071 instead of 0.200 at 240 × 135, where
CUDA takes 0.065; 0.087 and 0.197 on a T4. Eight groups per compute unit are the best number on the L4, or within
0.2 µs of it, from 60 × 34 to 240 × 136. RADV on RDNA 4 has its own (`net_conv_separable_columns.comp`), where a lane
computes the 3 × 3 of the eight channels that it holds of each matrix.

What the first two give up, and where they run:

- Forms: float sums, or float16 sums (`_acc16`, reduced precision). `matrix_resident` in float sums makes the products and
  the sums of the known matrix kernel, and is the only one that the strict gate sees. `wino_resident` rounds its
  transforms in float16: 4 to 9 dB on a block of RIFE, which keeps 76 dB or more.
- An RTX 20 multiplies matrices of 8 inputs instead, twice as many (`net/matrix_form.h`), in the same time and with the
  same bits. One run on a T4 gave a few wrong values with products of 16 inputs; the next thirty gave none in either form.
- Parity: every form, sharing and epilogue against the interpreter; on lavapipe, the products are written out.
- Offered by default under NVIDIA's driver, where the duel decides; elsewhere only with `KIRARI_AB_VK_MATRIX_RESIDENT=1`.
  `=0` turns them off.

### SPAN with its weights in registers

On a GeForce RTX, the kernels of the whole network do what CUDA's do ([`cuda-kernels.md`](cuda-kernels.md), "SPAN's
resident Winograd"), one group for each of the card's units, whose eight subgroups keep every weight of the layer in
their registers. For the blocks (`net/conv_relay.h`):

- `relay` (`net_conv_relay.comp`), the 3 × 3 from 64 or 48 channels to as many: Winograd F(4, 3) down the columns and
  F(2, 3) along the rows, 24 products for eight pixels instead of 72. A core of the unit runs two subgroups and has one
  matrix unit: one multiplies while the other moves pixels and sums, then they change over. Vulkan gives a group 48 KB
  of shared memory, half of what CUDA's kernel takes, hence two tiles at a time instead of three;
- `block_end` (`net_conv_block_end.comp`), the 1 × 1, its tanh and the product with the residual, without shared memory
  or barrier: what a segment of eight pixels reads is asked for one segment ahead;
- `relay_end` (`KIRARI_RELAY_GATE`, `net_relay_gate.glsl`, `net/relay_end.h`), both in one launch at 48 channels: the
  last 3 × 3 of a block, then its gate, on the pixels that the subgroup has just summed and that never go through
  memory. The gate's own weights stay in the registers too. 0.111 → 0.087 ms for 108 rows on an L4 at 900 MHz. At 64
  channels the two do not fit in the registers, and stay apart.

How many products a subgroup does before the pixels come and after they leave decides how long it waits for the other
one: found by trial for each form (`FORE_FIRST`, `BACK_LAST`), 9 % on the 3 × 3 at 48 channels.

For the layers around them, in float sums, where most of the noise of the image came from (`net/conv_ends.h`):

- `from_image` and `joined` (`net_conv_ends.comp`), the 3 × 3 that opens the network and the 1 × 1 that closes it over
  four tensors, without shared memory or barrier either. Each does the work of the node before it as well, SpaceToDepth
  or Concat, and reads the image itself: the opening is linear, so that its share of the closing is again a 3 × 3 of
  the image, four to five times smaller than its output;
- the image, by `relay` too (`KIRARI_RELAY_PLANES`): 48 outputs, which it writes at their places in the three planes.

**The order of the accesses to shared memory.** The card serves sixteen lanes at a time, from sixteen banks of eight
bytes. Each half of a subgroup therefore finds its sixteen banks at every access, which gaps between the arrays and a
permutation of the lanes give: 2 to 5 % on the blocks.

**No loop is left to the driver.** NVIDIA's compiler puts in memory any array read at a place it does not know, and keeps
a loop around the products when its body is long: every weight then leaves the registers, and the layer takes six times
as long. `spirv-opt` therefore unrolls all of it first (`KIRARI_SPIRV_UNROLLED`, `cmake/KirariSpirv.cmake`), and
`net_conv_relay_test.cpp` refuses a module where a loop or such a read remains.

**In place.** A layer that adds a residual writes its output where that residual was, when nothing reads it afterwards
(`net/in_place.h`): a residual block holds two tensors, not three, and writes lines that are already in the cache. On an
R9700 (last cache of 64 MB), eight layers of 64 channels at 384 × 640 in residual blocks, alone: 124 → 96 µs a layer.
In GMFSS at 720p, at 1.73 GHz, much less: the grid's dispatches 5.62 → 5.37 ms, a created image 6.17 → 6.07, one pass
each, and a first pair of passes beside a playing video gave 5.81 → 5.65 and 6.36 → 6.38.

**In waves.** Layer after layer, a whole image has left the cache of the card by the time the next layer reads it. A band
of rows may instead go through all the blocks before the next one does (`net/waves.h`, `net/wave_program.h`), the
tensors between them in rings of a few rows. What a kernel gains by it does not show on one layer: in waves, every layer
that has a kernel by bands takes it, whatever its duel said. A duel has no way to time a kernel of two nodes either.
Vulkan does not give the size of the cache: when a network is built, the backend times it whole, whole again with
`from_image` and `joined`, then in 3 to 12 waves, and keeps the simplest within a hundredth of the fastest
(`tune/wave_choice.h`). The end-to-end gate judges it against the first; if it refuses it, layers go back to the
kernels of the first, a quarter of them more each time, from the input on, once float sums where they had float16 ones
are not enough. The log gives each time.

GMFSS's GridNet has nothing to gain by them on an R9700 (RADV, Mesa 26.3.3). Its layers put in runs of the same size,
every run in waves and its residuals in the rings: at 720 lines, 5.79 ms in one wave, 6.73 in three, against 5.70 in the
order of its branches; at 1080 lines, 9.94 and 9.73 against 10.34, one pass each. Without any barrier between the
layers, a wrong image but the least time that an order may reach, the grid takes 4.88 ms at 720 lines, whatever the
waves: memory is not what bounds it. Dropped.

- Forms: float16 sums, reduced precision; the strict gate never sees them. What whole networks lose: "Fidelity of the
  Winograd and resident kernels".
- Parity: every width, edge, epilogue and band against the interpreter, the rows of a ring against those of a whole
  image, to the bit; on lavapipe, the products are written out (`net/matrix_form.h`).
- Measured at 900 MHz, a whole network at 1080p, each time twice in opposite orders. On an L4 (AD104, driver 580.82.07):
  6.8 ms in four waves for V3.1 and Sharp1 Performance, where the kernels known before take 16.6 and CUDA's 6.9;
  14.8 ms in five for b8f64, against 26.6 and 14.1. On a T4, layer after layer, 27.4 ms for b8f64 and 12.4 for b5f48,
  against 59.5 and 31.6, and 24.7 and 10.7 for CUDA. There the memory sets the pace (as fast at 1,200 MHz as at 900):
  `relay_end` takes 14.9 to 12.6 ms, and groups that go down neighbouring columns side by side
  (`net_relay_tiles.glsl`) 2 % more. Tried there without gain: the groups of every other layer going back up, and other
  turns between the two teams. `relay_end` at 64 channels, its last weights read again for each tile, spills its registers
  and takes 19 % more.
- Offered by default on every GeForce RTX under NVIDIA's driver, where the duel decides, `KIRARI_AB_VK_RELAY=0` turns
  them off. On an RTX 20, in products of eight inputs: those of sixteen give wrong values there.

### Reduced precision, announced

A precision the backend gives up for speed is said on screen and in the log when a network loads
(`gpu::PrecisionNotice`, `src/app/play/ui/chain_notices.cpp`), with the error that it adds against the float twin and
its gain, each written "not measured" when it is not. The screen keeps quiet only for a loss measured at 60 dB or more (the
log still says it). What is announced:

- float16 sums (`low_precision`, `tune/autotune.h`), as before;
- the float-sum forms of `cN_wino` (`c<C>_wino_f32`): their transformed weights and input transform round in
  float16 before the float sums. The strict gate keeps them (its 0.5 dB rule judges them end to end), but their
  loss is announced (`announced_precision`). A form with an input transform in float is still to be measured;
- the pieces of fused RIFE, DistilDRBA and TemporalFix, merged (`merge_notices`): layers added up, the worst loss,
  the smallest gain;
- ArtCNN by the graph, a float32 network in its file, computed in float16 (`demote_to_half`): neither its loss against
  float32 nor its gain is measured (its own kernel measures its loss); in float32 there is neither float16 nor
  cooperative matrices (18.8 ms per 3 × 3 at 1080p on an RTX 4070 Ti). Kept (audit 5, G04): at that time per
  convolution, the float32 network cannot follow a 24 fps source, so float16 is the only form that plays.

The gain comes from the autotuner's timings when it measured this card, otherwise from the preset table: the
times the table recorded relative to each layer's fastest rank, on the table's card, said as "on the reference
card". A choice from the user's cache has no gain.

DistilDRBA sums in float16 only when the Precision list is not on "Quality · FP32": in block 2 on a card with matrices
(0.02 dB against the float interpreter, window 0.998 → 0.930 ms, RTX 4070 Ti, 1080p), everywhere on a card whose kernels
hold their weights. The fixed part of each DistilDRBA block head (`net/head_split.h`) is a float16 tensor added
to the rest: one more float16 rounding of the size of an activation's storage, not measured; keeping it in float needs a
float input to the fused engine, to measure on the card first.

### Diagnostics

- `--profile-dispatches`: time per dispatch in the log, and the steps of RIFE, DistilDRBA and GMFSS in the GPU profile.
  Not in ordinary playback: on an R9700 the timestamps of the steps take a new image of DistilDRBA from 1.4 to 2.4 ms
  at 1080p, and one of RIFE 4.25 from 3.1 to 3.7.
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

A card's governor sees a video's load as light: an R9700 under RADV goes down from 2.8 to 1.7 GHz ten seconds into
GMFSS AnimeRun at 720p, whether the card or the processor decodes. While interpolation in motion runs short of it, the
player asks amdgpu for the card's steady clock (`core/clock_hold.h`, `player/card_clock.h`: 2.2 GHz there), and gives it
back on still shots. Over the same minute, one run of each, nothing presented: 95.5 then 105.2 frames per second in
motion, a pair at p95 in 19.5 then 12.0 ms, 123 then 193 W on average, 46 then 48 W on held drawings. Held all along, it
takes 149 W on them. "Raise the card's clock in motion" (Video > General > Advanced) turns it off. Discrete Radeons under
Linux only.
Tried and dropped: the clock held for 0.3 to 2.4 s at a time, then given back, for the governor often goes to 2.7 GHz
once free. Over the same 20 s of the whole chain, GMFSS at 720p, SPAN and TemporalFix: 5 % more clock on average, 74.0
new images per second against 74.9; a first pass of another form had given 77.9 against 75.1.
Auto's margin at 3 % instead of 10 % (`FreeRate::kMargin`), same 20 s in the order A B B A: 74.5 and 77.9 new images per
second against 75.0 and 74.1, within the scatter of a pass; the margin stays.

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
  - `KIRARI_AB_VK_RESIDENT` (Fallback): see "Weights kept in registers". Judged by 2027-02-28 on an ABBA on an RX 6500
    (SPAN b8f64 at 1080p) and on the log of a first opening on a Radeon 860M without its matrices;
  - `KIRARI_AB_VK_ARTCNN` (Fallback): ArtCNN by the graph with `0`, by its own kernel with `1`, instead of the faster
    one on the card ("Fused networks"); until 2027-02-28;
  - `KIRARI_AB_VK_LANE_WINO` (Fallback): see "Winograd by lanes". Judged by 2027-02-28 on an ABBA on an RX 6500 (SPAN
    b8f64 at 1080p);
  - `KIRARI_AB_VK_MATRIX_WINO` (Fallback): see "Winograd on cooperative matrices". Judged by 2027-02-28 on an ABBA on a
    Radeon 860M (SPAN b8f64 at 1080p);
  - `KIRARI_AB_VK_MATRIX_RESIDENT` (Fallback): see "Weights kept in registers, on cooperative matrices". Judged by
    2027-02-28 on an ABBA under Vulkan on an RTX 4070 Ti (RIFE 4.25 at 1080p);
  - `KIRARI_AB_VK_MATRIX_M8` (Fallback): see "Products of eight rows (Intel)". Judged by 2027-03-31 on the log of a
    first opening on an Arc or a Lunar Lake under Mesa: what each layer chose, and in how long;
  - `KIRARI_AB_VK_RELAY` (Fallback): see "SPAN with its weights in registers". Judged by 2027-02-28 on an ABBA on an
    RTX 4070 Ti (SPAN b8f64 at 1080p, under Vulkan);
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
