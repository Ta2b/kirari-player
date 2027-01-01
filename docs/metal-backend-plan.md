# Apple Silicon / Metal Backend Architecture Plan

## 1. Current State on macOS

Today Kirari runs on Apple Silicon through Mesa's **KosmicKrisp** Vulkan 1.4 driver layered over Metal 4 (M1 and newer, macOS 26+). The existing setup has four structural ceilings:

1. **No cooperative matrices**: KosmicKrisp does not expose `VK_KHR_cooperative_matrix`, so all networks fall back to scalar/packed FP16 or `dot2`/lane-Winograd kernels.
2. **Low register budget under MSL translation**: Apple's Metal compiler caps lanes at **128 × 32-bit registers on M1** and **96 × 32-bit registers on M4**, causing spills on wider resident Winograd kernels translated from SPIR-V (`tools/vk/metal_registers.py`).
3. **Single-queue serialization**: KosmicKrisp shares a single queue with `libplacebo` under a lock, preventing compute/display overlap.
4. **Translation overhead**: GLSL → SPIR-V → NIR → MSL → AIR adds compile-time latency and blocks direct use of Metal-native primitives (`simdgroup_multiply_accumulate`, `MTLIndirectCommandBuffer`, Metal 4 Tensor Ops, and zero-copy `CVMetalTextureCache`).

## 2. Architectural Options Compared

| Option | Peak Perf (M1–M4) | Latency / Frame Pacing | Zero-Copy Video | Dev Cost | Maintainability |
|---|---|---|---|---|---|
| KosmicKrisp only (current) | Low–Medium (no matrix ops) | Single queue, translation overhead | Extra copies | Done | High (reuses Vulkan) |
| Pure CoreML / ANE | High on static convs | High dispatch overhead, poor fusion | IOSurface ok | Medium | Low (opaque compiler, no custom warp/splat) |
| Hybrid KosmicKrisp + Metal | Medium | Split-API sync barriers | Partial | High | Low (two graphics contexts) |
| **100% Native Metal 3/4 (`src/gpu/metal`)** | **Highest** | **Lowest (ICB + unified memory)** | **Native (`CVMetalTextureCache`)** | High | **High (clean `Backend` plugin)** |

### Decision: 100% Native Metal 3/4 (`kirari_backend_metal`)

A pure native Metal backend gives the highest performance ceiling and cleanest architecture:

- **No CoreML/ANE in the hot path** for RIFE, DistilDRBA, TemporalFix, or SPAN: those models rely heavily on custom fused entry/glue/warp/splat/blend kernels where GPU↔ANE sync latency outweighs ANE throughput.
- **Optional CoreML/ANE sidecar (benchmark-gated only)** solely for static, heavy, latency-tolerant subgraphs (for example GMFlow's transformer backbone) if measured faster than Metal 4 Tensor Ops on target Apple Silicon chips.

## 3. Core Technical Design

### 3.1 Device, Queue, and Zero-Copy Ingest
- Share `MTLDevice` and `MTLCommandQueue` directly with `libplacebo` (`pl_metal`), avoiding cross-API barriers.
- Ingest decoded `CVPixelBuffer` frames from VideoToolbox via `CVMetalTextureCacheCreateTextureFromImage` with **zero copies** in Apple unified memory (`MTLStorageModeShared` / `MTLStorageModePrivate`).
- Use **resident ring buffers** (`MTLHeap` + hazard tracking disabled for explicitly ordered passes) matching the CUDA L2-ring design.

### 3.2 Compute & Matrix Architecture
- **M1–M3 (Metal 3)**: Native `simdgroup_half8x8` (`simdgroup_multiply_accumulate`) for 16×16/32×32 fused conv, Winograd, and attention tiles — staying strictly under **96–128 32-bit registers per thread** (verified offline via `xcrun metal` and `tools/vk/metal_registers.py` with **0 spills**).
- **M4/M5 (Metal 4)**: Native `MTL4` Tensor Ops / cooperative tensor paths for 16×16×16 FP16 and INT8 MMA where available.
- **Portable fast math**: `fast::exp2`, `fast::rsqrt`, `half` packing, `fma`, and threadgroup memory tiling (`threadgroup` bank-conflict-padded tiles) for GMFlow global/local/MLP attention.
- **Dynamic INT8**: Per-tile dynamic quantization in registers + `threadgroup` memory paired with pre-quantized per-channel INT8 weights, halving weight bandwidth on unified memory (especially beneficial for M1/M2/M3 base chips with 68–100 GB/s bandwidth).

### 3.3 Graph Replay (`MTLIndirectCommandBuffer` — Metal CUDA Graphs)
- Implement the Metal equivalent of CUDA Graphs (`src/gpu/nvidia/sched/graphs.{h,cpp}`) and Vulkan `Recording` (`src/gpu/vulkan/compute/recording.h`) using **`MTLIndirectCommandBuffer` (ICB)** for compute encoders.
- Encode each static network pass (encoder, block 0..N, fusion, head) once per resolution/model shape, swapping only ring buffer addresses and scalar timestamp parameters per frame.
- Use `MTLEvent` / `MTLSharedEvent` (Metal equivalent of Vulkan timeline semaphores) for pipelined frame pacing and display synchronization.

## 4. Phased Implementation Roadmap

1. **Skeleton & Build (`src/gpu/metal`, `kirari_backend_metal`)**:
   - Implement `Backend` interface, `MTLDevice`/`MTLCommandQueue` interop with `libplacebo`, `MTLSharedEvent` sync, and zero-copy `CVMetalTextureCache` ingest.
   - Add offline Metal shader compilation and register/spill reporting in CI (`release-macos.yml`).
2. **Core Primitives & Graph Runner**:
   - Build `MTLIndirectCommandBuffer` graph capture/replay, `MTLHeap` arena/ring allocator, and `simdgroup_half8x8` gemm/conv + Winograd F(2×2, 3×3) kernels.
   - Port frame analysis (`frame_stats`), ingest, deband, and warp/blend kernels.
3. **Models (by priority / realtime viability on M1–M4)**:
   - **SPAN** (fused conv + gate in unified memory).
   - **RIFE v4.25 / v4.22 lite** (fused entry/glue/finish + `simdgroup_half8x8`).
   - **DistilDRBA v2 lite** (split fixed/moving head + streaming `half4` glue).
   - **TemporalFix** (fused blend + `simdgroup` head/encoder).
   - **GMFSS / GMFlow** (FP32-accumulated matrix attention, benchmarked against optional async CoreML/ANE transformer subgraph on M1/M2/M3/M4).
4. **Autotuning & Presets**:
   - Ship per-chip preset tables keyed on `MTLDevice.name` + `architecture` (M1/M2/M3/M4, Pro/Max/Ultra core counts), avoiding KosmicKrisp's single-ID collision.
   - Keep **100% parity** with `PlaySettings::auto_off` (never cut interpolation or fall back to DistilDRBA when unchecked).
5. **Verification**:
   - Numerical parity gates against `lower::run()` (CPU FP32/double reference).
   - Register/spill gate via `xcrun metal` across M1 (128 regs) and M4 (96 regs) targets.
   - Side-by-side frame-time benchmarks vs KosmicKrisp on real Apple Silicon hardware.
