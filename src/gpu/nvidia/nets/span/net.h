// Sections: Facade; Body by width.
//
// The integer SPAN through our kernels, seen from outside: the native FP16 (nets/span/native16.cu).
// Unshuffle, conv_1, the SPAB blocks, conv_cat, to_pixel (DepthToSpace fused into its epilogue), launched one
// after the other on the given stream. Input 1×3×H×W and output 1×3×2H×2W in FP16 NCHW, like the SPAN in
// ONNX.
//
// This interface uses neither std::expected nor <format>: nvcc (EDG) does not read them, and the .cu that
// implements it is compiled by it. nets/span/engine.cpp converts it into a Refusal.

#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/io/ring_surface.h"
#include "gpu/nvidia/tuned_device.h"
#include "kernels/spec/span_tiles.h"

// --- Facade ---

namespace kirari::gpu::cuda {

// A convolution seen without a copy: FP16 weights (bit patterns) stored [output][row][column][input], f32
// biases.
struct SpanFp8ConvView {
  const std::uint16_t* weights = nullptr;
  const float* bias = nullptr;
};

// The sums of the native FP16 SPAN (nets/span/native.cuh, Acc): in f16; in f32, at half the tensor core
// throughput of GeForce cards. Promoted sums (16 products in f16 per mma, total in f32) lost on the bench.
enum class SpanNativeSums : std::uint8_t { F16, F32 };
// Shared weights of the native FP16 (SpanFp8Weights::shared_weights): Auto only takes them at 48 channels.
enum class SpanSharedWeights : std::uint8_t { Auto, On, Off };
// Winograd of the native SPAN's blocks. Vertical and its variants, for f16 sums: the transform by pairs of
// rows. Auto leaves the choice to SpanFp8Engine at load time.
enum class SpanWinograd : std::uint8_t {
  Auto,
  Off,
  Vertical,
  VerticalUnrolled,
  VerticalSecondDirect,
  VerticalDirectRelu,
  // The weights resident in the registers: F(4,3) on the rows and F(2,3) on the columns (nets/span/
  // resident.cu), or F(4,3) on the rows alone on an RTX 20 (nets/span/turing.cu). The same whatever the sums
  // asked for: f16 in the blocks, f32 around them.
  Resident,
  // Resident with f16 sums around the blocks too, over a few products at a time, then added in f32
  // (Acc::kRuns), and to_pixel by the same Winograd (nets/span/pixel.cuh): for the cards that sum in f32 at
  // half the rate, from the RTX 30 on.
  ResidentRuns
};

// The content of a gpu/span_fp8/package.h, without its vectors. The pointers only serve during create().
struct SpanFp8Weights {
  static constexpr int kBlocks = 8;
  int blocks = kBlocks;  // 2 to kBlocks (the b5f48 has 5)
  SpanFp8ConvView first;
  SpanFp8ConvView conv[kBlocks][3];
  SpanFp8ConvView attention[kBlocks];
  SpanFp8ConvView concat;
  SpanFp8ConvView pixel;
  // Real channels of the model (span_fp8::Package::real_channels): 64, or 48 for a b5f48, whose package
  // stores the weights in 64 with zeros. The weights above are always those of the package, stored in 64.
  int channels = 64;
  // The sums. F32 at the player's Quality level (acc32 flag of the package) and with kirari_span_fp8_run
  // --acc32; otherwise in f16.
  SpanNativeSums sums = SpanNativeSums::F16;
  // The body in bands of band half-resolution rows; what a layer reads still fits in L2. 0: each layer on the
  // whole frame; kBandAuto: the most rows the card's L2 holds (auto_band, nets/span/native16.cu);
  // kirari_span_fp8_run --band N on the bench. The bands change no sum, only the order of the tiles.
  static constexpr int kBandAuto = -1;
  int band = kBandAuto;
  // The weights of each step k in shared memory, once per kernel block instead of once per warp from L2. Same
  // output, bit for bit. Auto: at 48 channels (b5f48, −3.7 % on the bench), not at 64 (b8f64, +4.1 %);
  // kirari_span_fp8_run --shared-weights or --no-shared-weights to force.
  SpanSharedWeights shared_weights = SpanSharedWeights::Auto;
  // f16 sums: the 3×3 through Winograd, F(2×2) in C64 or vertical in C48 and C64. Without an engine trial,
  // Auto launches the direct convolutions.
  SpanWinograd winograd = SpanWinograd::Auto;
  // Compact work area of the C64 FP16 SPAN, requested after a memory refusal at load time.
  bool compact_workspace = false;
};

// One mask per layer of the body, in launch order, then the core of the tail.
inline constexpr std::size_t kSpanBodyLayers = 2 + 3 * SpanFp8Weights::kBlocks;
inline constexpr std::size_t kSpanBodyMaskWords = kSpanBodyLayers * kernels::kSpanTileMaskWords;

// An RGBA16 UNORM ring slot that to_pixel also writes: surface 0, no ring. Only the pixels from 0 to width-1
// and from 0 to height-1 are written.
struct SpanFp8Ring {
  RingSurface surface{};  // ring slot (ring_surface.h); object 0: none
  int width = 0;
  int height = 0;
};

enum class SpanFp8Status : std::uint8_t { Ok, OutOfMemory, Failed };

class SpanFp8Net {
 public:
  // The native FP16 SPAN (SpanFp8Weights::fp16): sm 7.5, 8.6, 8.7, 8.9 and 12.0, the architectures of the
  // kernel library. Loading judges them on the card against the CPU computation (span_fp8_check.h): outside
  // 8.9, nobody has seen them run.
  static bool supported_fp16_device(int major, int minor);
  // Whether the current device can hold the resident Winograd (SpanWinograd::Resident): one block of a whole
  // SM's shared memory.
  static bool resident_winograd(int channels);
  // Whether it has SpanWinograd::ResidentRuns too: not on an RTX 20.
  static bool resident_runs();
  // Uploads the weights to the current device and prepares the launches. height and width are already judged
  // by span_fp8::size_refusal. Null if the upload fails; status and error say why.
  static std::unique_ptr<SpanFp8Net> create(const SpanFp8Weights& weights, int height, int width,
                                            SpanFp8Status& status, std::string& error);
  ~SpanFp8Net();
  SpanFp8Net(const SpanFp8Net&) = delete;
  SpanFp8Net& operator=(const SpanFp8Net&) = delete;

  // Work bytes that launch() asks for (intermediate buffers), to be provided aligned on 256 bytes.
  std::int64_t workspace_bytes() const;

  // Sets the work area: the launch parameters carry its addresses. To redo when the area changes; without
  // calling the CUDA stream functions, so without effect on a graph capture in progress.
  void bind(void* workspace);

  // Launches the kernels on stream. input: 3×H×W FP16, output: 3×2H×2W FP16 (device addresses). False if a
  // launch fails (cudaGetLastError), with the reason in error.
  bool launch(cudaStream_t stream, const void* input, void* output, std::string& error);
  // launch in two parts: the body (unshuffle, conv_1, blocks, conv_cat; 3·blocks + 3 launches) depends only
  // on the input and the area, a graph capture takes it per input address; the tail (to_pixel, fused
  // DepthToSpace: 1 launch) writes the output, launched directly with its address. output can be null if ring
  // carries a surface: the frame then only goes to the ring, bit for bit what write_rgba16 would write from
  // the FP16 output.
  bool launch_body(cudaStream_t stream, const void* input, std::string& error);
  bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring, std::string& error);

  // Moving tiles (kernels/spec/span_tiles.h, SpanFp8Body): the body's grid, the device masks of the following
  // launches (null: the whole frame) and the shift of the previous output.
  kernels::SpanTileGrid tile_grid() const;
  void pack_tile_layers(std::span<const std::uint8_t> core, std::uint32_t* body) const;
  void set_tile_masks(const std::uint32_t* region, const std::uint32_t* core, bool layered = false);
  bool shift_output(cudaStream_t stream, const void* from, void* to, int dx, int dy, std::string& error);

 private:
  struct Impl;
  explicit SpanFp8Net(std::unique_ptr<Impl> impl);
  std::unique_ptr<Impl> impl_;
};

}  // namespace kirari::gpu::cuda

// --- Body by width ---

// The body of the network behind SpanFp8Net: the native FP16 SPAN, with 64 or 48 channels. Like
// nets/span/net.h, without std::expected or <format> (nvcc).

namespace kirari::gpu::cuda {

class SpanFp8Body {
 public:
  SpanFp8Body() = default;
  virtual ~SpanFp8Body() = default;
  SpanFp8Body(const SpanFp8Body&) = delete;
  SpanFp8Body& operator=(const SpanFp8Body&) = delete;

  // Uploads the weights (already reduced to the body's width); false with status and error if an upload
  // fails.
  virtual bool upload(const SpanFp8Weights& weights, SpanFp8Status& status, std::string& error) = 0;
  virtual std::int64_t workspace_bytes() const = 0;
  virtual void bind(void* workspace) = 0;
  virtual bool launch_body(cudaStream_t stream, const void* input, std::string& error) = 0;
  virtual bool launch_tail(cudaStream_t stream, void* output, const SpanFp8Ring& ring,
                           std::string& error) = 0;
  // Moving tiles (kernels/spec/span_tiles.h). A body that can only compute the whole frame keeps these
  // defaults.
  virtual kernels::SpanTileGrid tile_grid() const { return {}; }
  // Device masks (kSpanTileMaskWords words each) of the following launches: region for the body, core for the
  // tail; null: the whole frame. No CUDA call.
  virtual void pack_tile_layers(std::span<const std::uint8_t> /*core*/, std::uint32_t* /*body*/) const {}
  virtual void set_tile_masks(const std::uint32_t* /*region*/, const std::uint32_t* /*core*/,
                              bool /*layered*/) {}
  // The FP16 NCHW output (3 × 4fh × 4fw) from copied into to, shifted by (dx, dy) output pixels: to(x, y) =
  // from(x − dx, y − dy) where that point is in the frame, nothing elsewhere. from and to distinct.
  virtual bool shift_output(cudaStream_t /*stream*/, const void* /*from*/, void* /*to*/, int /*dx*/,
                            int /*dy*/, std::string& error) {
    error = "this body does not offset its output";
    return false;
  }
};

// height, width: the input frame, already judged by span_fp8::size_refusal. The native FP16 SPAN
// (nets/span/native16.cu, kernels written without CUTLASS): 64 or 48 channels; sums in f16, or in f32
// (SpanNativeSums).
std::unique_ptr<SpanFp8Body> make_span_fp8_body16(int height, int width, int channels, SpanNativeSums sums);
// The same network with SpanWinograd::Resident, on a device it is made for (SpanFp8Net::resident_winograd):
// nets/span/resident.cu (runs: SpanWinograd::ResidentRuns), or nets/span/turing.cu on an RTX 20. Whole frames
// only: no moving tiles.
std::unique_ptr<SpanFp8Body> make_span_resident_body(int height, int width, int channels, bool runs);
std::unique_ptr<SpanFp8Body> make_span_turing_body(int height, int width, int channels);
// The shared memory their blocks ask for, in bytes.
int span_resident_shared(int channels);
int span_turing_shared(int channels);

}  // namespace kirari::gpu::cuda
