#pragma once
// The shared planning of GMFSS's small native networks (docs/engines.md), done by nets/gmfss/conv_plan.cu:
// each convolution of a network of onnx/gmfss_grid.h types planned once, its weights packed in the order of
// the mma's B fragments, and the tensors placed in a zone by lifetime: two that live together never overlap
// (the residual is therefore never the output), two that follow each other share the memory. The kernels are
// those of kernels/conv (pick.cu); each convolution takes, for each of the three kinds of sums, a fixed shape
// there (conv_shape.cu): the reference one, or the wide tile that the fixed plan's mask marks. The
// convolutions are grouped into pieces, whose sums are chosen separately; the head: the convolutions that
// write an output of the network. For the pair (nets/gmfss/pair_native_net.cu): external tensors, given at
// launch; an image in three planes read by In::kImage at stride 2; the zone given at launch, which two
// networks share. Read by nvcc only (C++20).
#include <array>
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/nets/gmfss/parts.h"
#include "gpu/nvidia/nets/rife/plan.h"
#include "onnx/gmfss_grid.h"

namespace kirari::gpu::cuda::gmfss_plan {

namespace cn = conv_native;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}
inline unsigned blocks_for(long count) {
  return static_cast<unsigned>((count + 255) / 256);
}

// The sums set for each convolution, in the order of Layer::shapes (that of ConvSums).
inline constexpr std::array<ConvSums, 3> kSums{ConvSums::kF16, ConvSums::kMixed, ConvSums::kF32};
constexpr std::size_t sums_index(ConvSums sums) {
  return static_cast<std::size_t>(sums);
}

// A convolution's shape for a kind of sums: its launch, its grid and its shared memory.
struct Shape {
  cn::Config cfg;
  cn::Launch launch = nullptr;
  dim3 grid;
  int smem = 0;
};

// A convolution: kImage (the image in three planes, stride 2), kSame, kHalf, kPhase (transpose by phases) or
// kShuffle (3 × 3 and PixelShuffle(2): phase (py, px) written at pixel (2y + py, 2x + px)).
struct Layer {
  cn::Kind kind = cn::Kind::kSame;
  int cout = 16, phases = 1;  // cout: output channels of a phase, padded to 16
  int ih = 0, iw = 0, oh = 0, ow = 0;
  int in_ld = 0, out_ld = 0, cin = 0, skip_ld = 0;
  int from = 0, to = 0, skip = -1;
  float in_slope = 1.F;
  bool activation = false;
  bool blocked8 = false;  // input [C8 groups][pixels][8]
  bool rgb = false;       // last 64 → 3 convolution of the GridNet, without residual
  bool head = false;      // writes an output of the network (Io::kept)
  int piece = 0;
  ConvSums sums = ConvSums::kF32;  // the launched sums
  std::array<Shape, kSums.size()> shapes;
  std::array<DeviceBuffer, 3> packs;  // weights packed for the tiles of 16, 32 and 64 outputs
  DeviceBuffer bias, slope;
  const Shape& shape() const { return shapes[sums_index(sums)]; }
};

struct Placed {
  int height = 0;
  int width = 0;
  int channels = 0;
  std::int64_t offset = 0;
  std::int64_t bytes = 0;
  int first = 0;      // first write (-1: written before the first convolution)
  int last = 0;       // last read (the number of convolutions: read after the last)
  int external = -1;  // rank among the tensors given at launch; -1: in the zone
};

// What the network takes and returns outside its convolutions. external: the tensors whose memory is given at
// launch (in the order of bound); image: one of them, three FP16 planes (-1: none); written: those of the
// zone filled before the first convolution; kept: those read after the last, the network's outputs.
struct Io {
  std::vector<int> external;
  int image = -1;
  std::vector<int> written;
  std::vector<int> kept;
  int rgb = -1;              // optional final image, in kept
  bool features_c8 = false;  // GridNet: the three feature inputs
};

// The loading lane, where the weights go; fixed_large_mask: the wide-tile layers of the fixed plan (one bit
// per convolution, ConvNet::select_plan).
struct Tuner {
  cudaStream_t stream = nullptr;
  std::uint64_t fixed_large_mask = 0;
};

// The launched rows and ih, the input rows they read (beyond, the zero border of a lower image).
struct Rows {
  int ih = 0;
  int oh = 0;
};

// What the plan (nets/gmfss/conv_plan.cu) uses for each launch: an output by phases (transpose,
// PixelShuffle), the weight pack of a tile, the partial sums of a split-K shape, the parameters of a launch
// over rows from from to to (skip: the residual, null without; weights w packed for the shape's tile), and
// the launch (with the end of a split-K shape).
bool phased(cn::Kind kind);
std::size_t pack_index(int ct);
std::int64_t partial_of(const Layer& layer, const cn::Config& cfg, int oh);
cn::Params params_of(const Layer& layer, Rows rows, const Shape& shape, const __half* from, __half* to,
                     const __half* skip, float* partial, const void* w);
void enqueue(const Layer& layer, const Shape& shape, cudaStream_t stream, const cn::Params& p);

// A network planned for a size: height × width at level 0 (kGmfssFullLevel at twice that).
class ConvNet {
 public:
  ConvNet(int height, int width);

  // The placed tensors, then each convolution planned at its fixed shape for each of the kSums sums. pieces:
  // each convolution's piece (empty: a single one). False and error filled if a convolution goes beyond what
  // the kernels do, or on a CUDA error (weight upload).
  bool plan(const onnx::GmfssGrid& grid, const Io& io, std::span<const int> pieces, const Tuner& tuner,
            std::string& error);

  // Bytes of the tensor zone, and of the partial sums of the largest split-K shape.
  std::int64_t zone_bytes() const { return zone_bytes_; }
  std::int64_t partial_bytes() const { return partial_bytes_; }
  const Placed& tensor(int id) const { return tensors_[static_cast<std::size_t>(id)]; }
  // A tensor of the zone that starts at zone.
  static __half* at(void* zone, const Placed& t) {
    return reinterpret_cast<__half*>(static_cast<std::uint8_t*>(zone) + t.offset);
  }

  bool tail_ready() const;
  void use_tail(bool enabled) { tail_on_ = enabled && tail_ready(); }
  // The sums of each convolution: those of its piece (precisions[piece]), the head apart.
  void use(std::span<const RifeNativePrecision> precisions);
  // The weights of the tiles the set sums do not use: freed.
  void trim();

  // The convolutions on stream; bound: the memory of the external tensors, in the order of Io::external. With
  // rgb, tries to write directly into three planes. Returns true if these planes were written.
  bool run(cudaStream_t stream, void* zone, float* partial, std::span<const void* const> bound,
           __half* rgb = nullptr) const;

 private:
  Tuner select_plan(const onnx::GmfssGrid& grid, const Io& io, const Tuner& tuner);
  bool fp32_tail_shape(const Layer& first, const Layer& last) const;
  bool tune_fixed(std::uint64_t wide_mask, std::size_t s, Layer& layer, std::string& error);
  void lifetimes(const onnx::GmfssGrid& grid, const Io& io);
  void place(const onnx::GmfssGrid& grid, const Io& io);
  void pack();
  bool layout(const onnx::GmfssGridStep& step, const Io& io, Layer& layer, std::string& error) const;
  bool validate_layout(Layer& layer, std::string& error) const;
  bool build(const onnx::GmfssGridStep& step, const Tuner& tuner, Layer& layer, std::string& error);
  const Layer* twin(const Layer& layer) const;
  bool separate_tail_output(std::size_t index, const __half* rgb) const;
  __half* address(int id, void* zone, std::span<const void* const> bound) const;

  int height_;
  int width_;
  int sms_ = 1;
  std::vector<Placed> tensors_;
  bool try_tail_ = false;
  bool tail_on_ = false;
  std::vector<Layer> layers_;
  std::int64_t zone_bytes_ = 0;
  std::int64_t partial_bytes_ = 0;
};

}  // namespace kirari::gpu::cuda::gmfss_plan
