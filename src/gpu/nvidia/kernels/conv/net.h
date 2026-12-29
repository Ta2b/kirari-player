// A network of convolutions through the resident kernels (docs/cuda-kernels.md): its layers are cut into
// chains that go down the image by bands (kernels/conv/bands.h), its tensors are placed in one area by
// lifetime. A layer is a Unit, the launches of a kernel with its weights: kernels/conv/units.cu makes those
// of a convolution, and a network may bring its own (the end of the GridNet, nets/gmfss/grid_tail.cuh).
// C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/nvidia/kernels/conv/bands.h"
#include "gpu/nvidia/kernels/conv/ring.h"

namespace kirari::gpu::cuda::resident {

// --- Card ---

// Whether the current device runs the Winograd of these networks: from sm_80 on, with its shared memory. An
// RTX 20 runs other kernels, on a single image, and each layer over all its rows.
bool supported();
// What the chains are cut for, no L2 on an RTX 20; false, and error filled, on a CUDA error.
bool read_card(bands::Card& card, std::string& error);

// --- Layers ---

// A layer, launched on some rows of its output. more: added before the activation of the output (null:
// nothing), at the strides of to, whose place it may be.
class Unit {
 public:
  virtual ~Unit() = default;
  virtual bands::Reach reach() const = 0;
  virtual bands::Cost cost() const = 0;
  virtual void launch(cudaStream_t stream, const Place& from, const Place* more, const Place& to,
                      bands::Rows rows) const = 0;
};

// A 3×3 with zeros around the image, of stride 1 or 2, a 4×4 transposed of stride 2, or a 3×3 of stride 2
// that reads the three planes of an image. weights: [cout][k²][cin], the transposed one as it spreads an
// input over the output. The slopes are those of a PReLU on the input and on the output (1: none), at most 1.
enum class Kind : std::uint8_t { kSame, kHalf, kDouble, kImage };
struct Conv {
  Kind kind = Kind::kSame;
  int cin = 0, cout = 0;
  const std::vector<float>* weights = nullptr;
  const std::vector<float>* bias = nullptr;
  float in_slope = 1.F, out_slope = 1.F;
  bool more = false;           // it has a residual
  int ih = 0, iw = 0, ow = 0;  // the rows and columns of the input, the columns of the output
  // The row where a second image starts, as high as the first: each has its zeros around it (0: a single
  // one). A kSame of 64·n or, in and out, of 96 channels, without a slope on its input, whose images are 4·n
  // rows high.
  int split = 0;
};
// The channels a tensor needs in memory for a layer of so many inputs or outputs: whole products.
constexpr int padded(int channels) {
  return channels <= 8 ? 8 : channels <= 16 ? 16 : (channels + 63) / 64 * 64;
}
// Its weights go through stream. Null, and error filled, if no kernel does it or on a CUDA error.
std::unique_ptr<Unit> make_unit(const Conv& conv, const bands::Card& card, cudaStream_t stream,
                                std::string& error);

// --- Network ---

// By pixels (NHWC), by groups of eight channels ([group][row][column][8]), or by planes (an image).
enum class Form : std::uint8_t { kPixels, kGroups, kPlanes };
struct Tensor {
  int height = 0, width = 0, channels = 0;
  Form form = Form::kPixels;
  int bound = -1;       // its rank among the addresses given to each run; −1: in the area
  bool before = false;  // in the area, written before the first layer
  bool after = false;   // read after the last one
};
// The place of a tensor whose rows are all in memory.
Place whole(const Tensor& tensor, void* data);

struct Layer {
  int from = 0, skip = -1, to = 0;
  std::unique_ptr<Unit> unit;
};

class Net {
 public:
  void plan(std::vector<Tensor> tensors, std::vector<Layer> layers, const bands::Card& card);
  // Of the area, which starts at a multiple of 256 bytes.
  std::int64_t bytes() const { return bytes_; }
  // Where a tensor written before the first layer, or read after the last, starts in the area.
  std::int64_t offset(int tensor) const { return offsets_[static_cast<std::size_t>(tensor)]; }
  const Tensor& tensor(int id) const { return tensors_[static_cast<std::size_t>(id)]; }
  std::span<const bands::Plan> chains() const { return chains_; }
  void run(cudaStream_t stream, void* area, std::span<void* const> bound) const;

 private:
  void place();
  Place at(const bands::Plan& chain, int tensor, int lowest, char* area, std::span<void* const> bound) const;

  std::vector<Tensor> tensors_;
  std::vector<Layer> layers_;
  std::vector<bands::Plan> chains_;
  std::vector<std::vector<std::int64_t>> spaces_;  // of each chain: where its rings start
  std::vector<std::int64_t> offsets_;              // of the whole tensors
  std::int64_t bytes_ = 0;
};

}  // namespace kirari::gpu::cuda::resident
