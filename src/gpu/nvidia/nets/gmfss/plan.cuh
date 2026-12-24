#pragma once
// The planning of GMFSS's small native networks for the RTX 20 (nets/gmfss/network.cuh), done by
// nets/gmfss/conv_plan.cu: each convolution planned once, its weights packed in the order of the mma's B
// fragments, and the tensors placed in a zone by lifetime: two that live together never overlap (the residual
// is therefore never the output), two that follow each other share the memory. The kernels are those of
// kernels/conv (pick.cu), in FP32 sums; each convolution takes a fixed shape there (conv_shape.cu), the
// widest tile of outputs that fits. The image in three planes is read by In::kImage at stride 2. Read by nvcc
// only (C++20).
#include <cstdint>
#include <span>
#include <string>
#include <vector>

#include "gpu/nvidia/device_buffer.h"
#include "gpu/nvidia/kernels/conv/plan.h"
#include "gpu/nvidia/nets/gmfss/network.cuh"
#include "onnx/gmfss_grid.h"

namespace kirari::gpu::cuda::gmfss_plan {

namespace cn = conv_native;

constexpr int pad16(int c) {
  return (c + 15) / 16 * 16;
}

// A convolution's shape: its launch, its grid and its shared memory.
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
  Shape shape;
  DeviceBuffer pack;  // weights packed for the shape's tile
  DeviceBuffer bias, slope;
};

// A tensor and its lifetime.
struct Item : Placed {
  std::int64_t bytes = 0;
  int first = 0;      // first write (-1: written before the first convolution)
  int last = 0;       // last read (the number of convolutions: read after the last)
  int external = -1;  // rank among the external tensors; -1: in the zone
};

// The launched rows and ih, the input rows they read (beyond, the zero border of a lower image).
struct Rows {
  int ih = 0;
  int oh = 0;
};

// What the plan (nets/gmfss/conv_plan.cu) uses for each launch: an output by phases (transpose,
// PixelShuffle), and the parameters of a launch over rows from from to to (skip: the residual, null without).
bool phased(cn::Kind kind);
cn::Params params_of(const Layer& layer, Rows rows, const __half* from, __half* to, const __half* skip);

class ConvNet final : public Network {
 public:
  ConvNet(int height, int width) : height_(height), width_(width) {}

  // Each convolution at its fixed shape.
  bool plan(const onnx::GmfssGrid& grid, const Io& io, cudaStream_t stream, std::string& error) override;
  std::int64_t zone_bytes() const override { return zone_bytes_; }
  Placed tensor(int id) const override { return item(id); }
  bool tail() const override { return tail_; }  // by bands (nets/gmfss/grid.cuh)
  bool run(cudaStream_t stream, void* zone, std::span<const void* const> bound, __half* rgb) const override;

 private:
  const Item& item(int id) const { return tensors_[static_cast<std::size_t>(id)]; }
  bool pick_shape(Layer& layer, std::string& error) const;
  bool tail_fits() const;
  void lifetimes(const onnx::GmfssGrid& grid, const Io& io);
  void place(const onnx::GmfssGrid& grid, const Io& io);
  void pack();
  bool layout(const onnx::GmfssGridStep& step, const Io& io, Layer& layer, std::string& error) const;
  bool validate_layout(Layer& layer, std::string& error) const;
  bool build(const onnx::GmfssGridStep& step, cudaStream_t stream, Layer& layer, std::string& error);
  __half* address(int id, void* zone, std::span<const void* const> bound) const;
  void fill_inputs(cudaStream_t stream, void* zone, std::span<const void* const> pushed) const;

  int height_;
  int width_;
  std::vector<Item> tensors_;
  std::vector<int> grouped_;  // copied by groups of eight channels at the end
  const splat::GridInputs* inputs_ = nullptr;
  bool tail_ = false;
  std::vector<Layer> layers_;
  std::int64_t zone_bytes_ = 0;
};

}  // namespace kirari::gpu::cuda::gmfss_plan
