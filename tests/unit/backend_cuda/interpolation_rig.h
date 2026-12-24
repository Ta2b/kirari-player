// What the tests of the kernels of RIFE, of DistilDRBA and of TemporalFix share (rife_fused_test.cpp,
// drba_fused_test.cpp, tfix_kernels_test.cpp, and those of the layers they have in common): memory of the
// card and its halves, layers of random weights, the texels of an image, the tables that a block leaves to
// the next ones (nets/rife/tables.h), a chain of residual layers that changes nothing.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <vector>

#include <catch2/catch_test_macros.hpp>

#include "conv_reference.h"
#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/residual.h"
#include "gpu/nvidia/nets/rife/tables.h"
#include "kernels/spec/rife_fused.h"
#include "onnx/gmfss_grid.h"

namespace kirari::test {

// Of the networks' activations.
inline constexpr float kSlope = .2F;

// --- Memory of the card ---

class Device {
 public:
  explicit Device(std::size_t bytes) { REQUIRE(cudaMalloc(&ptr_, bytes) == cudaSuccess); }
  ~Device() { cudaFree(ptr_); }
  Device(const Device&) = delete;
  Device& operator=(const Device&) = delete;
  void* get() const { return ptr_; }

 private:
  void* ptr_ = nullptr;
};

template <class T>
void send(void* device, const std::vector<T>& values) {
  REQUIRE(cudaMemcpy(device, values.data(), values.size() * sizeof(T), cudaMemcpyHostToDevice) ==
          cudaSuccess);
}
template <class T>
std::vector<T> read(const void* device, std::size_t count) {
  std::vector<T> values(count);
  REQUIRE(cudaDeviceSynchronize() == cudaSuccess);
  REQUIRE(cudaMemcpy(values.data(), device, count * sizeof(T), cudaMemcpyDeviceToHost) == cudaSuccess);
  return values;
}

double as_half(double v);
void upload_half(void* device, const std::vector<double>& values);
std::vector<double> download_half(const void* device, std::size_t count);

// The texels of an image (kernels/texel.h), three colours of [0, 1] on ten bits each or a pair of channels in
// halves; by planes on the host.
void send_colours(std::uint32_t* device, std::span<const double> planes, int height, int width);
void send_pair(std::uint32_t* device, std::span<const double> planes, int height, int width);
std::vector<double> read_pair(const std::uint32_t* device, int height, int width);
// How far the colours of the card are from these ones, brought into [0, 1], in levels: at most half of one.
double colours_apart(const std::uint32_t* device, std::span<const double> planes, int height, int width);

// --- Tensors and layers ---

// Planes to a tensor by pixels, and back.
Values by_pixels(const std::vector<double>& planes, int height, int width, int channels);
std::vector<double> by_planes(const Values& values);

double psnr_of(const std::vector<double>& got, const std::vector<double>& want);

gpu::cuda::RifeNativeConv native(const onnx::GmfssGridConv& conv);
// A residual layer, y = LeakyReLU(x + β · c(x)), each part of which varies as much as its input: c, a 3 × 3,
// or a separable one.
enum class Residual : std::uint8_t { kDense, kSeparable };
gpu::cuda::RifeNativeConv residual_layer(Draw& draw, int channels, Residual kind = Residual::kDense);
// A layer in double, whatever its kind.
Values replayed(const gpu::cuda::RifeNativeConv& layer, const Values& in);
// The first convolution of a block, its weights such that every channel of its input counts as much.
onnx::GmfssGridConv first_conv(Draw& draw, const Values& in, int outputs, int stride = 2);
// A chain that gives what it is given: its only layer adds nothing. A head reads the output of a chain.
std::unique_ptr<gpu::cuda::residual::Chain> carrying(const Values& values);

// --- Between the blocks ---

// What the head of a block gives to the ones after it, in the order of its texels.
struct Given {
  Values flow, mask, features;
};
// Of its 52 outputs, y.
Given given(const Values& y);

// The tables of a pass on the card, the last one of height × width.
class TablesOnCard {
 public:
  TablesOnCard(int height, int width);
  const gpu::cuda::rife::Tables& get() const { return tables_; }
  // The flow in the table j, the others in theirs.
  void write(int j, const Given& values);

 private:
  std::array<std::unique_ptr<Device>, gpu::cuda::rife::kFlowTables> flows_;
  Device features_, mask_;
  gpu::cuda::rife::Tables tables_;
};

}  // namespace kirari::test
