// The convolutions of a network of the RIFE family, a block after the other (docs/engines.md): those of
// GMFSS's IFNet, and those of DistilDRBA, its encoder included, at the sizes its dedicated kernels do not
// take. RIFE itself has its own engine (nets/rife/engine.h). The inputs and outputs are stored per pixel
// (HWC8). Header without std::expected: it is read by nvcc in C++20.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <string>

#include "gpu/nvidia/kernels/conv/layer.h"

namespace kirari::gpu::cuda {

class RifeNativeNet {
 public:
  static constexpr std::array<int, 4> kIfnetScales{8, 4, 2, 1};

  virtual ~RifeNativeNet() = default;
  // Both: the residual layers go by chains (kernels/conv/residual.h), the second convolutions by their
  // kernels (kernels/conv/down.h), the others sum in FP32. Nothing, and error filled, if a layer goes beyond
  // what the kernels do or if the weights do not upload.
  //
  // GMFSS's IFNet, in the reference shapes. height × width: the padded size.
  static std::unique_ptr<RifeNativeNet> create_ifnet(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                     int width, cudaStream_t stream, std::string& error);
  // DistilDRBA outside its kernels dedicated to 1920×1088: its encoder (three planes of an enc_height ×
  // enc_width frame → 16 channels per pixel with pitch 16, through encode) and its three blocks (X_k per
  // pixel with the pad16 pitch of the channels, x_sizes[k] = height and width; Y_k per pixel with pitch 56,
  // at half of X_k, through block). Each other layer takes the fastest shape on the bench, timed here on the
  // stream lane, among those that return the reference shape's bits (slice of 16: the tile varies).
  static std::unique_ptr<RifeNativeNet> create_drba(const std::array<RifeNativePiece, 4>& pieces,
                                                    int enc_height, int enc_width,
                                                    const std::array<std::array<int, 2>, 3>& x_sizes,
                                                    cudaStream_t stream, std::string& error);
  // The work area (activations between the layers): bytes, and its address for the following calls.
  virtual std::int64_t workspace_bytes() const = 0;
  // DistilDRBA's encoder, on the three planes of a frame.
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* encoded,
                             void* workspace) const = 0;
  // Block k: x, its input per pixel, to y, its output per pixel (pitch 56).
  virtual cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace) const = 0;
};

}  // namespace kirari::gpu::cuda
