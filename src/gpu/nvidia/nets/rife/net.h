// The convolutions of a network of the RIFE family (docs/engines.md), a block after the other: the blocks of
// RIFE after their first convolution, which the assembly does (nets/rife/glue.h); those of GMFSS's IFNet and
// of DistilDRBA whole, with DistilDRBA's encoder. The inputs and outputs are stored per pixel (HWC8). The
// last layer of RIFE's last block does the end of the network (nets/rife/finish.cu). Header without
// std::expected: it is read by nvcc in C++20.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/nets/rife/kernels.h"

namespace kirari::gpu::cuda {

using RifeNativePiece = std::vector<RifeNativeConv>;

// The compiled shape of a layer (kernels/conv/plan.h, Config). The parts of K follow the card and the size
// (nets/rife/net.cu, split_for).
struct RifeLayerShape {
  int piece = 0;
  int layer = 0;
  int kc = 16;
  int ct = 16;
  int rows = 2;
  bool resident_residual = false;
};

class RifeNativeNet {
 public:
  static constexpr std::array<int, 4> kIfnetScales{8, 4, 2, 1};

  virtual ~RifeNativeNet() = default;
  // blocks: without their first convolution; reduce: d_k of each; height × width: the padded size. fast: f16
  // sums for the residual layers of the finer blocks (kernels/conv/residual.h); FP32 sums everywhere else
  // (RIFE, GMFSS's IFNet, DistilDRBA outside its dedicated kernels). Each layer takes its compiled shape
  // (shapes: nets/rife/engine.cpp), or the reference shape if it has none. Nothing, and error filled, if a
  // layer goes beyond what the kernels do or if the weights do not upload.
  static std::unique_ptr<RifeNativeNet> create(const std::vector<RifeNativePiece>& blocks,
                                               const std::vector<int>& reduce, int height, int width,
                                               bool fast, cudaStream_t stream,
                                               std::span<const RifeLayerShape> shapes, std::string& error);
  // GMFSS's IFNet, in the reference shapes.
  static std::unique_ptr<RifeNativeNet> create_ifnet(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                     int width, bool fast, cudaStream_t stream,
                                                     std::string& error);
  // DistilDRBA outside its kernels dedicated to 1920×1088 ("Always use native CUDA"): its encoder (three
  // planes of an enc_height × enc_width frame → 16 channels per pixel with pitch 16, through encode) and its
  // three blocks (X_k per pixel with the pad16 pitch of the channels, x_sizes[k] = height and width; Y_k per
  // pixel with pitch 56, at half of X_k, through block without glue or end). Each layer takes the fastest
  // shape on the bench, timed here on the stream lane, among those that return the reference shape's bits
  // (slice of 16, K not split: tile and rows per warp vary).
  static std::unique_ptr<RifeNativeNet> create_drba(const std::array<RifeNativePiece, 4>& pieces,
                                                    int enc_height, int enc_width,
                                                    const std::array<std::array<int, 2>, 3>& x_sizes,
                                                    bool fast, cudaStream_t stream, std::string& error);
  // The work area (activations between the layers): bytes, and its address for the following calls.
  virtual std::int64_t workspace_bytes() const = 0;
  // DistilDRBA's encoder, on the three planes of a frame.
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* encoded,
                             void* workspace) const = 0;
  // Block k: x, its input per pixel (of RIFE, what the assembly gives), to y, its output per pixel (pitch
  // 56). finish, for the last block of RIFE: its last layer does the end of the network and does not write y;
  // null otherwise.
  virtual cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace,
                            const FusedFinishParams* finish) const = 0;
};

}  // namespace kirari::gpu::cuda
