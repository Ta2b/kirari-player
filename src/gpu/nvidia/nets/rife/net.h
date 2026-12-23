// Native RIFE (docs/engines.md): the encoder and the block convolutions of fused RIFE through the kernels of
// kernels/conv/conv.cuh. The inputs and outputs are stored per pixel (HWC8): the encoder reads the three
// planes of a frame and writes its four encoding planes, a block reads X_k stored per pixel (pitch 16 or 32)
// and writes Y_k per pixel with pitch 56. The glue, the warps and the end are those of nets/rife/kernels.h,
// which RifeFusedEngine chains with this network. The glue of the last block (full resolution) and of the one
// before it (half) is an exception when the block's first layer can redo it on the fly (nets/rife/glue.cu):
// that layer then reads the glue instead of X_k. Header without std::expected: it is read by nvcc in C++20.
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

// The compiled shape of a layer (kernels/conv/plan.h, Config): piece 0 is the encoder, the blocks follow. The
// parts of K follow the card and the size (nets/rife/net.cu, split_for).
struct RifeLayerShape {
  int piece = 0;
  int layer = 0;
  int kc = 16;
  int ct = 16;
  int rows = 2;
  bool compact_encoder = false;
  bool resident_residual = false;
};

class RifeNativeNet {
 public:
  static constexpr std::array<int, 4> kIfnetScales{8, 4, 2, 1};

  virtual ~RifeNativeNet() = default;
  // pieces: the encoder then the blocks; reduce: d_k of each block; height × width: the padded size. fast:
  // f16 sums for the residual layers of the finer blocks (kernels/conv/residual.h); FP32 sums everywhere else
  // (RIFE, GMFSS's IFNet, DistilDRBA outside its dedicated kernels). Each layer takes its compiled shape
  // (shapes: nets/rife/engine.cpp), or the reference shape if it has none. Nothing, and error filled, if a
  // layer goes beyond what the kernels do or if the weights do not upload.
  static std::unique_ptr<RifeNativeNet> create(const std::vector<RifeNativePiece>& pieces,
                                               const std::vector<int>& reduce, int height, int width,
                                               bool fast, cudaStream_t stream,
                                               std::span<const RifeLayerShape> shapes, std::string& error);
  // GMFSS's IFNet uses the same convolutions, without RIFE's encoder or glue, in the reference shapes.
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
  // The encoder on three planes to four channels, in planes or grouped per pixel.
  virtual cudaError_t encode(cudaStream_t stream, const void* image, void* encoded, void* workspace,
                             bool hwc4 = false) const = 0;
  // Block k: x (X_k per pixel), y (Y_k per pixel, pitch 56). glue, for a block whose input this network
  // computes on the fly (glues): its first layer reads the glue instead of x and only writes the accumulated
  // flow, which the end reads, into glue->x (X_k); null otherwise. finish, for the last block of a network
  // that can do this end (can_finish): its last layer does fused_finish in its epilogue, bit for bit, and
  // does not write y; null otherwise.
  virtual cudaError_t block(cudaStream_t stream, int k, const void* x, void* y, void* workspace,
                            const FusedGlueParams* glue, const FusedFinishParams* finish) const = 0;
  virtual bool can_finish(int k, const FusedFinishParams& finish) const = 0;
  // Does this network compute the input of block k on the fly (the last block at full resolution, the one
  // before at half)? Without it, the block reads the X_k that the separate glue wrote, through the tuned
  // shape of its first layer.
  virtual bool glues(int k) const = 0;
};

}  // namespace kirari::gpu::cuda
