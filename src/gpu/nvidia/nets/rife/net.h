// Native RIFE (docs/engines.md): the encoder and the block convolutions of fused RIFE through the kernels of
// kernels/conv/conv.cuh. The inputs and outputs are stored per pixel (HWC8): the encoder reads the three
// planes of a frame and writes its four encoding planes, a block reads X_k stored per pixel (pitch 16 or 32)
// and writes Y_k per pixel with pitch 56. The glue, the warps and the end are those of nets/rife/kernels.h,
// which RifeFusedEngine chains with this network. The glue of the last block (full resolution) and of the one
// before it (half) is an exception when the block's first layer can redo it on the fly (nets/rife/glue.cu)
// and the trial keeps that variant (use_glue). Header without std::expected: it is read by nvcc in C++20.
#pragma once

#include <array>
#include <cstdint>
#include <cuda_runtime_api.h>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "gpu/nvidia/kernels/conv/layer.h"
#include "gpu/nvidia/kernels/conv/sums.h"
#include "gpu/nvidia/kernels/conv/tuning.h"
#include "gpu/nvidia/nets/rife/kernels.h"

namespace kirari::gpu::cuda {

using RifeNativePiece = std::vector<RifeNativeConv>;

class RifeNativeNet {
 public:
  static constexpr std::array<int, 4> kIfnetScales{8, 4, 2, 1};

  virtual ~RifeNativeNet() = default;
  // pieces: the encoder then the blocks; reduce: d_k of each block; height × width: the padded size. Each
  // layer takes the shape tuned already keeps (the compiled presets of the reference card, taken without the
  // bench); otherwise, with autotune, the fastest on the bench among the shapes that return the reference
  // shape's bits (slice of 16, K not split: tile and rows per warp vary), timed here on the stream lane, and
  // tuned receives it; without autotune, the reference shape. Nothing, and error filled, if a layer goes
  // beyond what the kernels do, if the weights do not upload, or on a CUDA error during tuning.
  static std::unique_ptr<RifeNativeNet> create(const std::vector<RifeNativePiece>& pieces,
                                               const std::vector<int>& reduce, int height, int width,
                                               RifeNativePrecision precision, cudaStream_t stream,
                                               std::vector<RifeNativeTuned>& tuned, std::string& error,
                                               bool autotune = true);
  // GMFSS's IFNet uses the same convolutions, without RIFE's encoder or glue.
  static std::unique_ptr<RifeNativeNet> create_ifnet(const std::array<RifeNativePiece, 4>& pieces, int height,
                                                     int width, cudaStream_t stream, std::string& error,
                                                     bool autotune = true);
  // DistilDRBA outside its kernels dedicated to 1920×1088 ("Always use native CUDA"): its encoder (three
  // planes of an enc_height × enc_width frame → 16 channels per pixel with pitch 16, through encode) and its
  // three blocks (X_k per pixel with the pad16 pitch of the channels, x_sizes[k] = height and width; Y_k per
  // pixel with pitch 56, at half of X_k, through block without glue or end). f16 sums, f32 for the last layer
  // of each piece.
  static std::unique_ptr<RifeNativeNet> create_drba(const std::array<RifeNativePiece, 4>& pieces,
                                                    int enc_height, int enc_width,
                                                    const std::array<std::array<int, 2>, 3>& x_sizes,
                                                    cudaStream_t stream, std::string& error);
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
  // before at half)? can_glue: it has the kernel for it; glues: it uses it (use_glue, true at first for each
  // block). Without it, the block reads the X_k that the separate glue wrote, through the tuned shape of its
  // first layer; the trial keeps the fastest, block by block.
  virtual bool can_glue(int k) const = 0;
  virtual bool glues(int k) const = 0;
  virtual void use_glue(int k, bool on) = 0;
  // Chooses the narrow shape of the D1 glue, if the network offers it.
  virtual bool use_staged_glue(int k, bool on) = 0;
  virtual bool staged_glue(int k) const = 0;
  // The profile of a piece (0: the encoder, 1 + k: block k): its layers like encode or block (glue as for
  // block), marks[0] recorded before the first and marks[i + 1] after layer i (cudaEventRecordExternal: a
  // graph capture keeps them). marks.size() must be layers(piece) + 1.
  virtual int layers(int piece) const = 0;
  virtual cudaError_t profile(cudaStream_t stream, int piece, const void* in, void* out, void* workspace,
                              std::span<const cudaEvent_t> marks, const FusedGlueParams* glue) const = 0;
  // Layer i of the piece for the log: its kind, its channels, the shape kept by the tuning.
  virtual std::string layer_label(int piece, int i) const = 0;
};

}  // namespace kirari::gpu::cuda
