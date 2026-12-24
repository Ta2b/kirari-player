// What TemporalFix keeps of a frame, from its encoder to the last window that reads it
// (docs/temporalfix.md): in one buffer (kernels/spec/tfix_fused.h, TfixTexels), the image that the network
// sees, then this image and the features of the encoder blurred and reduced to the size of each block. The
// windows read them where a flow takes them, by means of the texture units, with zeros outside; the smallest
// size, that no flow moves, is made of points. C++20: read by nvcc too.
#pragma once

#include <cstdint>
#include <cuda_runtime_api.h>
#include <unordered_map>

#include "kernels/spec/tfix_fused.h"

namespace kirari::gpu::cuda::tfix {

// NOLINTBEGIN(modernize-avoid-c-arrays): read in the kernels
struct Level {
  cudaTextureObject_t colours = 0;
  cudaTextureObject_t traits[2] = {};  // by twos
};
struct Frame {
  cudaTextureObject_t image = 0;
  Level levels[2];  // 4 and 2 times smaller than the image, for the blocks 1 and 2
  // 8 times smaller, for the block 0: eight halves per point, three colours, zero, four features.
  const void* coarse = nullptr;
};
// The texels of a buffer. The second image of traits comes right after the first one.
struct Kept {
  std::uint32_t* image = nullptr;
  std::uint32_t* colours[2] = {};
  std::uint32_t* traits[2] = {};
  void* coarse = nullptr;
};
// NOLINTEND(modernize-avoid-c-arrays)

// height × width: of the network.
Kept kept_in(void* buffer, int height, int width);

// The frames that the buffers of an engine hold. A texture tells where its texels are, not what they are: it
// is made once per address, whatever comes there.
class Frames {
 public:
  Frames(int height, int width) : height_(height), width_(width) {}
  ~Frames();
  Frames(const Frames&) = delete;
  Frames& operator=(const Frames&) = delete;

  cudaError_t find(const void* buffer, Frame& frame);
  // The buffers are about to go: waits for the launches that read them.
  void forget();

 private:
  int height_, width_;
  std::unordered_map<const void*, Frame> known_;
};

// The two ends of the encoder, around its convolutions. First, the image that the network sees: rgb, three
// planes in FP16, or at half size the mean of its pixels by fours, which then goes to `planes` too, for the
// convolutions.
struct ImageParams {
  const void* rgb = nullptr;
  void* planes = nullptr;  // null at full size
  int height = 0, width = 0;
  std::uint32_t* texels = nullptr;
};
cudaError_t launch_image(const ImageParams& params, cudaStream_t stream);

// Then the three reduced sizes, from these texels and from the output of the last convolution, half the size
// of the image, kEncoded halves per point of which the first four count.
inline constexpr int kEncoded = 8;
cudaError_t launch_levels(cudaTextureObject_t image, const void* encoded, const Kept& to, int height,
                          int width, cudaStream_t stream);

}  // namespace kirari::gpu::cuda::tfix
