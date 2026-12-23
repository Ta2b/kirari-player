// The memory and the textures of a pair (frames.h).
#include <cstddef>
#include <cstdint>

#include "gpu/nvidia/nets/rife/frames.h"

namespace kirari::gpu::cuda::rife {
namespace {

constexpr std::size_t kBase = 512;  // what the address of a texture is a multiple of, at most

constexpr std::size_t aligned(std::size_t bytes) {
  return (bytes + kBase - 1) / kBase * kBase;
}

cudaError_t texture_on(void* texels, int height, int width, bool colours, cudaTextureObject_t& to) {
  cudaResourceDesc from{};
  from.resType = cudaResourceTypePitch2D;
  from.res.pitch2D.devPtr = texels;
  from.res.pitch2D.desc =
      colours ? cudaChannelFormatDesc{10, 10, 10, 2, cudaChannelFormatKindUnsignedNormalized1010102}
              : cudaCreateChannelDesc(16, 16, 0, 0, cudaChannelFormatKindSigned);
  from.res.pitch2D.width = static_cast<std::size_t>(width);
  from.res.pitch2D.height = static_cast<std::size_t>(height);
  from.res.pitch2D.pitchInBytes = static_cast<std::size_t>(width) * sizeof(std::uint32_t);
  cudaTextureDesc read{};
  read.addressMode[0] = read.addressMode[1] = cudaAddressModeClamp;
  read.filterMode = cudaFilterModeLinear;
  // The packed format is normalised by itself.
  read.readMode = colours ? cudaReadModeElementType : cudaReadModeNormalizedFloat;
  return cudaCreateTextureObject(&to, &from, &read, nullptr);
}

}  // namespace

Frames::~Frames() {
  memory_.release();  // waits for the card: no launch reads the textures any more
  for (const Frame& frame : frames_)
    for (const cudaTextureObject_t texture : frame.textures)
      if (texture != 0) static_cast<void>(cudaDestroyTextureObject(texture));
}

cudaError_t Frames::allocate(int height, int width) {
  const std::size_t each =
      aligned(static_cast<std::size_t>(height) * static_cast<std::size_t>(width) * sizeof(std::uint32_t));
  if (const cudaError_t error = memory_.allocate(each * kTextures * frames_.size() + kBase);
      error != cudaSuccess)
    return error;
  std::byte* at = memory_.as<std::byte>();
  at += aligned(reinterpret_cast<std::uintptr_t>(at)) - reinterpret_cast<std::uintptr_t>(at);
  for (Frame& frame : frames_) {
    for (std::size_t k = 0; k < kTextures; ++k, at += each) {
      frame.texels[k] = reinterpret_cast<std::uint32_t*>(at);
      if (const cudaError_t error = texture_on(at, height, width, k == 0, frame.textures[k]);
          error != cudaSuccess)
        return error;
    }
  }
  return cudaSuccess;
}

std::unique_ptr<Frames> Frames::create(int height, int width, cudaError_t& error) {
  std::unique_ptr<Frames> frames(new Frames());
  error = frames->allocate(height, width);
  return error == cudaSuccess ? std::move(frames) : nullptr;
}

}  // namespace kirari::gpu::cuda::rife
