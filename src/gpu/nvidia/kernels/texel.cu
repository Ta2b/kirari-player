// The memory and the textures of images (texel.h).
#include "gpu/nvidia/kernels/texel.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kBase = 512;  // what the address of a texture is a multiple of, at most
constexpr std::size_t kInBase = kBase / sizeof(std::uint32_t);

}  // namespace

cudaError_t texture_on(const std::uint32_t* texels, const TexelImage& image, Outside outside,
                       cudaTextureObject_t& to) {
  cudaResourceDesc from{};
  from.resType = cudaResourceTypePitch2D;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): the description of a resource is not const
  from.res.pitch2D.devPtr = const_cast<std::uint32_t*>(texels);
  const int beside = image.texels == Texels::kColoursInHalves ? 16 : 0;  // bits of the third and the fourth
  from.res.pitch2D.desc =
      image.texels == Texels::kColours
          ? cudaChannelFormatDesc{10, 10, 10, 2, cudaChannelFormatKindUnsignedNormalized1010102}
          : cudaCreateChannelDesc(16, 16, beside, beside, cudaChannelFormatKindFloat);
  from.res.pitch2D.width = static_cast<std::size_t>(image.width);
  from.res.pitch2D.height = static_cast<std::size_t>(image.height);
  from.res.pitch2D.pitchInBytes =
      static_cast<std::size_t>(texel_row(image.width) * texel_words(image.texels)) * sizeof(std::uint32_t);
  cudaTextureDesc read{};
  read.addressMode[0] = read.addressMode[1] =
      outside == Outside::kZeros ? cudaAddressModeBorder : cudaAddressModeClamp;
  read.filterMode = cudaFilterModeLinear;
  read.readMode = cudaReadModeElementType;  // the colours are normalised by their format
  return cudaCreateTextureObject(&to, &from, &read, nullptr);
}

std::size_t Textures::stride(int height, int width, Texels texels) {
  const auto row = static_cast<std::size_t>(texel_row(width) * texel_words(texels));
  return (static_cast<std::size_t>(height) * row + kInBase - 1) / kInBase * kInBase;
}

Textures::~Textures() {
  memory_.release();  // waits for the card: no launch reads the textures any more
  for (const cudaTextureObject_t texture : textures_) static_cast<void>(cudaDestroyTextureObject(texture));
}

cudaError_t Textures::create(std::span<const Image> images) {
  std::size_t all = kInBase;
  for (const Image& image : images) all += stride(image.height, image.width, image.texels);
  if (const cudaError_t error = memory_.allocate(all * sizeof(std::uint32_t)); error != cudaSuccess)
    return error;
  std::uint32_t* at = memory_.as<std::uint32_t>();
  if (const std::size_t over = reinterpret_cast<std::uintptr_t>(at) % kBase / sizeof(std::uint32_t);
      over != 0)
    at += kInBase - over;
  for (const Image& image : images) {
    cudaTextureObject_t texture = 0;
    if (const cudaError_t error = texture_on(at, image, Outside::kRepeated, texture); error != cudaSuccess)
      return error;
    texels_.push_back(at);
    textures_.push_back(texture);
    at += stride(image.height, image.width, image.texels);
  }
  return cudaSuccess;
}

}  // namespace kirari::gpu::cuda
