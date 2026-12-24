// The memory and the textures of images (texel.h).
#include "gpu/nvidia/kernels/texel.h"

namespace kirari::gpu::cuda {
namespace {

constexpr std::size_t kBase = 512;  // what the address of a texture is a multiple of, at most
constexpr std::size_t kInBase = kBase / sizeof(std::uint32_t);
constexpr std::size_t kMostKept = 32;

cudaChannelFormatDesc format_of(Texels texels) {
  constexpr auto kFloat = cudaChannelFormatKindFloat;
  switch (texels) {
    case Texels::kColours:
      return {10, 10, 10, 2, cudaChannelFormatKindUnsignedNormalized1010102};
    case Texels::kHalves:
      return cudaCreateChannelDesc(16, 16, 0, 0, kFloat);
    case Texels::kColoursInHalves:
      return cudaCreateChannelDesc(16, 16, 16, 16, kFloat);
    case Texels::kOneHalf:
      break;
  }
  return cudaCreateChannelDesc(16, 0, 0, 0, kFloat);
}

std::size_t row_bytes(const TexelImage& image) {
  return static_cast<std::size_t>(texel_row(image.width, image.texels)) *
         static_cast<std::size_t>(texel_bytes(image.texels));
}

}  // namespace

cudaError_t texture_on(const void* texels, const TexelImage& image, Outside outside,
                       cudaTextureObject_t& to) {
  cudaResourceDesc from{};
  from.resType = cudaResourceTypePitch2D;
  // NOLINTNEXTLINE(cppcoreguidelines-pro-type-const-cast): the description of a resource is not const
  from.res.pitch2D.devPtr = const_cast<void*>(texels);
  from.res.pitch2D.desc = format_of(image.texels);
  from.res.pitch2D.width = static_cast<std::size_t>(image.width);
  from.res.pitch2D.height = static_cast<std::size_t>(image.height);
  from.res.pitch2D.pitchInBytes = row_bytes(image);
  cudaTextureDesc read{};
  read.addressMode[0] = read.addressMode[1] =
      outside == Outside::kZeros ? cudaAddressModeBorder : cudaAddressModeClamp;
  read.filterMode = cudaFilterModeLinear;
  read.readMode = cudaReadModeElementType;  // the colours are normalised by their format
  return cudaCreateTextureObject(&to, &from, &read, nullptr);
}

std::size_t Textures::stride(int height, int width, Texels texels) {
  const std::size_t bytes = static_cast<std::size_t>(height) * row_bytes({height, width, texels});
  return (bytes + kBase - 1) / kBase * kInBase;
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

cudaError_t KeptTextures::on(const void* texels, const TexelImage& image, cudaTextureObject_t& to) {
  for (const Kept& kept : kept_) {
    if (kept.texels == texels && kept.image == image) {
      to = kept.texture;
      return cudaSuccess;
    }
  }
  if (kept_.size() == kMostKept) {  // those of images long gone, that a launch under way may still read
    if (const cudaError_t error = cudaDeviceSynchronize(); error != cudaSuccess) return error;
    clear();
  }
  if (const cudaError_t error = texture_on(texels, image, Outside::kRepeated, to); error != cudaSuccess)
    return error;
  kept_.push_back({texels, image, to});
  return cudaSuccess;
}

void KeptTextures::clear() {
  for (const Kept& kept : kept_) static_cast<void>(cudaDestroyTextureObject(kept.texture));
  kept_.clear();
}

}  // namespace kirari::gpu::cuda
