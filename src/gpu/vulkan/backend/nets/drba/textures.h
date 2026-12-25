// The images that the glues of fused DistilDRBA sample (kernels/glsl/drba_fused_glue.glsl), of the two kinds
// of fused RIFE (nets/rife/textures.h):
//
//   - the three images of a trio with their encodings, each in its slot (gpu/image_ring.h), at the sizes
//     of the inputs of the blocks, a sixteenth, an eighth and a quarter: the colours on ten bits, the
//     encoding by four channels in float16, but at a sixteenth, where the glue samples that of a quarter. The
//     end warps the images themselves from their planes, in full precision;
//   - what blocks 0 and 1 find, each for the glue that follows it alone, at a sixteenth and at an eighth: the
//     flow, the mask and the eight attributes.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/nets/rife/textures.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"
#include "kernels/spec/drba_fused.h"

namespace kirari::gpu::vk {

// The layers of the image that holds the encoding of an image, at one size.
inline constexpr std::size_t kDrbaEncodingTexels = kernels::kDrbaFusedEncodeChannels / 4;

class DrbaTextures {
 public:
  // For images of height × width that the split takes. Refusal: those of ImageSet::create.
  static std::expected<DrbaTextures, Refusal> create(VkContext& context, MemoryAllocator& memory, int height,
                                                     int width);

  int height() const { return height_; }
  int width() const { return width_; }
  std::uintptr_t key() const { return set_.key(); }
  // The image of the encoding of a slot, at an eighth of the image or at a quarter.
  VkImage encoding(unsigned slot, bool eighth) const;

  // To write: the colours of a slot at an eighth, a quarter and a sixteenth; its encoding at a quarter and at
  // an eighth, four channels to a layer; what block k < 2 finds.
  std::array<VkImageView, kernels::kDrbaFusedBlocks> stored_colors(unsigned slot) const;
  std::array<VkImageView, 2> stored_encoding(unsigned slot) const;
  BlockTable stored_table(int k) const;
  // To sample: the colours and the encoding of each image of the trio at the size of X_k, the first image in
  // slot first; what block k < 2 found. For X_0, the encodings of X_2.
  std::array<VkImageView, kernels::kDrbaFusedImages * (1 + kDrbaEncodingTexels)> images(int k,
                                                                                        unsigned first) const;
  std::array<VkImageView, 4> found(int k) const;

 private:
  DrbaTextures(ImageSet set, int height, int width) : set_(std::move(set)), height_(height), width_(width) {}

  ImageSet set_;
  int height_ = 0;
  int width_ = 0;
};

}  // namespace kirari::gpu::vk
