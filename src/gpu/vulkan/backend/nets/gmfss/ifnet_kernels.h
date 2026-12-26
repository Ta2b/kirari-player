// The kernels of GMFSS Fortuna Union's IFNet between its blocks of convolutions, on the Vulkan backend
// (kernels/spec/gmfss.h): the half images as texels, the input of a block, what it found, then the image.
// They are those of fused RIFE (nets/rife) without the encodings and the attributes, which this network does
// not have. The first layer of a block goes with its input on cooperative matrices, and its last one with
// what it found there and on the cards whose registers hold the weights.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/entry.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/rife/ends.h"
#include "gpu/vulkan/backend/nets/rife/held.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "gpu/vulkan/compute/vulkan.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

// What they sample (kernels/glsl/gmfss_ifnet.glsl): the half images, then what each block found, its flows
// and its mask at the size of its input.
class IfnetTextures {
 public:
  static constexpr std::size_t kImages = 2;
  static constexpr std::size_t kBlocks = kernels::kGmfssIfnetBlocks;

  // For half images of height × width. Refused: ShapeInvalid (not multiples of 32), those of
  // ImageSet::create.
  static std::expected<IfnetTextures, Refusal> create(VkContext& context, MemoryAllocator& memory, int height,
                                                      int width);

  int height() const { return height_; }
  int width() const { return width_; }
  std::uintptr_t key() const { return set_.key(); }
  // The images, the flows of each block, then their masks.
  const ImageSet& set() const { return set_; }

  std::array<VkImageView, kImages> stored_images() const;
  // The flows and the mask of a block.
  std::array<VkImageView, 2> stored_found(int block) const;
  // The images, then the flows and the masks of the first three blocks.
  std::array<VkImageView, kImages + (2 * (kBlocks - 1))> before_last() const;
  // The same, then those of the last one.
  std::array<VkImageView, kImages + (2 * kBlocks)> all() const;

 private:
  IfnetTextures(ImageSet set, int height, int width) : set_(std::move(set)), height_(height), width_(width) {}

  ImageSet set_;
  int height_ = 0;
  int width_ = 0;
};

// The half images a and b, in planes, as texels.
Done record_ifnet_texels(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                         const BufferView& a, const BufferView& b);

// The input of a block: by pixel, sixteen channels, or in planes. time: the instant, a half.
Done record_ifnet_entry(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        int block, const BufferView& time, const BufferView& x, bool by_pixel);
// The input of a block and its first Conv, of `channels` outputs, on cooperative matrices; its weights, those
// of entry_weights; then its launch, which writes them by pixel into head.
EntryCut ifnet_entry_cut(const net::Target& target, int block, int channels);
std::expected<KernelWeights, Refusal> ifnet_entry_weights(const net::ConvHead& head, bool columns);
Done record_ifnet_entry_matrix(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                               int block, const BufferView& time, const TakenWeights& weights,
                               const BufferView& head, const EntryCut& cut);

// The output of a block as its network writes it for record_ifnet_found (net::output_by_phase): groups of so
// many values.
inline constexpr int kIfnetPhaseGroup = 8;
// What a block found, from its output.
Done record_ifnet_found(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        int block, const BufferView& y);
// The same from the features before its last layer, by pixel: on cooperative matrices (rife_end_cut and
// rife_end_weights, of a motion), or on the cards whose registers hold the weights (rife_held_end_cut,
// rife_held_end_weights).
Done record_ifnet_found_matrix(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                               int block, const BufferView& feature, const TakenWeights& weights,
                               const RifeEndCut& cut);
Done record_ifnet_found_held(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                             int block, const BufferView& feature, const TakenWeights& weights,
                             const RifeHeldEndCut& cut);

// The image, in planes, from what the four blocks found.
Done record_ifnet_image(PipelineCache& pipelines, Recorder& recorder, const IfnetTextures& textures,
                        const BufferView& image);

}  // namespace kirari::gpu::vk
