// The input of blocks 1 and 2 of fused TemporalFix computed with the first Conv of the block, in one launch
// per support, on cooperative matrices (shaders/tfix_fused_entry_matrix.comp) or on packed halves
// (shaders/tfix_fused_entry.comp), instead of a glue that writes it and a piece that reads it back: 200 MB
// for block 2 at 1080p and full size. What the block before gives goes through images as large as its own
// input, which the texture units enlarge (glsl/tfix_fused_found.comp).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <optional>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/backend/net/head_split.h"
#include "gpu/vulkan/backend/net/program.h"
#include "gpu/vulkan/backend/nets/entry.h"
#include "gpu/vulkan/backend/nets/kernel_weights.h"
#include "gpu/vulkan/backend/nets/tfix/steps.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/vulkan.h"

namespace kirari::gpu::vk {

inline constexpr std::size_t kTfixEntries = 2;

// What blocks 1 and 2 are given for each support, three images each: the flow so far, the mask and an
// attribute, four attributes, the last three.
class TfixFound {
 public:
  static constexpr std::size_t kImages = 3;
  using Views = std::array<VkImageView, kImages>;

  // For a network of height × width. Refusal: those of ImageSet::create.
  static std::expected<TfixFound, Refusal> create(VkContext& context, MemoryAllocator& memory, int height,
                                                  int width);
  Views stored(int block, int support) const;
  Views sampled(int block, int support) const;

 private:
  explicit TfixFound(ImageSet images) : images_(std::move(images)) {}
  ImageSet images_;
};

// The kernel of a device.
struct TfixEntryCut {
  bool matrices = false;
  EntryCut tiles;             // of the kernel by matrices, but for its groups
  std::uint32_t groups = 48;  // of the six launches of a block together
};
// Nothing when no kernel runs on this device or takes the first Conv of this block: its piece keeps it.
std::optional<TfixEntryCut> tfix_entry_cut(const net::Target& target, int block, const net::ConvHead& conv);
// The weights of the Conv in the order in which the kernel reads them; after them, the slope. Refusal:
// ShapeInvalid.
std::expected<KernelWeights, Refusal> tfix_entry_weights(const net::ConvHead& conv, const TfixEntryCut& cut);

// What the block before gives to block 1 or 2, for the six supports, from the zone to window.found.
Done record_tfix_fused_found(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             int block);
// From there and from the frames, the output of the first Conv of the block in the zone, in Nhwc16, for the
// six supports.
Done record_tfix_fused_entry(PipelineCache& pipelines, Recorder& recorder, const TfixWindow& window,
                             int block, const TakenWeights& weights, const TfixEntryCut& cut);

}  // namespace kirari::gpu::vk
