// The images that the glues of fused RIFE sample (kernels/glsl/rife_fused_glue.glsl). A texture unit blends
// the four texels around a point in one fetch, at weights in 256ths; read in buffers, these texels were most
// of the glues' time. Two kinds, as in the CUDA engine (gpu/nvidia/nets/rife/frames.h, tables.h):
//
//   - the two images of the pair with their encodings, each in its slot (gpu/image_ring.h): the colours on
//   ten
//     bits, the encoding in float16, and once more the texels that the first block reads. The end warps the
//     image itself from its planes, in full precision;
//   - what the blocks find, at the size where they find it, in three tables at 1/8, 1/4 and 1/2 of the image:
//     the flow, the sum of those of the blocks of this reduction, then the mask and the eight attributes of
//     the last of them, for the next glue. Three flow fetches at most give the flow so far, whatever the
//     number of blocks.
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <utility>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/image.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/vulkan.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {

inline constexpr int kRifeTables = 3;

// The first block reads four pixels in each square of 8 × 8, stored next to each other
// (kernels/glsl/rife_fused_first.glsl): a side of its images holds this many times fewer, and they reduce by
// a quarter of the reduction (rife_sampled_reduce).
inline constexpr std::uint32_t kRifeFirstSquare = 4;
constexpr int rife_sampled_reduce(const kernels::RifeFusedPlan& plan, int k) {
  return k == 0 ? plan.reduce[0] / static_cast<int>(kRifeFirstSquare)
                : plan.reduce[static_cast<std::size_t>(k)];
}

// The table of the blocks of an input reduction 8, 4 or 2.
constexpr int rife_table(int reduce) {
  return reduce == 8 ? 0 : reduce == 4 ? 1 : 2;
}
// How many tables hold the flow so far before block k ≥ 1 (for the end, before the last block).
constexpr int rife_tables_before(const kernels::RifeFusedPlan& plan, int k) {
  return rife_table(plan.reduce[static_cast<std::size_t>(k) - 1]) + 1;
}
// Block k finds the table of its reduction written by the block before it: it adds its flow to it.
constexpr bool rife_table_shared(const kernels::RifeFusedPlan& plan, int k) {
  const auto i = static_cast<std::size_t>(k);
  return k > 0 && plan.reduce[i] == plan.reduce[i - 1];
}
// A split that the tables hold: each block at the reduction of the one before it or at half of it, from 8 to
// 1 (the last block, whose flow goes to the end without a table).
constexpr bool rife_tables_hold(const kernels::RifeFusedPlan& plan) {
  if (!kernels::rife_fused_plan_valid(plan) || plan.reduce[0] != 8) return false;
  for (std::size_t k = 1; k < static_cast<std::size_t>(plan.blocks); ++k)
    if (plan.reduce[k] != plan.reduce[k - 1] && 2 * plan.reduce[k] != plan.reduce[k - 1]) return false;
  return plan.reduce[static_cast<std::size_t>(plan.blocks) - 2] == 2;
}

// Where a kernel stores what a block found (rife_fused_tables.glsl): the flow, the mask and attributes 0 to
// 2, attributes 3 to 6, then the last, images of height × width. Fused DistilDRBA has its own
// (nets/drba/textures.h).
struct BlockTable {
  std::uintptr_t key = 0;  // of their set (ImageSet::key)
  std::array<VkImageView, 4> stored{};
  int height = 0;
  int width = 0;
  bool add = false;  // the flow adds to the one that the table holds
};

class RifeTextures {
 public:
  // For images of height × width, multiples of 8. Refusal: those of ImageSet::create.
  static std::expected<RifeTextures, Refusal> create(VkContext& context, MemoryAllocator& memory, int height,
                                                     int width);

  int height() const { return height_; }
  int width() const { return width_; }
  std::uintptr_t key() const { return set_.key(); }
  // The colours and the encoding of each slot, the four images of each table, in the order below, then what
  // the first block reads of each slot (tests).
  const ImageSet& set() const { return set_; }

  // To write: the colours then the encoding of a slot, and the same for the first block; what block k finds.
  std::array<VkImageView, 4> stored_image(unsigned slot) const;
  BlockTable stored_table(const kernels::RifeFusedPlan& plan, int k) const;
  // To sample: what block k reads of the colours and the encoding of A, in slot first, then of B; the flows;
  // what the last block found, in table.
  std::array<VkImageView, 4> images(unsigned first, int k) const;
  std::array<VkImageView, kRifeTables> flows() const;
  std::array<VkImageView, 3> found(int table) const;

 private:
  RifeTextures(ImageSet set, int height, int width) : set_(std::move(set)), height_(height), width_(width) {}

  ImageSet set_;
  int height_ = 0;
  int width_ = 0;
};

}  // namespace kirari::gpu::vk
