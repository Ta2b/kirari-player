// The splats of GMFSS Fortuna Union's fusion on the Vulkan backend (kernels/spec/gmfss.h), written where its
// GridNet reads them: the images and the features that both sides push to an instant. First an index of the
// six motions, for each pixel the sources that reach it and their weights (kernels/glsl/gmfss_index.glsl);
// then the sums, which follow it. Reference: kernels/ref/gmfss.cpp.
#pragma once

#include <array>
#include <cstddef>
#include <expected>
#include <memory>
#include <optional>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/compute/buffer.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/memory.h"
#include "gpu/vulkan/compute/pipeline.h"
#include "gpu/vulkan/compute/recording.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/spec/gmfss.h"

namespace kirari::gpu::vk {

class GmfssSplats {
 public:
  static constexpr std::size_t kLevels = kernels::kGmfssLevels;

  // What a side pushes: its image and its motions in planes, its features by pixel.
  struct Side {
    BufferView image;
    std::array<BufferView, kLevels> features;
    std::array<BufferView, kLevels> motions;
  };
  // What the GridNet reads: the images of the first side, of the IFNet and of the second side, in planes or
  // by pixel, sixteen channels then; the features of both sides at each level, by pixel.
  using Grid = std::array<BufferView, 1 + kLevels>;

  // Of a height × width fusion. Refused: FeatureUnavailable (float16 compute missing), those of the
  // allocations.
  static std::expected<std::unique_ptr<GmfssSplats>, Refusal> create(VkContext& context,
                                                                     MemoryAllocator& memory, int height,
                                                                     int width, bool images_by_pixel);
  GmfssSplats(const GmfssSplats&) = delete;
  GmfssSplats& operator=(const GmfssSplats&) = delete;

  const Grid& grid() const { return grid_; }
  const BufferView& time() const { return time_; }      // the instant, for the IFNet
  const BufferView& middle() const { return middle_; }  // where it writes its image, in planes

  // The instant t of [0, 1], a float, for what is recorded below: a recording of its own.
  Done record_instant(Recorder& recorder, PipelineCache& pipelines, const BufferView& t) const;
  // The index of the six motions at that instant, then the sums of the features, by bands of rows: in small
  // pieces, for Recorder::beside. These splats and pipelines must outlive them.
  std::vector<Recorder::Piece> pieces(PipelineCache& pipelines, const std::array<Side, 2>& sides) const;
  // The sums of the images, once the pieces are recorded and the IFNet has written its image.
  Done record_images(Recorder& recorder, PipelineCache& pipelines, const std::array<Side, 2>& sides) const;

 private:
  // The index of a motion.
  struct Index {
    BufferView counts;
    BufferView listed;
    BufferView heads;
    BufferView chained;
  };

  GmfssSplats(int height, int width, bool images_by_pixel)
      : height_(height), width_(width), images_by_pixel_(images_by_pixel) {}
  Done allocate(VkContext& context, MemoryAllocator& memory);
  // The width and the height of a level.
  std::array<std::uint32_t, 2> size(std::size_t level) const {
    return {static_cast<std::uint32_t>(width_ >> level), static_cast<std::uint32_t>(height_ >> level)};
  }

  int height_;
  int width_;
  bool images_by_pixel_;
  std::array<std::array<Index, kLevels>, 2> index_;
  BufferView counts_;  // of the six motions
  BufferView sides_;   // the instant of each side
  BufferView time_;
  BufferView middle_;
  Grid grid_;
  std::optional<Buffer> index_buffer_;
  std::optional<Buffer> grid_buffer_;
};

}  // namespace kirari::gpu::vk
