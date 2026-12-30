#include "gpu/vulkan/backend/nets/gmfss/splats.h"

#include <cstdint>
#include <cstdlib>
#include <utility>
#include <vector>

#include "gpu/vulkan/backend/nets/gmfss/chain.h"
#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/rife_fused.h"

namespace kirari::gpu::vk {
namespace {

using detail::groups_for;
using kernels::fused_align;

constexpr VkDeviceSize kHalf = sizeof(std::uint16_t), kWord = sizeof(std::uint32_t);
constexpr VkDeviceSize kEntry = 2 * kWord;  // of the index: a source and its weight
constexpr std::uint32_t kWordChannels = 8;  // of the features, read by words of sixteen bytes

// The groups of the shaders.
constexpr std::uint32_t kSources = 256, kAcross = 32, kFeaturesAcross = 8, kDown = 4, kPass = 64;
constexpr std::uint32_t kBands = 4;  // of the features of the first level, half as many at the next one

struct IndexPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t side;
};
struct FeaturesPush {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t words;
  std::uint32_t side;
  std::uint32_t first;
};

int feature_channels(std::size_t level) {
  return level == 0 ? kernels::kGmfssFeaturePlanes
                    : kernels::gmfss_warped_channels(static_cast<int>(level) + 1);
}

// Views laid one after the other in a buffer still to be made.
class Laid {
 public:
  void add(BufferView& view, VkDeviceSize bytes) {
    view = {.buffer = VK_NULL_HANDLE, .offset = size_, .size = bytes};
    size_ = fused_align(size_ + bytes);
    views_.push_back(&view);
  }
  VkDeviceSize size() const { return size_; }
  std::expected<Buffer, Refusal> make(VkContext& context, MemoryAllocator& memory) const {
    auto buffer = Buffer::create(context, memory, size_, MemoryUse::Device);
    if (buffer)
      for (BufferView* view : views_) view->buffer = buffer->handle();
    return buffer;
  }

 private:
  VkDeviceSize size_ = 0;
  std::vector<BufferView*> views_;
};

}  // namespace

// --- Memory ---

std::expected<std::unique_ptr<GmfssSplats>, Refusal> GmfssSplats::create(VkContext& context,
                                                                         MemoryAllocator& memory, int height,
                                                                         int width, bool images_by_pixel) {
  if (!context.caps().enabled.shader_float16 || !context.caps().enabled.storage_buffer_16bit)
    return refuse(RefusalCode::FeatureUnavailable, "GMFSS's splats: float16 compute missing");
  std::unique_ptr<GmfssSplats> made(new GmfssSplats(height, width, images_by_pixel));
  if (auto ok = made->allocate(context, memory); !ok) return std::unexpected(ok.error());
  return made;
}

Done GmfssSplats::allocate(VkContext& context, MemoryAllocator& memory) {
  const auto pixels = [&](std::size_t level) {
    return static_cast<VkDeviceSize>(height_ >> level) * static_cast<VkDeviceSize>(width_ >> level);
  };
  Laid index;
  for (std::array<Index, kLevels>& side : index_)
    for (std::size_t level = 0; level < kLevels; ++level)
      index.add(side[level].counts, pixels(level) * kWord);
  const VkDeviceSize counted = index.size();
  index.add(sides_, 2 * sizeof(float));
  index.add(time_, kWord);
  for (std::array<Index, kLevels>& side : index_) {
    for (std::size_t level = 0; level < kLevels; ++level) {
      index.add(side[level].listed, pixels(level) * kernels::kGmfssListed * kEntry);
      index.add(side[level].heads, pixels(level) * kWord);
      index.add(side[level].chained, pixels(level) * 4 * kEntry);
    }
  }
  auto index_buffer = index.make(context, memory);
  if (!index_buffer) return std::unexpected(std::move(index_buffer.error()));
  index_buffer_.emplace(std::move(*index_buffer));
  counts_ = {.buffer = index_buffer_->handle(), .offset = 0, .size = counted};
  time_.size = kHalf;

  Laid grid;
  constexpr VkDeviceSize kImage = kernels::kGmfssImagePlanes;
  grid.add(middle_, pixels(0) * kImage * kHalf);
  grid.add(grid_[0], pixels(0) * (images_by_pixel_ ? 16 : 3 * kImage) * kHalf);
  for (std::size_t level = 0; level < kLevels; ++level)
    grid.add(grid_[1 + level],
             pixels(level) * 2 * static_cast<VkDeviceSize>(feature_channels(level)) * kHalf);
  auto grid_buffer = grid.make(context, memory);
  if (!grid_buffer) return std::unexpected(std::move(grid_buffer.error()));
  grid_buffer_.emplace(std::move(*grid_buffer));
  return {};
}

// --- Recordings ---

Done GmfssSplats::record_instant(Recorder& recorder, PipelineCache& pipelines, const BufferView& t) const {
  return detail::run(pipelines, recorder, "gmfss_instant", Precision::F32, {}, std::array{time_, sides_, t},
                     {}, {}, {1, 1, 1});
}

std::vector<Recorder::Piece> GmfssSplats::pieces(PipelineCache& pipelines,
                                                 const std::array<Side, 2>& sides) const {
  const bool old = std::getenv("KIRARI_AB_SPLAT") != nullptr;  // LAB
  std::vector<Recorder::Piece> pieces{[this](Recorder& r) { return r.fill(counts_, 0); }};
  for (std::uint32_t side = 0; side < 2; ++side) {
    for (std::size_t level = 0; level < kLevels; ++level) {
      pieces.push_back([=, this, &pipelines, motion = sides[side].motions[level]](Recorder& r) {
        const auto [w, h] = size(level);
        const Index& to = index_[side][level];
        return gmflow::Chain(r, pipelines)
            .run("gmfss_index", {}, std::array{motion, sides_, to.counts, to.listed, to.heads, to.chained},
                 IndexPush{.width = w, .height = h, .side = side}, {groups_for(w * h, kSources), 1, 1})
            .done();
      });
    }
  }
  for (std::uint32_t side = 0; side < 2; ++side) {
    for (std::size_t level = 0; level < kLevels; ++level) {
      const std::uint32_t rows = groups_for(size(level)[1], kDown), band = groups_for(rows, kBands >> level);
      for (std::uint32_t first = 0; first < rows; first += band) {
        pieces.push_back([=, this, &pipelines, features = sides[side].features[level]](Recorder& r) {
          const auto [w, h] = size(level);
          const auto channels = static_cast<std::uint32_t>(feature_channels(level));
          const Index& from = index_[side][level];
          // The bands and the sides write apart.
          return gmflow::Chain(r, pipelines)
              .run(old ? "gmfss_sum_features_old" : "gmfss_sum_features", {},
                   std::array{from.counts, from.listed, from.heads, from.chained, features, grid_[1 + level]},
                   FeaturesPush{.width = w,
                                .height = h,
                                .words = channels / kWordChannels,
                                .side = side,
                                .first = first * kDown},
                   {groups_for(w, old ? 32 : kFeaturesAcross), std::min(band, rows - first),
                    groups_for(channels, old ? 32 : kPass)})
              .done();
        });
      }
    }
  }
  return pieces;
}

Done GmfssSplats::record_images(Recorder& recorder, PipelineCache& pipelines,
                                const std::array<Side, 2>& sides) const {
  gmflow::Chain chain(recorder, pipelines);
  const auto [w, h] = size(0);
  for (std::uint32_t side = 0; side < 2; ++side) {
    const Index& from = index_[side][0];
    // The two sides write apart.
    chain.run(
        "gmfss_sum_images", gmflow::flag(images_by_pixel_),
        std::array{from.counts, from.listed, from.heads, from.chained, sides[side].image, middle_, grid_[0]},
        IndexPush{.width = w, .height = h, .side = side}, {groups_for(w, kAcross), groups_for(h, kDown), 1},
        side == 0 ? DispatchOrder::AfterPrevious : DispatchOrder::BesidePrevious);
  }
  return chain.done();
}

}  // namespace kirari::gpu::vk
