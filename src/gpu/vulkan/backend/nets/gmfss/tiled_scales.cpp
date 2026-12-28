#include "gpu/vulkan/backend/nets/gmfss/tiled_scales.h"

#include <algorithm>
#include <numeric>
#include <vector>

#include "gpu/vulkan/compute/kernel_dispatch.h"
#include "kernels/spec/gmflow_windows.h"

namespace kirari::gpu::vk::gmflow {
namespace {

using kernels::gmflow::Cut;

constexpr std::size_t kInImage = 2;  // TiledWindows::moves, after the plain and the shifted windows

std::vector<std::uint32_t> padding_of(const Cut& cut, int images) {
  std::vector<std::uint32_t> places;
  for (std::size_t image = 0; image < static_cast<std::size_t>(images); ++image)
    for (std::size_t place = 0; place < cut.order.size(); ++place)
      if (cut.order[place] < 0)
        places.push_back(static_cast<std::uint32_t>(image * cut.order.size() + place));
  return places;
}

}  // namespace

const BufferView& TiledScale::moves(const Shifted& shifted, std::size_t block) const {
  const std::size_t to = block + 1 == shifted.size() ? kInImage : shifted[block + 1] ? 1 : 0;
  return of(shifted, block).moves[to];
}

void add_tables(Gathered& all, TiledScales& to, const GmflowScales& sizes, const Shifted& shifted,
                int queries, KeysBy keys) {
  for (std::size_t s = 0; s < sizes.size(); ++s) {
    const GmflowScale& size = sizes[s];
    TiledScale& scale = to[s];
    scale.images = static_cast<std::uint32_t>(size.images);
    // Of each cut then of the image: the place of each token, and how many places an image takes.
    std::array<std::vector<std::uint32_t>, 3> places;
    std::array<std::size_t, 3> strides{};
    std::array<Cut, 2> cuts;
    for (std::size_t w = 0; w < cuts.size(); ++w) {
      cuts[w] = kernels::gmflow::cut(size.height, size.width, size.splits, w != 0);
      places[w] = places_of(cuts[w]);
      strides[w] = cuts[w].order.size();
    }
    strides[kInImage] = static_cast<std::size_t>(size.plane());
    places[kInImage].resize(strides[kInImage]);
    std::iota(places[kInImage].begin(), places[kInImage].end(), 0U);
    const auto rows = static_cast<std::uint32_t>(std::max(strides[0], strides[1]) * scale.images);
    scale.rows = std::size_t{detail::groups_for(rows, kPassRows)} * kPassRows;
    const std::size_t first = shifted[0] ? 1 : 0;
    all.add(scale.entry, places[first]);
    scale.stride = static_cast<std::uint32_t>(strides[first]);
    for (std::size_t w = 0; w < cuts.size(); ++w) {
      TiledWindows& windows = scale.windows[w];
      windows.tiles = static_cast<std::uint32_t>(cuts[w].tiles());
      all.add(windows.order, cuts[w].order);
      const std::vector<std::uint32_t> padding = padding_of(cuts[w], size.images);
      windows.padded = static_cast<std::uint32_t>(padding.size());
      if (!padding.empty()) all.add(windows.padding, padding);
      for (std::size_t cross = 0; cross < 2; ++cross) {
        const std::vector<std::uint32_t> jobs =
            attention_tile_jobs(cuts[w], size.images, queries, cross != 0, keys);
        windows.count = static_cast<std::uint32_t>(jobs.size() / 4);
        all.add(windows.jobs[cross], jobs);
      }
      for (std::size_t m = 0; m < windows.moves.size(); ++m)
        all.add(windows.moves[m], moves(cuts[w], places[m], strides[m], size.images, scale.rows));
    }
  }
}

}  // namespace kirari::gpu::vk::gmflow
