#include "gpu/vulkan/backend/nets/gmfss/key_bytes.h"

#include <algorithm>
#include <array>

#include "gpu/vulkan/compute/kernel_dispatch.h"

namespace kirari::gpu::vk::gmflow {
namespace {

constexpr std::uint32_t kTilesByGroup = 16;

struct KeysPush {
  VkDeviceAddress tokens;
  VkDeviceAddress padding;
  VkDeviceAddress values;
  VkDeviceAddress scales;
  VkDeviceAddress centre;
  VkDeviceAddress order;
  std::uint32_t tiles;
  std::uint32_t images;
};

}  // namespace

void write_key_bytes(Chain& chain, const VkContext& context, const TiledWindows& windows,
                     std::uint32_t images, const BufferView& tokens, const BufferView& centre,
                     const BufferView& keys, std::uint32_t groups) {
  const auto at = [&](const BufferView& view) { return address_of(context, view); };
  chain.reach("gmflow_keys_matrix", {},
              Reached{.reads = std::array{tokens, centre, windows.order}, .writes = std::array{tokens, keys}},
              KeysPush{.tokens = at(tokens),
                       .padding = at(tokens),
                       .values = at(keys),
                       .scales = at(keys),
                       .centre = at(centre),
                       .order = at(windows.order),
                       .tiles = windows.tiles,
                       .images = images},
              {std::min(groups, detail::groups_for(windows.tiles * images, kTilesByGroup)), 1, 1});
}

}  // namespace kirari::gpu::vk::gmflow
