#include "gpu/vulkan/backend/nets/entry.h"

#include <algorithm>
#include <format>

#include "gpu/vulkan/backend/net/tile_place.h"
#include "gpu/vulkan/compute/refuse.h"
#include "kernels/ref/half.h"

namespace kirari::gpu::vk {
namespace {

constexpr std::size_t kTile = 16;
constexpr std::size_t kTaps = 9;

constexpr std::size_t tiles_of(std::size_t channels) {
  return (channels + kTile - 1) / kTile;
}
constexpr std::uint32_t tiles(int channels) {
  return static_cast<std::uint32_t>(tiles_of(static_cast<std::size_t>(std::max(channels, 1))));
}

}  // namespace

std::uint32_t entry_shared_bytes(const EntryCut& cut, int in_channels) {
  // The two rows of a step, twice, two vectors per point and tile; then a tile of outputs per subgroup.
  return 16 * ((4 * tiles(in_channels) * 2 * 32 * cut.columns) + cut.lanes());
}

EntryCut entry_cut(const net::Target& target, int in_channels, int out_channels) {
  // The registers of a subgroup keep eighteen tiles of weights beside what the texture units bring: those of
  // thirty-two outputs for sixteen inputs, of sixteen for thirty-two.
  EntryCut cut{.shares = std::max(1U, tiles(out_channels) * tiles(in_channels) / 2),
               .weights_columns = target.weights_columns,
               .form = net::matrix_form(target)};
  // The eight subgroups of a unit, in several groups where a wider strip would not fit the shared memory.
  constexpr std::uint32_t kSubgroups = 8;
  cut.columns = std::clamp(kSubgroups / cut.shares, 1U, 4U);
  while (cut.columns > 1 && entry_shared_bytes(cut, in_channels) > target.max_shared_memory) cut.columns /= 2;
  const std::uint32_t at_once = std::max(1U, kSubgroups / (cut.columns * cut.shares));
  if (target.compute_units != 0) cut.groups = target.compute_units * at_once;
  return cut;
}

std::expected<KernelWeights, Refusal> entry_weights(const net::ConvHead& head,
                                                    std::span<const std::size_t> places, bool columns) {
  const std::size_t ci = places.size();
  if (ci == 0 || static_cast<std::size_t>(head.in_channels) != ci || head.out_channels <= 0 ||
      head.weights.size() != static_cast<std::size_t>(head.out_channels) * ci * kTaps ||
      head.bias.size() != static_cast<std::size_t>(head.out_channels) || head.alpha < 0.0F ||
      head.alpha > 1.0F)
    return refuse(RefusalCode::ShapeInvalid, std::format("first Conv {} → {} outside the kernel by matrices",
                                                         head.in_channels, head.out_channels));
  const auto co = static_cast<std::size_t>(head.out_channels);
  const std::size_t inputs = tiles_of(std::ranges::max(places) + 1);
  const std::size_t outputs = tiles_of(co);
  KernelWeights out;
  out.weights.assign(kTaps * inputs * outputs * kTile * kTile, 0);
  for (std::size_t o = 0; o < co; ++o) {
    for (std::size_t c = 0; c < ci; ++c) {
      const std::size_t i = places[c];
      const std::size_t in_tile = net::tile_place(i % kTile, o % kTile, columns);
      for (std::size_t tap = 0; tap < kTaps; ++tap)
        out.weights[((((tap * inputs) + (i / kTile)) * outputs + (o / kTile)) * kTile * kTile) + in_tile] =
            kernels::ref::float_to_half(head.weights[(((o * ci) + c) * kTaps) + tap]);
    }
  }
  std::vector<float> row = head.bias;
  row.resize(outputs * kTile, 0.0F);
  for (std::size_t i = 0; i < kTile; ++i) out.bias.insert(out.bias.end(), row.begin(), row.end());
  out.bias.push_back(head.alpha);
  return out;
}

}  // namespace kirari::gpu::vk
