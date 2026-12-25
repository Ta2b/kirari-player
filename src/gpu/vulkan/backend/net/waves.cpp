// The waves of a chain of layers; the contract is in waves.h.
#include "gpu/vulkan/backend/net/waves.h"

#include <algorithm>
#include <limits>

namespace kirari::gpu::vk::net {
namespace {

constexpr std::size_t kNone = std::numeric_limits<std::size_t>::max();

// What the rings must know of the output of a layer. In the frame of a wave (row 0: the first row of its
// first layer), the layer writes the rows [−lag, band − lag) and its readers go back to row −depth: before
// it runs, the rows [−depth, −lag) of the wave before wait there, and after its last reader the rows
// [band − depth, band − lag) wait for the next wave.
struct Life {
  std::int64_t lag = 0;
  std::int64_t depth = 0;
  std::size_t last_reader = 0;
};

std::size_t producer_of(std::span<const WaveLayer> layers, std::size_t reader, std::uint32_t tensor) {
  for (std::size_t p = reader; p-- > 0;)
    if (layers[p].writes == tensor) return p;
  return kNone;
}

std::vector<Life> lives_of(std::span<const WaveLayer> layers) {
  std::vector<Life> lives(layers.size());
  for (std::size_t i = 0; i < layers.size(); ++i) {
    for (const WaveLayer::Read& read : layers[i].reads) {
      if (const std::size_t p = producer_of(layers, i, read.tensor); p != kNone)
        lives[i].lag = std::max(lives[i].lag, lives[p].lag + read.radius);
    }
    lives[i].depth = lives[i].lag;
    lives[i].last_reader = i;
    for (const WaveLayer::Read& read : layers[i].reads) {
      if (const std::size_t p = producer_of(layers, i, read.tensor); p != kNone) {
        lives[p].depth = std::max(lives[p].depth, lives[i].lag + read.radius);
        lives[p].last_reader = i;
      }
    }
  }
  return lives;
}

// Whether the output of a layer may take, row for row, the place of a tensor that this layer reads last.
bool replaces(const WaveLayer& layer, std::uint32_t tensor) {
  return std::ranges::all_of(layer.reads, [&](const WaveLayer::Read& read) {
    return read.tensor != tensor || (read.in_place && read.radius == 0);
  });
}

// The shift of the output of layer i in a ring that already takes the outputs members, or nothing if one of
// them is still read by then. Rows that wait for a layer further on stay below those written meanwhile:
// shift − lag ≤ shift' − depth' for each earlier member.
std::optional<std::int64_t> shift_in(std::span<const WaveLayer> layers, std::span<const Life> lives,
                                     std::span<const WavePlace> places, std::span<const std::size_t> members,
                                     std::size_t i) {
  std::int64_t highest = std::numeric_limits<std::int64_t>::max();
  std::optional<std::int64_t> same;
  for (const std::size_t m : members) {
    if (lives[m].last_reader > i) return std::nullopt;
    if (lives[m].last_reader == i) {
      if (!replaces(layers[i], layers[m].writes)) return std::nullopt;
      same = places[m].shift;
    }
    highest = std::min(highest, places[m].shift + lives[i].lag - lives[m].depth);
  }
  if (same) return *same <= highest ? same : std::nullopt;
  return highest;
}

}  // namespace

WaveRows WavePlan::rows(std::uint32_t wave, std::size_t layer) const {
  const auto inside = [&](std::uint64_t row) {
    return static_cast<std::uint32_t>(
        std::min<std::uint64_t>(row - std::min<std::uint64_t>(row, lag[layer]), height));
  };
  const std::uint64_t top = std::uint64_t{wave} * band;
  return {.from = inside(top), .to = wave + 1 == waves ? height : inside(top + band)};
}

std::optional<WavePlan> plan_waves(std::span<const WaveLayer> layers, std::uint32_t height,
                                   std::uint32_t waves) {
  if (layers.empty() || waves < 2) return std::nullopt;
  const std::vector<Life> lives = lives_of(layers);
  WavePlan plan;
  plan.height = height;
  plan.waves = waves;
  plan.places.resize(layers.size());
  for (const Life& life : lives) plan.lag.push_back(static_cast<std::uint32_t>(life.lag));

  // The first ring where the output of a layer finds room, a new one otherwise.
  std::vector<std::vector<std::size_t>> members;
  for (std::size_t i = 0; i < layers.size(); ++i) {
    if (layers[i].whole) continue;
    std::size_t ring = 0;
    std::optional<std::int64_t> shift;
    while (ring < members.size() && !(shift = shift_in(layers, lives, plan.places, members[ring], i))) ++ring;
    if (ring == members.size()) members.emplace_back();
    members[ring].push_back(i);
    plan.places[i] = {.ring = static_cast<std::uint32_t>(ring), .shift = shift.value_or(0)};
  }

  // The rows of a ring beyond those of a wave, and those that the last wave may have beyond a wave: it goes
  // to the bottom of the image, while the rows of the layers still to come wait.
  std::vector<std::int64_t> beyond;
  std::int64_t last = std::numeric_limits<std::int64_t>::max();
  for (const std::vector<std::size_t>& ring : members) {
    std::int64_t up = std::numeric_limits<std::int64_t>::min();
    std::int64_t down = up;
    for (const std::size_t m : ring) {
      up = std::max(up, plan.places[m].shift - lives[m].lag);
      down = std::max(down, lives[m].depth - plan.places[m].shift);
    }
    beyond.push_back(up + down);
    std::int64_t held = std::numeric_limits<std::int64_t>::min();
    std::int64_t highest = held;
    for (const std::size_t m : ring) {
      highest = std::max(highest, plan.places[m].shift);
      held = std::max(held, highest + lives[m].depth - plan.places[m].shift);
    }
    last = std::min(last, up + down - held);
  }
  if (members.empty()) last = 0;

  // The smallest band whose waves reach the bottom.
  const std::int64_t reach = (std::int64_t{height} - last + waves - 1) / waves;
  const std::int64_t band = (std::max<std::int64_t>(reach, 1) + kBandCell - 1) / kBandCell * kBandCell;
  const std::int64_t deepest = std::ranges::max(lives, {}, &Life::lag).lag;
  // Every wave has work in the deepest layer, and a layer never waits for two waves of another.
  if ((std::int64_t{waves} - 1) * band >= std::int64_t{height} || band <= deepest) return std::nullopt;
  plan.band = static_cast<std::uint32_t>(band);
  for (const std::int64_t rows : beyond) plan.rings.push_back(static_cast<std::uint32_t>(band + rows));
  return plan;
}

}  // namespace kirari::gpu::vk::net
