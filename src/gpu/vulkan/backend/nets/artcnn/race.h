// Which of its kernel and of the graph plays ArtCNN on a card: the faster one there. Both are timed on it the
// first time that a frame of this size comes, and the times are kept in the cache: neither a list of cards
// nor an estimate decides.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <stop_token>

#include "core/types.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

struct ArtcnnTimes {
  double kernel_ms = 0.0;  // the shortest run of each, waited for on the host
  double graph_ms = 0.0;
  double loss_db = 0.0;  // of the kernel, checked before the race (nets/artcnn/engine.h, ArtcnnCheck)
  bool kernel_wins() const { return kernel_ms <= graph_ms; }
};

// The races of a cache folder, one per line, the last one run first. key: what ran, on what.
// read: nothing if this race is not there, or not readable: it is run again.
std::optional<ArtcnnTimes> read_artcnn_times(const std::filesystem::path& file, std::uint64_t key);
// Keeps the kArtcnnRacesKept last ones. Refusal CacheIo.
inline constexpr std::size_t kArtcnnRacesKept = 32;
std::expected<void, Refusal> write_artcnn_times(const std::filesystem::path& file, std::uint64_t key,
                                                const ArtcnnTimes& times);

// Runs the two in turn, up to four rounds after one that is not counted; one round is enough when it leaves
// no doubt. Refusal: Cancelled (stop), those of the runs.
std::expected<ArtcnnTimes, Refusal> race_artcnn(VkContext& context, Recording& kernel, Recording& graph,
                                                const std::stop_token& stop);

}  // namespace kirari::gpu::vk
