// What plays ArtCNN on a card: the graph, or its kernel in one of the forms that the card can run, the
// fastest there. All are timed on it the first time that a frame of this size comes, and the result is kept
// in the cache: neither a list of cards nor an estimate decides.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <stop_token>
#include <string>
#include <vector>

#include "core/types.h"
#include "gpu/vulkan/backend/nets/artcnn/plan.h"
#include "gpu/vulkan/compute/context.h"
#include "gpu/vulkan/compute/recording.h"

namespace kirari::gpu::vk {

// A form of the kernel that has given the right image on the card, at a cut of the frame.
struct ArtcnnRunner {
  artcnn::Form form;
  std::uint32_t cut = 0;
  double loss_db = 0.0;  // against the processor (nets/artcnn/engine.h, ArtcnnCheck)
};

struct ArtcnnTimes {
  std::string form;        // the fastest one of the kernel (artcnn::Form::key)
  std::uint32_t cut = 0;   // the fastest one of this form
  double kernel_ms = 0.0;  // the shortest run of each, waited for on the host
  double graph_ms = 0.0;
  double loss_db = 0.0;  // of the kernel, ArtcnnRunner::loss_db
  bool kernel_wins() const { return kernel_ms <= graph_ms; }
  friend bool operator==(const ArtcnnTimes&, const ArtcnnTimes&) = default;
};

// The races of a cache folder, one per line, the last one run first. key: what ran, on what.
// read: nothing if this race is not there, or not readable: it is run again.
std::optional<ArtcnnTimes> read_artcnn_times(const std::filesystem::path& file, std::uint64_t key);
// Keeps the kArtcnnRacesKept last ones. Refusal CacheIo.
inline constexpr std::size_t kArtcnnRacesKept = 32;
std::expected<void, Refusal> write_artcnn_times(const std::filesystem::path& file, std::uint64_t key,
                                                const ArtcnnTimes& times);

// Runs the recordings in turn, up to four rounds after one that is not counted; one that is twice as slow as
// the fastest stops there. The shortest time of each, in ms. Refusal: Cancelled (stop), those of the runs.
std::expected<std::vector<double>, Refusal> race(VkContext& context, std::span<Recording* const> runners,
                                                 const std::stop_token& stop);

}  // namespace kirari::gpu::vk
