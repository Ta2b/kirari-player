// The artifacts that build() has just read and checked, taken by load() without reading them again. The store
// is the module's, not an instance's: the player builds with one instance (p.builder) and loads with the
// chain's, and a fused engine checks all its pieces before loading one. A store per instance with a single
// place therefore never served in the player: each network was read, deserialized and checked twice per
// opening.
//
// Bounded in bytes (the size of the files) and in time: a build followed by no load (window closed during the
// opening) does not keep its memory beyond that.
#pragma once

#include <chrono>
#include <cstddef>
#include <deque>
#include <filesystem>
#include <mutex>
#include <optional>
#include <string>
#include <string_view>

#include "gpu/vulkan/backend/net/artifact.h"

namespace kirari::gpu::vk::net {

class CheckedArtifacts {
 public:
  using Clock = std::chrono::steady_clock;

  struct Limits {
    std::size_t bytes = std::size_t{256}
                        << 20;  // more than a whole chain (SPAN, RIFE, DistilDRBA, TemporalFix)
    Clock::duration age = std::chrono::minutes(10);
  };

  explicit CheckedArtifacts(Limits limits) : limits_(limits) {}
  CheckedArtifacts(const CheckedArtifacts&) = delete;
  CheckedArtifacts& operator=(const CheckedArtifacts&) = delete;
  CheckedArtifacts(CheckedArtifacts&&) = delete;
  CheckedArtifacts& operator=(CheckedArtifacts&&) = delete;
  ~CheckedArtifacts() = default;

  // The module's store.
  static CheckedArtifacts& shared();

  // Keeps data, read at path (bytes bytes) and checked for the device device_key. An entry with the same path
  // and the same device is replaced; the oldest go beyond the bounds.
  void keep(std::filesystem::path path, std::string device_key, ArtifactData data, std::size_t bytes,
            Clock::time_point now = Clock::now());

  // The artifact kept for path and device_key, removed from the store; nothing otherwise, and load() reads
  // the file again.
  std::optional<ArtifactData> take(const std::filesystem::path& path, std::string_view device_key,
                                   Clock::time_point now = Clock::now());

  std::size_t size() const;
  std::size_t bytes() const;

 private:
  struct Entry {
    std::filesystem::path path;
    std::string device_key;
    ArtifactData data;
    std::size_t bytes = 0;
    Clock::time_point kept;
  };

  void expire(Clock::time_point now);

  Limits limits_;
  mutable std::mutex mutex_;
  std::deque<Entry> entries_;  // from oldest to newest
  std::size_t bytes_ = 0;
};

}  // namespace kirari::gpu::vk::net
