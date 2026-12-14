// La réserve des artefacts vérifiés du module (checked_artifacts.h).
#include "gpu/vulkan/backend/net/checked_artifacts.h"

#include <algorithm>
#include <utility>

namespace kirari::gpu::vk::net {

CheckedArtifacts& CheckedArtifacts::shared() {
  static CheckedArtifacts artifacts(Limits{});
  return artifacts;
}

void CheckedArtifacts::keep(std::filesystem::path path, std::string device_key, ArtifactData data,
                            std::size_t bytes, Clock::time_point now) {
  const std::scoped_lock lock(mutex_);
  expire(now);
  if (const auto old = std::ranges::find_if(
          entries_, [&](const Entry& e) { return e.path == path && e.device_key == device_key; });
      old != entries_.end()) {
    bytes_ -= old->bytes;
    entries_.erase(old);
  }
  if (bytes > limits_.bytes) return;  // plus grand que la réserve entière : load() le relira
  while (!entries_.empty() && bytes_ + bytes > limits_.bytes) {
    bytes_ -= entries_.front().bytes;
    entries_.pop_front();
  }
  entries_.push_back(Entry{.path = std::move(path),
                           .device_key = std::move(device_key),
                           .data = std::move(data),
                           .bytes = bytes,
                           .kept = now});
  bytes_ += bytes;
}

std::optional<ArtifactData> CheckedArtifacts::take(const std::filesystem::path& path,
                                                   std::string_view device_key, Clock::time_point now) {
  const std::scoped_lock lock(mutex_);
  expire(now);
  const auto found = std::ranges::find_if(
      entries_, [&](const Entry& e) { return e.path == path && e.device_key == device_key; });
  if (found == entries_.end()) return std::nullopt;
  ArtifactData data = std::move(found->data);
  bytes_ -= found->bytes;
  entries_.erase(found);
  return data;
}

std::size_t CheckedArtifacts::size() const {
  const std::scoped_lock lock(mutex_);
  return entries_.size();
}

std::size_t CheckedArtifacts::bytes() const {
  const std::scoped_lock lock(mutex_);
  return bytes_;
}

void CheckedArtifacts::expire(Clock::time_point now) {
  while (!entries_.empty() && now - entries_.front().kept > limits_.age) {
    bytes_ -= entries_.front().bytes;
    entries_.pop_front();
  }
}

}  // namespace kirari::gpu::vk::net
