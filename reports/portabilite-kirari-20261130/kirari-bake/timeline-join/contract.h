#pragma once

#include <array>
#include <cstdint>
#include <expected>
#include <limits>
#include <string_view>

#include "core/frame.h"
#include "core/ring.h"

namespace kirari::bake::join {

struct Point {
  std::uintptr_t semaphore = 0;
  std::uint64_t value = 0;
};

struct Plan {
  std::array<Point, 3> waits;
  Point joined;
  Point ncnn_done;
  std::array<Point, 3> published;
  Point retired;
};

constexpr std::uint32_t kGeneral = 1;               // VK_IMAGE_LAYOUT_GENERAL
constexpr std::uint32_t kConcurrent = 0xffffffffU;  // VK_QUEUE_FAMILY_IGNORED

inline std::expected<Plan, std::string_view> plan(const VulkanImageAccess& a, const VulkanImageAccess& b,
                                                  const RingSlotDesc& slot, const SlotFree& free,
                                                  VulkanImageState ring_state, std::uint32_t compute_family,
                                                  Point joined, Point ncnn_done) {
  constexpr auto max = std::numeric_limits<std::uint64_t>::max();
  const auto usable = [compute_family](const VulkanImageAccess& access) {
    return access.wait_value < max && access.signal_value == access.wait_value + 1 &&
           access.state.layout == kGeneral &&
           (access.state.queue_family == kConcurrent || access.state.queue_family == compute_family);
  };
  if (!usable(a) || !usable(b))
    return std::unexpected("entrée sans transition native préalable ou point FFmpeg invalide");
  if (slot.index != free.slot || slot.generation == 0 || slot.generation != free.generation ||
      slot.width <= 0 || slot.height <= 0 || ring_state.layout != kGeneral ||
      ring_state.queue_family != kConcurrent)
    return std::unexpected("slot d'une autre génération ou hors contrat GENERAL concurrent");
  if ((free.semaphore_value & 1u) != 0 || free.semaphore_value >= max - 1 || !joined.value ||
      !ncnn_done.value)
    return std::unexpected("valeur de réservation ou point interne invalide");
  const auto ring = static_cast<std::uintptr_t>(slot.semaphore);
  const std::array handles{a.semaphore, b.semaphore, ring, joined.semaphore, ncnn_done.semaphore};
  for (std::size_t i = 0; i < handles.size(); ++i) {
    if (!handles[i]) return std::unexpected("sémaphore absent");
    for (std::size_t j = 0; j < i; ++j)
      if (handles[i] == handles[j]) return std::unexpected("rails timeline non indépendants");
  }
  return Plan{
      {{{a.semaphore, a.wait_value}, {b.semaphore, b.wait_value}, {ring, free.semaphore_value}}},
      joined,
      ncnn_done,
      {{{ring, free.semaphore_value + 1}, {a.semaphore, a.signal_value}, {b.semaphore, b.signal_value}}},
      {ring, free.semaphore_value + 2},
  };
}

}  // namespace kirari::bake::join
