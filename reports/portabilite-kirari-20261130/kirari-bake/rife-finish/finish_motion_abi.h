#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace kirari::bake::rife {

struct MotionParams {
  std::uint32_t width;
  std::uint32_t height;
  std::uint32_t x_cstep;
  std::uint32_t y_cstep;
  std::uint32_t flow_cstep;
  std::uint32_t x_pitch;
  std::uint32_t y_pitch;
  std::uint32_t x_pack;
  std::uint32_t y_pack;
};
static_assert(sizeof(MotionParams) == 36 && offsetof(MotionParams, height) == 4 &&
              offsetof(MotionParams, x_cstep) == 8 && offsetof(MotionParams, y_cstep) == 12 &&
              offsetof(MotionParams, flow_cstep) == 16 && offsetof(MotionParams, x_pitch) == 20 &&
              offsetof(MotionParams, y_pitch) == 24 && offsetof(MotionParams, x_pack) == 28 &&
              offsetof(MotionParams, y_pack) == 32);

enum Binding : std::uint32_t { LastX = 0, LastY = 1, Flow = 2, Mask = 3 };
inline constexpr std::uint32_t kWorkgroupWidth = 32;
inline constexpr std::uint32_t kWorkgroupHeight = 8;

// Plages minimales vues du shader, exprimées en éléments scalaires. La taille
// d'un élément de X et Y dépend de la variante chargée. Flow et Mask sont FP16.
struct MotionRanges {
  std::uint64_t x;
  std::uint64_t y;
  std::uint64_t flow;
  std::uint64_t mask;
};

inline std::optional<MotionRanges> ranges(const MotionParams& p) {
  constexpr auto max_index = std::numeric_limits<std::uint32_t>::max();
  const auto plane = static_cast<std::uint64_t>(p.width) * p.height;
  if (!p.width || !p.height || (p.width & 1) || (p.height & 1) || plane > max_index || p.flow_cstep < plane ||
      (p.x_pitch != 0 && p.x_pitch != 4 && p.x_pitch != 32) || (p.y_pitch != 0 && p.y_pitch != 56) ||
      (p.x_pack != 1 && p.x_pack != 4) || (p.y_pack != 1 && p.y_pack != 4))
    return std::nullopt;
  const auto block = plane / 4;
  if ((!p.x_pitch && p.x_cstep < plane) || (!p.y_pitch && p.y_cstep < block)) return std::nullopt;

  const auto minimum = [](std::uint64_t pixels, std::uint32_t cstep, std::uint32_t pack, std::uint32_t pitch,
                          std::uint32_t last) {
    return pitch ? (pixels - 1) * pitch + last + 1
                 : (static_cast<std::uint64_t>(last / pack) * cstep + pixels - 1) * pack + last % pack + 1;
  };
  MotionRanges limit{minimum(plane, p.x_cstep, p.x_pack, p.x_pitch, p.x_pitch == 4 ? 3 : 27),
                     minimum(block, p.y_cstep, p.y_pack, p.y_pitch, 19), 3ULL * p.flow_cstep + plane, plane};
  if (limit.x - 1 > max_index || limit.y - 1 > max_index || limit.flow - 1 > max_index) return std::nullopt;
  return limit;
}

}  // namespace kirari::bake::rife
