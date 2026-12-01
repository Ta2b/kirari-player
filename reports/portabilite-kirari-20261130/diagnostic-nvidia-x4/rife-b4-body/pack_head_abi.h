#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

namespace kirari::ncnn_portable::b4_head_pack {

enum class Kind { Body, AccumulatedFlow };

struct Layout {
  std::array<std::uint32_t, 5> constants;
  std::uint32_t work_items;
  std::uint64_t min_source_bytes;
  std::uint64_t target_bytes;
};

inline constexpr std::uint32_t kWorkgroupSize = 256;

// Les deux descripteurs commencent à leurs offsets Vulkan, non à zéro dans leur VkBuffer.
// source_cstep est en éléments packés, source_capacity en octets depuis cet offset.
inline std::optional<Layout> layout(Kind kind, int width, int height, int channels, int pack,
                                    std::size_t source_cstep, std::uint64_t source_capacity) {
  const bool body = kind == Kind::Body;
  if (width != (body ? 480 : 1920) || height != (body ? 272 : 1088) ||
      channels != (body ? 32 : 28) || (pack != 1 && (!body || pack != 4)))
    return std::nullopt;
  const auto pixels = static_cast<std::uint32_t>(width * height);
  if (source_cstep < pixels || source_cstep > std::numeric_limits<std::uint32_t>::max())
    return std::nullopt;
  const auto cstep = static_cast<std::uint32_t>(source_cstep);
  const auto elempack = static_cast<std::uint32_t>(pack);
  const auto last_channel = static_cast<std::uint64_t>(channels - 1);
  const auto last_scalar = ((last_channel / elempack) * cstep + pixels - 1U) * elempack +
                           last_channel % elempack;
  const auto min_source_bytes = (last_scalar + 1U) * sizeof(float);
  if (last_scalar >= std::numeric_limits<std::uint32_t>::max() || min_source_bytes > source_capacity)
    return std::nullopt;
  const std::uint32_t count = body ? 32U : 4U;
  const std::uint32_t work = pixels * count;
  return Layout{.constants = {pixels, cstep, elempack, body ? 0U : 24U, count},
                .work_items = work,
                .min_source_bytes = min_source_bytes,
                .target_bytes = static_cast<std::uint64_t>(work) * sizeof(std::uint16_t)};
}

}  // namespace kirari::ncnn_portable::b4_head_pack
