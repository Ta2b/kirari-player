#include "gpu/vulkan/compute/spirv_rounding.h"

#include <cstddef>

namespace kirari::gpu::vk {
namespace {

constexpr std::uint32_t kMagic = 0x07230203;
constexpr std::uint32_t kVersion14 = 0x00010400;
constexpr std::size_t kHeader = 5;
constexpr std::uint32_t kOpEntryPoint = 15;
constexpr std::uint32_t kOpExecutionMode = 16;
constexpr std::uint32_t kOpCapability = 17;
constexpr std::uint32_t kOpTypeFloat = 22;
constexpr std::uint32_t kCapabilityRoundingModeRte = 4467;
constexpr std::uint32_t kModeRoundingRte = 4462;
constexpr std::uint32_t kModeRoundingRtz = 4463;

constexpr std::uint32_t head(std::uint32_t op, std::uint32_t words) {
  return words << 16U | op;
}

}  // namespace

std::vector<std::uint32_t> spirv_float16_to_nearest(std::span<const std::uint32_t> words) {
  std::vector<std::uint32_t> out(words.begin(), words.end());
  if (words.size() < kHeader || words[0] != kMagic || words[1] < kVersion14) return out;
  std::vector<std::uint32_t> capability{head(kOpCapability, 2), kCapabilityRoundingModeRte};
  std::vector<std::uint32_t> modes;
  std::size_t entries_end = 0;
  bool float16 = false;
  for (std::size_t at = kHeader; at < words.size();) {
    const std::uint32_t count = words[at] >> 16U;
    const std::uint32_t op = words[at] & 0xFFFFU;
    if (count == 0 || at + count > words.size()) return out;
    const std::span<const std::uint32_t> w = words.subspan(at, count);
    at += count;
    if (op == kOpCapability && count >= 2 && w[1] == kCapabilityRoundingModeRte) capability.clear();
    if (op == kOpTypeFloat && count >= 3 && w[2] == 16) float16 = true;
    if (op == kOpExecutionMode && count >= 4 && (w[2] == kModeRoundingRte || w[2] == kModeRoundingRtz) &&
        w[3] == 16)
      return out;
    if (op == kOpEntryPoint && count >= 3) {
      modes.insert(modes.end(), {head(kOpExecutionMode, 4), w[2], kModeRoundingRte, 16U});
      entries_end = at;
    }
  }
  if (!float16 || modes.empty()) return out;
  // The execution modes follow the entry points, the capabilities open the module: the later place first.
  const auto place = [&](std::size_t at) { return out.begin() + static_cast<std::ptrdiff_t>(at); };
  out.insert(place(entries_end), modes.begin(), modes.end());
  out.insert(place(kHeader), capability.begin(), capability.end());
  return out;
}

}  // namespace kirari::gpu::vk
