// La clé d'Artifact des réseaux d'image natifs à taille fixe : voir image_key.h.
#include "gpu/nvidia/nets/image_key.h"

#include <charconv>
#include <format>
#include <system_error>

#include "core/charconv.h"

namespace kirari::gpu::cuda {

std::string format_image_key(std::string_view prefix, const ImageKey& key) {
  return std::format("{}{:08x}:{}x{}", prefix, key.crc, key.height, key.width);
}

std::optional<ImageKey> parse_image_key(std::string_view prefix, std::string_view key) {
  if (!key.starts_with(prefix)) return std::nullopt;
  key.remove_prefix(prefix.size());
  const std::size_t colon = key.find(':');
  if (colon != 8) return std::nullopt;
  ImageKey out;
  const std::string_view hex = key.substr(0, colon);
  const auto [end, error] = std::from_chars(hex.data(), hex.data() + hex.size(), out.crc, 16);
  if (error != std::errc{} || end != hex.data() + hex.size()) return std::nullopt;
  key.remove_prefix(colon + 1);
  const std::size_t cross = key.find('x');
  if (cross == std::string_view::npos) return std::nullopt;
  const std::optional<int> height = core::parse_int(key.substr(0, cross));
  const std::optional<int> width = core::parse_int(key.substr(cross + 1));
  if (!height || !width || *height <= 0 || *width <= 0) return std::nullopt;
  out.height = *height;
  out.width = *width;
  return out;
}

}  // namespace kirari::gpu::cuda
