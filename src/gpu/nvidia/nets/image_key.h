// The Artifact key of the fixed-size native image networks (FP16 SPAN, ArtCNN): "<prefix><CRC-32 of the file
// in eight hexadecimal digits>:<height>x<width>". The size travels in the key because Artifact only carries
// the key and the path, and these engines only exist at one size.
#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::gpu::cuda {

inline constexpr std::string_view kSpanKeyPrefix = "span-fp8:";
inline constexpr std::string_view kArtcnnKeyPrefix = "artcnn-native:";

struct ImageKey {
  std::uint32_t crc = 0;
  int height = 0;
  int width = 0;
};

std::string format_image_key(std::string_view prefix, const ImageKey& key);
// Nothing if the key is that of another engine or if it is malformed.
std::optional<ImageKey> parse_image_key(std::string_view prefix, std::string_view key);

}  // namespace kirari::gpu::cuda
