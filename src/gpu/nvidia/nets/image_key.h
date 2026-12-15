// La clé d'Artifact des réseaux d'image natifs à taille fixe (SPAN FP16, ArtCNN) :
// « <préfixe><CRC-32 du fichier en huit chiffres hexadécimaux>:<hauteur>x<largeur> ». La taille voyage dans
// la clé parce qu'Artifact ne porte que la clé et le chemin, et que ces moteurs n'existent qu'à une taille.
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
// Rien si la clé est celle d'un autre moteur ou si elle est mal formée.
std::optional<ImageKey> parse_image_key(std::string_view prefix, std::string_view key);

}  // namespace kirari::gpu::cuda
