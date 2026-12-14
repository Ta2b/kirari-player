// SHA-256 (FIPS 180-4) en C++ pur : l'empreinte des modèles et des morceaux dérivés (noms des fichiers
// dérivés, manifestes, clés des artefacts).
//
// Repris de animejanai-inference-rtx@118c272 src/content_identity.h:16-80 (classe Sha256).
#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>
#include <string>
#include <string_view>

#include "core/types.h"

namespace kirari::onnx {

class Sha256 {
 public:
  void update(std::span<const std::byte> bytes);
  void update(std::string_view bytes);
  // 64 chiffres hexadécimaux minuscules ; l'état courant reste utilisable.
  std::string hex() const;

 private:
  void integer(std::uint64_t value);  // 8 octets gros-boutistes : la longueur qui termine le message
  void blocks(const std::uint8_t* data, std::size_t count);  // count blocs de 64 octets

  std::array<std::uint32_t, 8> state_ = {0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a,
                                         0x510e527f, 0x9b05688c, 0x1f83d9ab, 0x5be0cd19};
  std::array<std::uint8_t, 64> buffer_{};
  std::size_t used_ = 0;
  std::uint64_t bytes_ = 0;
};

std::string sha256_hex(std::string_view bytes);

// Hachage d'un fichier entier, lu par blocs. Refus CacheIo s'il est illisible.
std::expected<std::string, Refusal> sha256_file(const std::filesystem::path& file);
// Comme sha256_file, gardé pour le processus tant que le fichier garde sa taille et sa date de
// modification : chaque ouverture de chaîne rehachait ses modèles (des dizaines de Mo,
// des centaines de ms). Pour reconnaître un modèle, pas pour vérifier un téléchargement.
std::expected<std::string, Refusal> sha256_file_known(const std::filesystem::path& file);

// 64 chiffres hexadécimaux minuscules.
bool is_sha256_hex(std::string_view text);

}  // namespace kirari::onnx
