// Un fichier binaire entier, d'un seul read : l'ONNX d'un modèle, un paquet de poids. Chaque appelant garde
// son refus (code et texte) ; seule la lecture est commune.
#pragma once

#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <fstream>
#include <ios>
#include <system_error>
#include <vector>

namespace kirari::core {

// Pourquoi la lecture a échoué. size : la taille trouvée, pour BadSize.
struct BinaryReadError {
  enum class Kind { NotRegular, BadSize, Truncated };
  Kind kind = Kind::NotRegular;
  std::uintmax_t size = 0;
};

// Un fichier ordinaire de 1 octet à max_bytes, lu en entier. La taille vient du système de fichiers, jamais
// de tellg() : sur un dossier, tellg() rend une position sans rapport avec un contenu (LLONG_MAX sous ext4),
// et un fichier spécial ou énorme n'est pas lu (A02-07).
inline std::expected<std::vector<std::byte>, BinaryReadError> read_binary_file(
    const std::filesystem::path& path, std::uintmax_t max_bytes) {
  using Kind = BinaryReadError::Kind;
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(path, error);
  const std::uintmax_t size = regular ? std::filesystem::file_size(path, error) : 0;
  if (!regular || error) return std::unexpected(BinaryReadError{.kind = Kind::NotRegular});
  if (size == 0 || size > max_bytes)
    return std::unexpected(BinaryReadError{.kind = Kind::BadSize, .size = size});
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  std::ifstream stream(path, std::ios::binary);
  stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!stream || stream.gcount() != static_cast<std::streamsize>(size))
    return std::unexpected(BinaryReadError{.kind = Kind::Truncated, .size = size});
  return bytes;
}

}  // namespace kirari::core
