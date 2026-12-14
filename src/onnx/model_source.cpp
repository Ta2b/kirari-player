// Lecture d'un fichier ONNX entier (model_source.h).
#include "onnx/model_source.h"

#include <format>
#include <fstream>
#include <system_error>

#include "core/utf8_path.h"

namespace kirari::onnx {

// La taille vient du système de fichiers, jamais de tellg() : sur un dossier,
// tellg() rend une position sans rapport avec un contenu (LLONG_MAX sous ext4).
std::expected<std::vector<std::byte>, Refusal> read_onnx_bytes(const std::filesystem::path& file) {
  std::error_code error;
  const bool regular = std::filesystem::is_regular_file(file, error);
  const std::uintmax_t size = regular ? std::filesystem::file_size(file, error) : 0;
  if (!regular || error) {
    return refuse(RefusalCode::ModelUnreadable,
                  "ONNX absent ou qui n'est pas un fichier : " + core::to_utf8(file));
  }
  if (size == 0 || size > kMaxOnnxBytes) {
    return refuse(RefusalCode::ModelUnreadable, std::format("ONNX de {} octets, hors de 1 à {} : {}", size,
                                                            kMaxOnnxBytes, core::to_utf8(file)));
  }
  std::vector<std::byte> bytes(static_cast<std::size_t>(size));
  std::ifstream stream(file, std::ios::binary);
  stream.read(reinterpret_cast<char*>(bytes.data()), static_cast<std::streamsize>(size));
  if (!stream || stream.gcount() != static_cast<std::streamsize>(size)) {
    return refuse(RefusalCode::ModelUnreadable,
                  "ONNX illisible ou tronqué pendant sa lecture : " + core::to_utf8(file));
  }
  return bytes;
}

}  // namespace kirari::onnx
