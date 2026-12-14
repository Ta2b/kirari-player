// Repris de animejanai-inference-rtx@118c272 src/cache_io.h:9-45.
#include "onnx/cache_io.h"

#include <cerrno>
#include <format>

#include "core/utf8_path.h"

namespace kirari::onnx {

namespace fs = std::filesystem;

std::string io_message(std::string_view operation, const fs::path& path, std::error_code error) {
  if (!error) error = std::make_error_code(std::errc::io_error);
  std::string_view hint = " Vérifiez le stockage du cache, puis rouvrez la vidéo.";
  if (error == std::errc::permission_denied || error == std::errc::read_only_file_system) {
    hint =
        " Rendez au cache ses droits d'écriture ou choisissez un stockage inscriptible, puis rouvrez la "
        "vidéo.";
  }
  bool full = error == std::errc::no_space_on_device;
#ifdef EDQUOT
  full = full || error == std::error_code(EDQUOT, std::generic_category());
#endif
  if (full) hint = " Libérez de la place ou du quota pour le cache, puis rouvrez la vidéo.";
  return std::format("{} : {} : {}.{}", operation, core::to_utf8(path), error.message(), hint);
}

Refusal io_refusal(std::string_view operation, const fs::path& path, std::error_code error) {
  return {RefusalCode::CacheIo, io_message(operation, path, error)};
}

}  // namespace kirari::onnx
