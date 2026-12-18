// Error messages for the cache's inputs and outputs (cache_io.h).
#include "onnx/cache_io.h"

#include <cerrno>
#include <format>

#include "core/utf8_path.h"

namespace kirari::onnx {

namespace fs = std::filesystem;

std::string io_message(std::string_view operation, const fs::path& path, std::error_code error) {
  if (!error) error = std::make_error_code(std::errc::io_error);
  std::string_view hint = " Check the cache storage, then reopen the video.";
  if (error == std::errc::permission_denied || error == std::errc::read_only_file_system) {
    hint =
        " Give the cache its write permissions back or choose a writable storage, then reopen the "
        "video.";
  }
  bool full = error == std::errc::no_space_on_device;
#ifdef EDQUOT
  full = full || error == std::error_code(EDQUOT, std::generic_category());
#endif
  if (full) hint = " Free some space or quota for the cache, then reopen the video.";
  return std::format("{}: {}: {}.{}", operation, core::to_utf8(path), error.message(), hint);
}

Refusal io_refusal(std::string_view operation, const fs::path& path, std::error_code error) {
  return {RefusalCode::CacheIo, io_message(operation, path, error)};
}

}  // namespace kirari::onnx
