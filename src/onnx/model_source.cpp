// Reading of a whole ONNX file (model_source.h).
#include "onnx/model_source.h"

#include <format>
#include <utility>

#include "core/binary_file.h"
#include "core/utf8_path.h"

namespace kirari::onnx {

std::expected<std::vector<std::byte>, Refusal> read_onnx_bytes(const std::filesystem::path& file) {
  auto bytes = core::read_binary_file(file, kMaxOnnxBytes);
  if (bytes) return std::move(*bytes);
  const core::BinaryReadError why = bytes.error();
  switch (why.kind) {
    case core::BinaryReadError::Kind::NotRegular:
      return refuse(RefusalCode::ModelUnreadable, "ONNX missing or not a file: " + core::to_utf8(file));
    case core::BinaryReadError::Kind::BadSize:
      return refuse(RefusalCode::ModelUnreadable, std::format("ONNX of {} bytes, outside 1 to {}: {}",
                                                              why.size, kMaxOnnxBytes, core::to_utf8(file)));
    case core::BinaryReadError::Kind::Truncated:
      break;
  }
  return refuse(RefusalCode::ModelUnreadable,
                "ONNX unreadable or truncated while being read: " + core::to_utf8(file));
}

}  // namespace kirari::onnx
