// Error messages for the cache's inputs and outputs: the operation, the path, the error and the advice that
// goes with it (space, permissions).
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

#include "core/types.h"

namespace kirari::onnx {

// "operation: path: error", followed by the usual advice (space, permissions).
std::string io_message(std::string_view operation, const std::filesystem::path& path, std::error_code error);
Refusal io_refusal(std::string_view operation, const std::filesystem::path& path, std::error_code error);

}  // namespace kirari::onnx
