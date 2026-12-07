// Messages d'erreur des entrées et sorties du cache : l'opération, le chemin, l'erreur et le conseil
// qui va avec (place, droits).
//
// Repris de animejanai-inference-rtx@118c272 src/cache_io.h:9-45 (io_message).
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <system_error>

#include "core/types.h"

namespace kirari::onnx {

// « opération : chemin : erreur », suivi du conseil du fork (place, droits).
std::string io_message(std::string_view operation, const std::filesystem::path& path, std::error_code error);
Refusal io_refusal(std::string_view operation, const std::filesystem::path& path, std::error_code error);

}  // namespace kirari::onnx
