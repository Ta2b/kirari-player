// Une image RGBA 8 bits écrite en PNG par l'encodeur PNG de FFmpeg (sans bibliothèque de plus) : les
// captures d'écran du lecteur (app/play/export/screenshot_saver.h). Compression zlib par défaut : quelques
// centaines de ms pour une image 4K, à faire hors du thread de la fenêtre.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>

#include "core/types.h"

namespace kirari::media {

// rgba : width × height pixels, ligne par ligne sans marge ; l'alpha n'est pas écrit (PNG RGB). Écrit par core::write_atomic : un PNG à moitié
// écrit ne reste jamais sous son nom.
std::expected<void, Refusal> write_png(const std::filesystem::path& file, int width, int height,
                                       std::span<const std::uint8_t> rgba);

}  // namespace kirari::media
