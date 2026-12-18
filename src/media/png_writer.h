// An 8-bit RGBA image written as PNG by FFmpeg's PNG encoder (no extra library): the player's screenshots
// (app/play/export/screenshot_saver.h). Default zlib compression: a few hundred ms for a 4K image, to be done
// off the window thread.
#pragma once

#include <cstdint>
#include <expected>
#include <filesystem>
#include <span>

#include "core/types.h"

namespace kirari::media {

// rgba: width × height pixels, row by row without padding; alpha is not written (RGB PNG). Written by
// core::write_atomic: a half-written PNG never stays under its name.
std::expected<void, Refusal> write_png(const std::filesystem::path& file, int width, int height,
                                       std::span<const std::uint8_t> rgba);

}  // namespace kirari::media
