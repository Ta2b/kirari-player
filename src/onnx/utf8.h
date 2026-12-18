// Paths for Windows' ANSI page, and valid UTF-8 text. A path is written and read in UTF-8 through
// core::to_utf8 and core::path_from_utf8 (core/utf8_path.h): under Windows, path::string() goes through the
// ANSI code page and throws an exception on a character it cannot write.
#pragma once

#include <cstdint>
#include <filesystem>
#include <optional>
#include <string>
#include <string_view>

namespace kirari::onnx {

// The path to put on the command line of a program that reads it back in Windows' ANSI code page (trtexec,
// tar, curl: main(argc, argv) and not wmain). A character the page cannot write (Cyrillic, Japanese under a
// French locale) becomes "?" there: the path then takes its short name (8.3, GetShortPathNameW) on the part
// that already exists, the name of the file to create kept as is. Without a short name (disabled on the
// volume), the path stays that of core::to_utf8 (ansi_command_path then says it will not pass). The page
// tested is the SYSTEM's, not the process's CP_ACP (UTF-8 through the manifest). Elsewhere: core::to_utf8.
std::string ansi_safe_path(const std::filesystem::path& path);

// Like ansi_safe_path, but returns nullopt when no safe form exists (name outside the ANSI page and no short
// name on the volume): the caller knows it before launching the program and can say so. Always a value
// outside Windows.
std::optional<std::string> ansi_command_path(const std::filesystem::path& path);

// What the system's ANSI page says about a text without asking Windows: true (representable), false (not), or
// nullopt when only WideCharToMultiByte on that page can tell. Page 65001 ("Use Unicode UTF-8"): everything
// can be written. Page 0 (reading the system page failed): an all-ASCII text passes, and nothing else is
// proven, hence the short name. Portable so that it can be tested outside Windows.
std::optional<bool> ansi_page_decides(std::uint32_t page, std::u16string_view text);
// Well-formed UTF-8 (core/utf8.h): neither an isolated byte, nor an overlong form, nor half of a UTF-16 pair.
bool is_utf8(std::string_view text);

}  // namespace kirari::onnx
