// A file readable by the user alone: the anime list tokens (list_accounts.h) and the curl configuration that
// carries them (web_query.h). Under POSIX it is created new as 0600 and filled through that descriptor; under
// Windows nothing is added to the rights of the settings folder in %APPDATA%, already the user's alone (no
// hardening beyond the system's own). Then it is flushed and renamed into place as
// core::write_text_atomically does, a symbolic link staying a link: another account on the machine cannot
// read it at any moment. The scratch files a hard stop left for more than an hour are removed; the folder
// itself keeps the umask's rights, the file's 0600 is what protects it.
#pragma once

#include <expected>
#include <filesystem>
#include <string_view>

#include "core/types.h"

namespace kirari::app::play {

std::expected<void, Refusal> write_private_file(const std::filesystem::path& path, std::string_view text);

// A name that does not exist yet in dir: prefix, sixteen random hexadecimal digits, suffix.
std::filesystem::path private_scratch_name(const std::filesystem::path& dir, std::string_view prefix,
                                           std::string_view suffix);

}  // namespace kirari::app::play
