// Writing a file, and the directory that names it, to disk around a rename: without it, a power cut right
// after the rename can leave an empty file (btrfs, ext4 with data=writeback, NTFS). On Windows,
// FlushFileBuffers; the directory has no equivalent there, NTFS journals the rename itself.
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <expected>
#include <filesystem>
#include <optional>
#include <span>
#include <string_view>
#include <system_error>

#include "core/types.h"

namespace kirari::core {

// The file contents on disk; the error of the open or the write otherwise. A file system that cannot flush
// (fsync: EINVAL, ENOTSUP) is not an error.
std::error_code sync_file(const std::filesystem::path& file);
// The directory entries (a rename) on disk, at best: nothing on Windows.
void sync_directory(const std::filesystem::path& folder);

// rename(from, to), retried for about 1.5 s on Windows while the refusal is transient (antivirus, indexer
// holding one of the two files open without delete sharing); elsewhere, a single attempt: rename(2) replaces
// even an open file. patience: the total time of the attempts; a multi-GB directory that Defender scans can
// hold it for 5 to 10 s.
inline constexpr std::chrono::milliseconds kRenamePatience{1500};
// A file of several hundred MB (a freshly built engine, an installed package) that Defender scans when it is
// closed: the patience of an installation.
inline constexpr std::chrono::milliseconds kLargeFilePatience{10000};
std::error_code rename_retrying(const std::filesystem::path& from, const std::filesystem::path& to,
                                std::chrono::milliseconds patience = kRenamePatience);
// sync_file retried like rename_retrying: on Windows, opening the file for writing to flush it is refused
// while an antivirus holds it (ERROR_SHARING_VIOLATION).
std::error_code sync_file_retrying(const std::filesystem::path& file,
                                   std::chrono::milliseconds patience = kRenamePatience);

// The project's only atomic write: a uniquely named temporary file in the same directory
// (".<name>.<instant>-<thread>.tmp", or ".<xxh64 of the name>.<instant>-<thread>.tmp" for a name longer than
// 160 bytes, which would otherwise pass NAME_MAX), written to disk, then renamed over path, and the directory
// written in turn. A reader sees the whole old file or the whole new one; a power cut does not leave an empty
// file. The directory is created if needed; the temporary file is removed on failure. On Windows, a rename
// refused because another process holds the file open is retried for about 1.5 s. A symbolic link stays a
// link: the file it names is replaced (real_destination). After the first write in a folder by the process,
// the temporary files a hard stop left there for more than an hour are removed, whatever file they were for.
std::expected<void, Refusal> write_atomic(const std::filesystem::path& path,
                                          std::span<const std::byte> bytes);
// Fewer than needed free bytes under dir (or its first existing parent): the InsufficientSpace refusal that
// says how much is left; nothing if there is room or if the free space cannot be read. A refused write asks
// for it before saying "file unreadable or not writable": a full disk is reported as such.
std::optional<Refusal> lacking_space(const std::filesystem::path& dir, std::uintmax_t needed);

std::expected<void, Refusal> write_text_atomically(const std::filesystem::path& path, std::string_view text);

// The file a write to path replaces: a symbolic link (play.toml kept in a dotfiles repository, for example)
// stays a link, and the file it names is replaced. Chained links are followed; a broken link designates the
// file it would name.
std::filesystem::path real_destination(const std::filesystem::path& path);

}  // namespace kirari::core
