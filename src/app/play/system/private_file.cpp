// A file readable by the user alone (private_file.h).
#include "app/play/system/private_file.h"

#include <format>
#include <fstream>
#include <random>
#include <string>
#include <system_error>

#if !defined(_WIN32)
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

#include "core/file_sync.h"
#include "core/utf8_path.h"

namespace kirari::app::play {

namespace fs = std::filesystem;

fs::path private_scratch_name(const fs::path& dir, std::string_view prefix, std::string_view suffix) {
  std::random_device seed;
  return dir / std::format("{}{:08x}{:08x}{}", prefix, seed(), seed(), suffix);
}

std::expected<void, Refusal> write_private_file(const fs::path& path, std::string_view text) {
  std::error_code error;
  fs::create_directories(path.parent_path(), error);
  const fs::path scratch =
      private_scratch_name(path.parent_path(), std::format(".{}.", core::to_utf8(path.filename())), ".tmp");
  const auto failed = [&](std::string_view what) {
    std::error_code ignored;
    fs::remove(scratch, ignored);
    return refuse(RefusalCode::FileUnwritable, std::format("{}: {}", core::to_utf8(path.filename()), what));
  };
  {
#if defined(_WIN32)
    std::ofstream create(scratch, std::ios::binary | std::ios::trunc);
    if (!create) return failed("cannot create");
#else
    // Created at once as 0600, and new: a file opened by someone else while it was readable by everyone,
    // before the permissions were set, would then read the text written through the same descriptor.
    const int fd = ::open(scratch.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
    if (fd < 0) return failed("cannot create");
    ::close(fd);
#endif
  }
  fs::permissions(scratch, fs::perms::owner_read | fs::perms::owner_write, fs::perm_options::replace, error);
  if (error) return failed("permissions not set");
  {
    std::ofstream out(scratch, std::ios::binary | std::ios::trunc);
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) return failed("cannot write");
  }
  if (core::sync_file(scratch)) return failed("cannot write");
  if (core::rename_retrying(scratch, path)) return failed("cannot rename");
  core::sync_directory(path.parent_path());
  return {};
}

std::expected<void, Refusal> write_private_scratch(const fs::path& path, std::string_view text) {
  const auto failed = [&](std::string_view what) {
    std::error_code ignored;
    fs::remove(path, ignored);
    return refuse(RefusalCode::FileUnwritable, std::format("{}: {}", core::to_utf8(path.filename()), what));
  };
  std::error_code error;
  fs::create_directories(path.parent_path(), error);
#if defined(_WIN32)
  // noreplace: never over an existing file, like O_EXCL.
  std::ofstream out(path, std::ios::binary | std::ios::noreplace);
  if (!out)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: cannot create", core::to_utf8(path.filename())));
  out.write(text.data(), static_cast<std::streamsize>(text.size()));
  out.close();
  if (!out) return failed("cannot write");
#else
  const int fd = ::open(path.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
  // Not failed(): the file there is someone else's, it is not removed.
  if (fd < 0)
    return refuse(RefusalCode::FileUnwritable,
                  std::format("{}: cannot create", core::to_utf8(path.filename())));
  std::string_view left = text;
  while (!left.empty()) {
    const ssize_t wrote = ::write(fd, left.data(), left.size());
    if (wrote <= 0) {
      ::close(fd);
      return failed("cannot write");
    }
    left.remove_prefix(static_cast<std::size_t>(wrote));
  }
  if (::close(fd) != 0) return failed("cannot write");
#endif
  return {};
}

void forget_stale_scratch(const fs::path& dir, std::string_view prefix, std::string_view suffix,
                          std::chrono::minutes age) {
  std::error_code error;
  const auto now = fs::file_time_type::clock::now();
  for (fs::directory_iterator it(dir, error), end; !error && it != end; it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    std::error_code entry_error;
    if (!name.starts_with(prefix) || !name.ends_with(suffix) || !it->is_regular_file(entry_error)) continue;
    const auto written = it->last_write_time(entry_error);
    if (entry_error || now - written < age) continue;
    fs::remove(it->path(), entry_error);
  }
}

}  // namespace kirari::app::play
