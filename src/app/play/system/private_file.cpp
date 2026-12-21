// A file readable by the user alone (private_file.h).
#include "app/play/system/private_file.h"

#include <cerrno>
#include <chrono>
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

namespace {

// A scratch file older than this has no writer left: a hard stop left it, with a token in it.
constexpr auto kOrphanAge = std::chrono::hours(1);

// The scratch files of path's earlier writes that a hard stop left behind.
void remove_orphans(const fs::path& path, const std::string& prefix) {
  std::error_code error;
  const auto now = fs::file_time_type::clock::now();
  for (fs::directory_iterator it(path.parent_path(), error), end; !error && it != end; it.increment(error)) {
    const std::string name = core::to_utf8(it->path().filename());
    if (!name.starts_with(prefix) || !name.ends_with(".tmp")) continue;
    std::error_code stale;
    const auto written = it->last_write_time(stale);
    if (!stale && now - written > kOrphanAge) fs::remove(it->path(), stale);
  }
}

// A failure with its cause when the system gave one; a full disk is told as such, as core::write_atomic does,
// not as an unwritable file.
std::unexpected<Refusal> write_failure(const fs::path& path, std::string_view what, std::error_code cause) {
  const std::string name = core::to_utf8(path.filename());
  if (!cause) return refuse(RefusalCode::FileUnwritable, std::format("{}: {}", name, what));
  return refuse(
      cause == std::errc::no_space_on_device ? RefusalCode::InsufficientSpace : RefusalCode::FileUnwritable,
      std::format("{}: {} ({})", name, what, cause.message()));
}

#ifndef _WIN32
std::error_code last_error() {
  return {errno, std::generic_category()};
}

// The whole text through fd, then fd closed, in every case. A signal during write (curl's SIGCHLD, a
// profiler) is not a failure: the write is taken up again. The error is the system's cause, empty when it
// gave none.
std::expected<void, std::error_code> write_all(int fd, std::string_view text) {
  for (std::string_view left = text; !left.empty();) {
    const ssize_t wrote = ::write(fd, left.data(), left.size());
    if (wrote < 0 && errno == EINTR) continue;
    if (wrote <= 0) {
      const std::error_code cause = wrote < 0 ? last_error() : std::error_code{};
      ::close(fd);
      return std::unexpected(cause);
    }
    left.remove_prefix(static_cast<std::size_t>(wrote));
  }
  if (::close(fd) != 0) return std::unexpected(last_error());
  return {};
}
#endif

}  // namespace

std::expected<void, Refusal> write_private_file(const fs::path& given, std::string_view text) {
  const fs::path path = core::real_destination(given);
  std::error_code error;
  fs::create_directories(path.parent_path(), error);
  const std::string prefix = std::format(".{}.", core::to_utf8(path.filename()));
  const fs::path scratch = private_scratch_name(path.parent_path(), prefix, ".tmp");
  const auto failed = [&](std::string_view what, std::error_code cause = {}) {
    std::error_code ignored;
    fs::remove(scratch, ignored);
    return write_failure(path, what, cause);
  };
#if defined(_WIN32)
  {
    // New, like O_EXCL: a name taken by chance is not truncated.
    std::ofstream out(scratch, std::ios::binary | std::ios::noreplace);
    if (!out)
      return refuse(RefusalCode::FileUnwritable,
                    std::format("{}: cannot create", core::to_utf8(path.filename())));
    out.write(text.data(), static_cast<std::streamsize>(text.size()));
    out.close();
    if (!out) return failed("cannot write");
  }
#else
  // Created at once as 0600, and new, then written through the same descriptor: no moment where another
  // account could open it.
  const int fd = ::open(scratch.c_str(), O_WRONLY | O_CREAT | O_EXCL | O_CLOEXEC, S_IRUSR | S_IWUSR);
  if (fd < 0) return write_failure(path, "cannot create", last_error());
  if (auto written = write_all(fd, text); !written) return failed("cannot write", written.error());
#endif
  // Retried as write_atomic does: under Windows, Defender scanning the new file refuses the flush for a
  // moment.
  if (const std::error_code synced = core::sync_file_retrying(scratch)) return failed("cannot write", synced);
  if (const std::error_code renamed = core::rename_retrying(scratch, path))
    return failed("cannot rename", renamed);
  core::sync_directory(path.parent_path());
  remove_orphans(path, prefix);
  return {};
}

std::expected<void, Refusal> write_private_scratch(const fs::path& path, std::string_view text) {
  const auto failed = [&](std::string_view what, std::error_code cause = {}) {
    std::error_code ignored;
    fs::remove(path, ignored);
    return write_failure(path, what, cause);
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
  if (fd < 0) return write_failure(path, "cannot create", last_error());
  if (auto written = write_all(fd, text); !written) return failed("cannot write", written.error());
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
