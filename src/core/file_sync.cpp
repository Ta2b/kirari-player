// Writing to disk around a rename (file_sync.h): fsync or FlushFileBuffers, retries of Windows' transient
// refusals, and the project's only atomic write.
#include "core/file_sync.h"

#include <algorithm>
#include <cerrno>
#include <chrono>
#include <format>
#include <fstream>
#include <functional>
#include <ios>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_set>

#include "core/utf8_path.h"
#include "core/xxh64.h"

#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

namespace kirari::core {

// --- Writing to disk ---

std::error_code sync_file(const std::filesystem::path& file) {
#ifdef _WIN32
  // FlushFileBuffers needs a handle open for writing. Full sharing, deletion included: an antivirus that
  // opened the temporary file with FILE_SHARE_DELETE does not make the open fail.
  HANDLE handle =
      CreateFileW(file.c_str(), GENERIC_WRITE, FILE_SHARE_READ | FILE_SHARE_WRITE | FILE_SHARE_DELETE,
                  nullptr, OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, nullptr);
  if (handle == INVALID_HANDLE_VALUE) return {static_cast<int>(GetLastError()), std::system_category()};
  const bool flushed = FlushFileBuffers(handle) != 0;
  const std::error_code error{flushed ? 0 : static_cast<int>(GetLastError()), std::system_category()};
  CloseHandle(handle);
  return error;
#else
  const int fd = ::open(file.c_str(), O_RDONLY | O_CLOEXEC);
  if (fd < 0) return {errno, std::generic_category()};
  const bool flushed = ::fsync(fd) == 0;
  int code = flushed ? 0 : errno;
  // A file system that cannot flush (FUSE, special file): the bytes are written, nothing more to do. Only a
  // full disk and a write error refuse.
  if (code == EINVAL || code == ENOTSUP || code == EROFS) code = 0;
  ::close(fd);
  return {code, std::generic_category()};
#endif
}

void sync_directory([[maybe_unused]] const std::filesystem::path& folder) {
#ifndef _WIN32
  const int fd = ::open(folder.c_str(), O_RDONLY | O_CLOEXEC | O_DIRECTORY);
  if (fd < 0) return;
  ::fsync(fd);
  ::close(fd);
#endif
}

// --- Retrying transient refusals ---

namespace {

// On Windows, the rename, and opening the temporary file to flush it, fail while another process (antivirus,
// indexer, backup) holds the destination or the temporary file open without the needed sharing: transient
// refusals, retried for a little over a second. Elsewhere, rename(2) replaces even an open file: a refusal is
// final.
bool transient_refusal([[maybe_unused]] const std::error_code& error) {
#ifdef _WIN32
  if (error.category() != std::system_category()) return false;
  const int code = error.value();
  return code == ERROR_ACCESS_DENIED || code == ERROR_SHARING_VIOLATION || code == ERROR_LOCK_VIOLATION;
#else
  return false;
#endif
}

std::string temp_suffix() {
  const auto ticks = std::chrono::steady_clock::now().time_since_epoch().count();
  const std::size_t thread = std::hash<std::thread::id>{}(std::this_thread::get_id());
  return std::format("{:x}-{:x}", ticks, thread);
}

}  // namespace

namespace {

// attempt while it returns a transient refusal, for patience at most: 10, 20, 40, 80, 160 then 250 ms between
// attempts.
std::error_code retrying(const std::function<std::error_code()>& attempt,
                         std::chrono::milliseconds patience = kRenamePatience) {
  const auto deadline = std::chrono::steady_clock::now() + patience;
  auto pause = std::chrono::milliseconds(10);
  for (;;) {
    const std::error_code error = attempt();
    if (!error || !transient_refusal(error)) return error;
    const auto left =
        std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now());
    if (left <= std::chrono::milliseconds::zero()) return error;
    std::this_thread::sleep_for(std::min(pause, left));
    pause = std::min(pause * 2, std::chrono::milliseconds(250));
  }
}

}  // namespace

std::error_code rename_retrying(const std::filesystem::path& from, const std::filesystem::path& to,
                                std::chrono::milliseconds patience) {
  return retrying(
      [&] {
        std::error_code error;
        std::filesystem::rename(from, to, error);
        return error;
      },
      patience);
}

std::error_code sync_file_retrying(const std::filesystem::path& file, std::chrono::milliseconds patience) {
  return retrying([&] { return sync_file(file); }, patience);
}

// --- Atomic write ---

namespace {

// A temporary file older than this has no writer left: a hard stop left it behind. The age leaves alone the
// one another process is writing right now.
constexpr auto kOrphanAge = std::chrono::hours(1);

// ".<name>.<instant>-<thread>.tmp" adds up to 40 bytes to the file's name. Beyond these two lengths, the
// temporary file takes a fixed-length name: it would pass a limit that the file itself respects, NAME_MAX
// (255 bytes on ext4, btrfs, xfs) or the 259 characters of a whole path on a Windows without long paths.
constexpr std::size_t kLongName = 160;
constexpr std::size_t kLongPath = 259;

// The temporary file that a write to path fills: ".<name>.<suffix>" or, when that is too long, ".<xxh64 of
// the name>.<suffix>".
std::filesystem::path temp_file(const std::filesystem::path& path) {
  const std::string name = to_utf8(path.filename());
  const std::string suffix = temp_suffix() + ".tmp";
  std::filesystem::path named = path.parent_path() / path_from_utf8("." + name + "." + suffix);
  if (name.size() <= kLongName && named.native().size() <= kLongPath) return named;
  return path.parent_path() / std::format(".{:016x}.{}", xxh64(std::as_bytes(std::span(name))), suffix);
}

// A name temp_suffix ends: ".<anything>.<instant>-<thread>.tmp", both in lower-case hexadecimal and never
// under 8 digits (nanoseconds since the start of the machine, a 64-bit hash). In a folder the player shares
// (screenshots), the temporary files of other programs do not look like that.
bool temp_name(std::string_view name) {
  constexpr std::string_view kEnd = ".tmp";
  if (!name.starts_with('.') || !name.ends_with(kEnd)) return false;
  name.remove_suffix(kEnd.size());
  const std::string_view suffix = name.substr(name.rfind('.') + 1);
  const std::size_t dash = suffix.find('-');
  if (dash == std::string_view::npos || suffix.size() + 1 >= name.size()) return false;
  const auto number = [](std::string_view digits) {
    return digits.size() >= 8 && digits.find_first_not_of("0123456789abcdef") == std::string_view::npos;
  };
  return number(suffix.substr(0, dash)) && number(suffix.substr(dash + 1));
}

// The folders whose orphans were already looked for in this process: an orphan only comes from a hard stop of
// an earlier one, and the scan of a large folder (screenshots, plans) costs on each write.
bool first_sweep(const std::filesystem::path& folder) {
  static std::mutex mutex;
  static std::unordered_set<std::string> swept;
  constexpr std::size_t kMaxRemembered = 4096;
  const std::scoped_lock lock(mutex);
  if (swept.size() >= kMaxRemembered) swept.clear();
  return swept.insert(to_utf8(folder)).second;
}

}  // namespace

std::filesystem::path real_destination(const std::filesystem::path& path) {
  std::filesystem::path target = path;
  std::error_code error;
  for (int hops = 0; hops < 40 && std::filesystem::is_symlink(target, error); ++hops) {
    std::filesystem::path next = std::filesystem::read_symlink(target, error);
    if (error) return path;
    target = next.is_absolute() ? next : target.parent_path() / next;
  }
  return target;
}

namespace {

// The abandoned temporary files of a folder, whatever file they were for (a screenshot's name is written only
// once), once per process.
void remove_orphan_temps(const std::filesystem::path& folder) {
  if (!first_sweep(folder)) return;
  std::error_code error;
  std::filesystem::directory_iterator it(folder, error);
  if (error) return;
  const auto now = std::filesystem::file_time_type::clock::now();
  for (const std::filesystem::directory_iterator end; it != end; it.increment(error)) {
    if (error) return;
    if (!temp_name(to_utf8(it->path().filename()))) continue;
    std::error_code stale;
    const auto written = it->last_write_time(stale);
    if (!stale && now - written > kOrphanAge) std::filesystem::remove(it->path(), stale);
  }
}

}  // namespace

std::optional<Refusal> lacking_space(const std::filesystem::path& dir, std::uintmax_t needed) {
  std::error_code error;
  std::filesystem::path at = dir.empty() ? std::filesystem::path(".") : dir;
  while (!std::filesystem::exists(at, error) && at.has_parent_path() && at.parent_path() != at)
    at = at.parent_path();
  const std::filesystem::space_info space = std::filesystem::space(at, error);
  if (error || space.available >= needed) return std::nullopt;
  constexpr double kMiB = 1024.0 * 1024.0;
  return Refusal{RefusalCode::InsufficientSpace,
                 std::format("disk full: {:.0f} MB free on {}, {:.0f} MB requested",
                             static_cast<double>(space.available) / kMiB, to_utf8(at),
                             static_cast<double>(needed) / kMiB)};
}

std::expected<void, Refusal> write_atomic(const std::filesystem::path& given,
                                          std::span<const std::byte> bytes) {
  const std::filesystem::path path = real_destination(given);
  std::error_code error;
  if (path.has_parent_path()) std::filesystem::create_directories(path.parent_path(), error);
  const std::filesystem::path temp = temp_file(path);
  {
    errno = 0;  // the streams say that they failed, errno alone says why
    std::ofstream out(temp, std::ios::binary | std::ios::trunc);
    out.write(reinterpret_cast<const char*>(bytes.data()), static_cast<std::streamsize>(bytes.size()));
    out.close();  // closing flushes the buffer: its failure counts too
    if (!out) {
      const std::error_code cause(errno, std::generic_category());
      std::filesystem::remove(temp, error);
      if (auto full = lacking_space(path.parent_path(), bytes.size()))
        return std::unexpected(std::move(*full));
      return std::unexpected(
          Refusal{RefusalCode::FileUnwritable,
                  cause ? std::format("{}: {}", to_utf8(temp), cause.message()) : to_utf8(temp)});
    }
  }
  // On disk before the rename: a power cut right after does not leave an empty file.
  if (const std::error_code synced = retrying([&] { return sync_file(temp); })) {
    std::filesystem::remove(temp, error);
    if (synced == std::errc::no_space_on_device)
      return std::unexpected(Refusal{RefusalCode::InsufficientSpace,
                                     std::format("disk full: {} ({})", to_utf8(path), synced.message())});
    return std::unexpected(
        Refusal{RefusalCode::FileUnwritable, std::format("{}: {}", to_utf8(temp), synced.message())});
  }
  // The permissions of the old file (a play.toml set to 0600) stay its own.
  if (const auto kept = std::filesystem::status(path, error); !error && std::filesystem::exists(kept))
    std::filesystem::permissions(temp, kept.permissions(), error);
  if (const std::error_code renamed = rename_retrying(temp, path)) {
    std::filesystem::remove(temp, error);
    return std::unexpected(
        Refusal{RefusalCode::FileUnwritable, std::format("{}: {}", to_utf8(path), renamed.message())});
  }
  const std::filesystem::path folder =
      path.has_parent_path() ? path.parent_path() : std::filesystem::path(".");
  sync_directory(folder);
  remove_orphan_temps(folder);
  return {};
}

std::expected<void, Refusal> write_text_atomically(const std::filesystem::path& path, std::string_view text) {
  return write_atomic(path, std::as_bytes(std::span(text)));
}

}  // namespace kirari::core
